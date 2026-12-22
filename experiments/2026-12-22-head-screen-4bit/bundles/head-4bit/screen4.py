"""A 4-bit screen of the vocabulary head: its table and its kernel.

The certified greedy head reads an 8-bit copy of every row, keeps the rows whose upper
bound reaches the best row's exact score, and reads only those at full precision. This
screen reads 4 bits a weight. The bound stays a true bound, only wider, so the token
cannot change; more rows may survive.

A code n in 0..15 stands for (2n - 15) / 32 of its row's scale, which BF16 holds
exactly. A byte carries column c of a 128-column group's first half in its low nibble
and column c + 64 in its high one.
"""

import tilelang
import tilelang.language as T
import torch

from spark_ds41.tilelang.vocab import (
    _EVICT_FIRST_16B_HEADER,
    _GREEDY_HEADER,
    _SINGLE_TILE_EVICT_MIN_ELEMS,
    GROUP,
    HALF,
    VEC,
    pdl,
)

_DECODE_Q4 = r"""
__device__ __forceinline__ void screen4_decode_vec32(
    const void* __restrict__ codes_ptr,
    void* __restrict__ out_a_ptr,
    void* __restrict__ out_b_ptr) {
  const uint4 codes4 = *reinterpret_cast<const uint4*>(codes_ptr);
  const unsigned int* codes = reinterpret_cast<const unsigned int*>(&codes4);
  __nv_bfloat162* oa = reinterpret_cast<__nv_bfloat162*>(out_a_ptr);
  __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(out_b_ptr);
  // 0x3F80 | (n << 3) is 1 + n / 16; subtracting 1.46875 leaves (2n - 15) / 32 exactly.
  const unsigned int offset = 0x3FBC3FBCu;
  const __nv_bfloat162 off = *reinterpret_cast<const __nv_bfloat162*>(&offset);
  #pragma unroll
  for (int w = 0; w < 4; ++w) {
    const unsigned int lo = codes[w] & 0x0F0F0F0Fu;
    const unsigned int hi = (codes[w] >> 4) & 0x0F0F0F0Fu;
    const unsigned int a01 = (__byte_perm(lo, 0u, 0x4140u) << 3) | 0x3F803F80u;
    const unsigned int a23 = (__byte_perm(lo, 0u, 0x4342u) << 3) | 0x3F803F80u;
    const unsigned int b01 = (__byte_perm(hi, 0u, 0x4140u) << 3) | 0x3F803F80u;
    const unsigned int b23 = (__byte_perm(hi, 0u, 0x4342u) << 3) | 0x3F803F80u;
    oa[2 * w + 0] = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&a01), off);
    oa[2 * w + 1] = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&a23), off);
    ob[2 * w + 0] = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&b01), off);
    ob[2 * w + 1] = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&b23), off);
  }
}
"""

# Fractions of the row's largest weight that code 15 is tried at.
CLIPS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2)


def codes_and_values(weight: torch.Tensor):
    """``(codes, scale, values)`` of FP32 rows: each row's scale has the least residual norm."""
    amax = weight.abs().amax(dim=1).clamp_min(1e-12)
    best = torch.full_like(amax, float("inf"))
    scale = torch.zeros_like(amax)
    for clip in CLIPS:
        s = amax * clip * (32.0 / 15.0)
        n = torch.round((weight / s[:, None] * 32.0 + 15.0) / 2.0).clamp_(0, 15)
        error = torch.linalg.vector_norm(weight - (2 * n - 15) / 32.0 * s[:, None], dim=1)
        better = error < best
        best = torch.where(better, error, best)
        scale = torch.where(better, s, scale)
    codes = torch.round((weight / scale[:, None] * 32.0 + 15.0) / 2.0).clamp_(0, 15)
    return codes.to(torch.uint8), scale, (2 * codes - 15) / 32.0 * scale[:, None]


def pack_codes(codes: torch.Tensor) -> torch.Tensor:
    rows, k = codes.shape
    grouped = codes.view(rows, k // GROUP, 2, HALF)
    return (grouped[:, :, 0] | (grouped[:, :, 1] << 4)).reshape(rows, k // 2).contiguous()


def certified_bound(residual_norm, weight_norm):
    """The serving table's allowance for its own FP32 arithmetic (build_screen_weights)."""
    return residual_norm * 1.0005 + weight_norm * 5e-4 + 1e-7


def build_table(weight: torch.Tensor, rows_at_once: int = 1024):
    """``(packed codes, row_scale, row_bound)`` of a BF16 head shard."""
    packed, scales, bounds = [], [], []
    for start in range(0, weight.shape[0], rows_at_once):
        w = weight[start : start + rows_at_once].float()
        codes, scale, values = codes_and_values(w)
        packed.append(pack_codes(codes))
        scales.append(scale)
        bounds.append(
            certified_bound(
                torch.linalg.vector_norm(w - values, dim=1), torch.linalg.vector_norm(w, dim=1)
            )
        )
    return torch.cat(packed), torch.cat(scales), torch.cat(bounds)


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def screen4_vocab_greedy_partials(
    N: int,
    K: int,
    block_M: int = 16,
    block_N: int = 32,
    num_stages: int = 4,
    threads: int = 128,
    step_groups: int = 2,
    act_stages: int | None = None,
    out_dtype: T.dtype = T.float32,
):
    """``screen_vocab_greedy_partials`` on nibbles: the same tiles, MMA and epilogue."""
    STEP = GROUP * step_groups
    HSTEP = HALF * step_groups
    steps = K // STEP
    slices = HALF // VEC
    items = block_N * step_groups * slices
    num_tiles = (N + block_N - 1) // block_N
    warps_n = (threads // 32) // (1 if block_M == 16 else 2)
    M = T.dynamic("M")

    @T.prim_func
    def vocab_screen4_greedy_partials(
        A: T.Tensor((M, K), T.bfloat16),
        W_q: T.Tensor((N, K // 2), T.uint8),
        row_scale: T.Tensor((N,), T.float32),
        row_bound: T.Tensor((N,), T.float32),
        x_norm: T.Tensor((M,), T.float32),
        cut_cols: T.Tensor((M,), T.int32),
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        tile_max_u: T.Tensor((M, num_tiles), T.float32),
        u_buf: T.Tensor((M, N), T.float32),
        vocab: T.int32,
    ):
        with T.Kernel(
            T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
        ) as (bx, by):
            pdl.chain()
            T.import_source(
                _GREEDY_HEADER
                + _DECODE_Q4
                + (
                    _EVICT_FIRST_16B_HEADER
                    if (block_M == 16 and N * K > _SINGLE_TILE_EVICT_MIN_ELEMS)
                    else ""
                )
            )
            A_shared = T.alloc_shared((block_M, STEP), T.bfloat16)
            q_shared = T.alloc_shared((block_N, HSTEP), T.uint8)
            B_shared = T.alloc_shared((block_N, STEP), T.bfloat16)
            smem_v = T.alloc_shared((block_M * warps_n,), T.float32)
            smem_i = T.alloc_shared((block_M * warps_n,), T.int32)
            smem_u = T.alloc_shared((block_M * warps_n,), T.float32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            codes = T.alloc_local((VEC,), T.uint8)
            out_a = T.alloc_local((VEC,), T.bfloat16)
            out_b = T.alloc_local((VEC,), T.bfloat16)
            tx = T.get_thread_binding()
            T.clear(C_local)
            last = num_stages - 1
            act_stage = 0 if act_stages is None else last - act_stages + 1
            for s in (
                T.serial(steps)
                if num_stages <= 1
                else T.Pipelined(
                    steps, order=[0, 1, 2, 3], stage=[act_stage, 0, last, last]
                )
            ):
                T.copy(A[by * block_M, s * STEP], A_shared)
                T.copy(W_q[bx * block_N, s * HSTEP], q_shared)
                for step in T.serial(T.ceildiv(items, threads)):
                    item = step * threads + tx
                    if items % threads == 0 or item < items:
                        j = item // (step_groups * slices)
                        g = item // slices % step_groups
                        c = item % slices * VEC
                        for v in T.vectorized(VEC):
                            codes[v] = q_shared[j, g * HALF + c + v]
                        T.call_extern(
                            "handle",
                            "screen4_decode_vec32",
                            T.address_of(codes[0]),
                            T.address_of(out_a[0]),
                            T.address_of(out_b[0]),
                        )
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + c + v] = out_a[v]
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + HALF + c + v] = out_b[v]
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            T.call_extern(
                "handle",
                "vllm_vocab_screen_epilogue_clocal",
                block_M,
                block_N,
                threads,
                1 if out_dtype != T.float32 else 0,
                T.address_of(row_scale[0]),
                T.address_of(row_bound[0]),
                T.address_of(x_norm[0]),
                T.address_of(cut_cols[0]),
                T.address_of(u_buf[0, 0]),
                T.address_of(smem_v[0]),
                T.address_of(smem_i[0]),
                T.address_of(smem_u[0]),
                T.address_of(partial_vals[0, 0]),
                T.address_of(partial_idxs[0, 0]),
                T.address_of(tile_max_u[0, 0]),
                by,
                bx,
                M,
                N,
                vocab,
                num_tiles,
                tx,
            )

    return vocab_screen4_greedy_partials
