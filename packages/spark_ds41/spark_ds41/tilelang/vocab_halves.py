# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The screening copy of a head that one rank holds whole, read 4 bits a weight at a time.

``vocab.py`` screens a head with an 8-bit copy: scores from the copy plus a certified bound
name the few vocabulary rows that can still win, and only those are read in full. A rank that
holds the whole head knows the best score of all rows, so it can begin with half of the copy:
``hi`` holds 4 bits of every weight, ``lo`` codes what ``hi`` leaves over in 4 more. The first
pass reads ``hi`` of every row, the second ``lo`` of the rows that can still win, and what is
left after both is read in full by the same kernels as with the 8-bit copy, so tokens and
scores have the same bits.

A code ``n`` stands for ``(2n - 15) / 32`` of its row's scale, which BF16 holds exactly. Byte
``c`` of a 128-column group's 64 carries column ``c`` low and column ``c + 64`` high. ``lo`` is
stored by rows, ``hi`` by tiles of ``TILE_ROWS`` rows and in a tile by column groups, so that
one step of a block of the first pass reads one contiguous piece.

The bound of a row is a sum over ``GROUPS`` orthogonal subspaces of (norm of the input in it)
times (norm of what the table leaves over in it). That holds for any orthonormal directions;
one group is the usual Cauchy-Schwarz bound. ``head_directions.bin`` stores the 512 directions
that carry most of the energy of the head's inputs, fitted offline on inputs of served text
(experiments/2026-12-28-two-pass-head): they decide how many rows the later passes read, never
which token wins.

Between the two passes a middle one reads ``mid``: what ``hi`` leaves over of a surviving row
along those directions, in 4 bits each. Its 256 bytes a row spare most survivors the 2,560 of
``lo``.
"""

import dataclasses
import functools
from pathlib import Path

import torch
import tilelang
import tilelang.language as T
from torch import nn

from spark_ds41.tilelang import pdl, prepare
from spark_ds41.tilelang import vocab as V

GROUP, HALF = 128, 64  # as in vocab.py, which imports this module
VEC = 16  # columns of each half that one 16-byte load of codes holds
DIRECTIONS = 512  # all of them are coded in the middle table
GROUP_ENDS = (16, 64, 256)  # directions of the bound's groups; the last group is everything else
GROUPS = len(GROUP_ENDS) + 1
TILE_ROWS = 32
_CHUNK = 256  # columns one block multiplies with the directions
_CLIPS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.17, 0.14, 0.12, 0.1)

FIRST_CONFIGS = {
    16: dict(block_N=32, threads=128, step_groups=4, num_stages=3, act_stages=1),
    32: dict(block_N=32, threads=128, step_groups=2, num_stages=4, act_stages=2),
    64: dict(block_N=32, threads=256, step_groups=1, num_stages=4),
    128: dict(block_N=32, threads=256, step_groups=1, num_stages=2),
}
BOTH_CONFIGS = {
    16: dict(block_N=32, threads=128, step_groups=2, num_stages=3, act_stages=1),
    32: dict(block_N=32, threads=128, step_groups=2, num_stages=3, act_stages=1),
    64: dict(block_N=32, threads=256, step_groups=1, num_stages=3, act_stages=1),
    128: dict(block_N=32, threads=256, step_groups=1, num_stages=2),
}
SECOND_CONFIGS = {
    16: dict(block_N=8, threads=32, step_groups=2, grid_x=384),
    32: dict(block_N=16, threads=64, step_groups=2, grid_x=192),
    64: dict(block_N=32, threads=128, step_groups=2, grid_x=96),
    128: dict(block_N=32, threads=128, step_groups=2, grid_x=96),
}

_HEADER = r"""
// Norms of a vector's parts in GROUPS orthogonal subspaces; the product of two bounds their inner product.
struct alignas(16) vllm_head_norms {
  float v[4];
  __device__ __forceinline__ vllm_head_norms() : v{0.0f, 0.0f, 0.0f, 0.0f} {}
  __device__ __forceinline__ float operator*(const vllm_head_norms& o) const {
    return v[0] * o.v[0] + v[1] * o.v[1] + v[2] * o.v[2] + v[3] * o.v[3];
  }
  // A row's bounds are all finite or all infinite.
  __device__ __forceinline__ bool operator<(float o) const { return v[3] < o; }
  __device__ __forceinline__ bool operator!=(const vllm_head_norms& o) const {
    return v[0] != o.v[0] || v[1] != o.v[1] || v[2] != o.v[2] || v[3] != o.v[3];
  }
};

__device__ __forceinline__ void vllm_vocab_decode_q4_vec32(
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

// The second pass's tile: tightens the first pass's bounds of BN surviving columns and
// appends those that some row can still pick to next_cols.
template <int BM, int BN, int THREADS>
__device__ __forceinline__ void vllm_vocab_lower_half_epilogue(
    const float* __restrict__ c_frag,
    const float* __restrict__ scale_lo,
    const vllm_head_norms* __restrict__ drop,
    const vllm_head_norms* __restrict__ x_norm,
    const float* __restrict__ row_temp,
    const float* __restrict__ row_thresh,
    const float* __restrict__ u_buf,
    const int* __restrict__ cols_shared,
    int* __restrict__ s_mask,
    int* __restrict__ next_cols,
    int* __restrict__ next_count,
    int by, int bx, int M, int N, int num_active, int tx) {
  constexpr int WARPS = THREADS >> 5;
  constexpr int WARPS_M = (BM == 16) ? 1 : 2;
  constexpr int WARPS_N = WARPS / WARPS_M;
  constexpr int MMA_M = BM / (WARPS_M * 16);
  constexpr int MMA_N = BN / (WARPS_N * 8);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int warp_m = (BM == 16) ? 0 : (warp_id & 1);
  const int warp_n = (BM == 16) ? warp_id : (warp_id >> 1);
  const int lane_row = lane >> 2;
  const int base_j = warp_n * (MMA_N * 8) + (lane & 3) * 2;
  if (tx == 0) { s_mask[0] = 0; s_mask[1] = 0; }
  __syncthreads();
  unsigned int mask = 0u;
  #pragma unroll
  for (int m_tile = 0; m_tile < MMA_M; ++m_tile) {
    #pragma unroll
    for (int r_half = 0; r_half < 2; ++r_half) {
      const int row = by * BM + warp_m * (MMA_M * 16) + m_tile * 16 + r_half * 8 + lane_row;
      if (row >= M) continue;
      const vllm_head_norms xn = x_norm[row];
      const float cut = row_thresh[row];
      const float temp = row_temp[row];
      #pragma unroll
      for (int n_tile = 0; n_tile < MMA_N; ++n_tile) {
        const int idx = ((m_tile * MMA_N + n_tile) * 2 + r_half) * 2;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int j = base_j + n_tile * 8 + h;
          if (bx * BN + j >= num_active) continue;
          const int col = cols_shared[j];
          const float u1 = u_buf[(size_t)row * N + col];
          if (u1 < cut) continue;
          float less = c_frag[idx + h] * scale_lo[col] - xn * drop[col];
          if (temp > 0.0f) less /= temp;
          const float u2 = u1 + less + 4.8e-7f * (fabsf(u1) + fabsf(less)) + 1e-7f;
          if (!(u2 < cut)) mask |= 1u << j;
        }
      }
    }
  }
  mask = __reduce_or_sync(0xffffffffu, mask);
  if (lane == 0 && mask != 0u) atomicOr(&s_mask[0], (int)mask);
  __syncthreads();
  const unsigned int alive = (unsigned int)s_mask[0];
  if (alive != 0u) {
    if (tx == 0) s_mask[1] = atomicAdd(next_count, __popc(alive));
    __syncthreads();
    if (tx < BN && ((alive >> tx) & 1u)) {
      next_cols[s_mask[1] + __popc(alive & ((1u << tx) - 1u))] = cols_shared[tx];
    }
  }
  __syncthreads();
}

// Upper bounds of an input's norms in the subspaces, from its products with the stored directions. The stored directions
// are a rounded orthonormal set and the products are rounded: together less than eps of the input's norm in any subspace.
template <int CHUNKS, int D, int END0, int END1, int END2, int THREADS>
__device__ __forceinline__ void vllm_head_input_norms(
    const float* __restrict__ products,
    const float* __restrict__ x_norm,
    float* __restrict__ x_norms,
    void* __restrict__ projected_ptr,
    float eps, int M, int row, int tx, float* __restrict__ squares, float* __restrict__ sums) {
  for (int d = tx; d < D; d += THREADS) {
    float p = 0.0f;
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) p += products[((size_t)c * M + row) * D + d];
    reinterpret_cast<__nv_bfloat16*>(projected_ptr)[(size_t)row * D + d] = __float2bfloat16_rn(p);
    squares[d] = p * p;
  }
  __syncthreads();
  if (tx < 3) {
    const int begin = tx == 0 ? 0 : tx == 1 ? END0 : END1;
    const int end = tx == 0 ? END0 : tx == 1 ? END1 : END2;
    float sum = 0.0f;
    for (int d = begin; d < end; ++d) sum += squares[d];
    sums[tx] = sqrtf(sum);
  }
  __syncthreads();
  if (tx == 0) {
    const float xn = x_norm[row];
    float* out = x_norms + (size_t)row * 4;
    float rest = xn * xn * 1.00001f;
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
      out[g] = sums[g] * 1.00002f + eps * xn;
      const float least = fmaxf(sums[g] * 0.99998f - eps * xn, 0.0f);
      rest -= least * least;
    }
    out[3] = sqrtf(fmaxf(rest, 0.0f)) * 1.00001f;
  }
}

#define vllm_head_first_half_epilogue(BM, BN, THREADS, rscale, rbound, xnorm, cutcols, ubuf, smem_v, smem_i, smem_u, pvals, pidxs, tmaxu, by, bx, M, N, vocab, num_tiles, tx) \
  vllm_vocab_screen_tile_epilogue<BM, BN, THREADS, 0>(C_local, rscale, reinterpret_cast<const vllm_head_norms*>(rbound), reinterpret_cast<const vllm_head_norms*>(xnorm), cutcols, ubuf, smem_v, smem_i, smem_u, pvals, pidxs, tmaxu, by, bx, M, N, vocab, num_tiles, tx)
#define vllm_head_first_half_coupled_epilogue(BM, BN, THREADS, rscale, rbound, xnorm, rtemp, rwseed, cutcols, ubuf, smem_v, smem_i, smem_u, pvals, pidxs, tmaxu, by, bx, M, N, vocab, vstart, num_tiles, tx) \
  vllm_vocab_coupled_screen_tile_epilogue<BM, BN, THREADS, 0>(C_local, rscale, reinterpret_cast<const vllm_head_norms*>(rbound), reinterpret_cast<const vllm_head_norms*>(xnorm), rtemp, rwseed, cutcols, ubuf, smem_v, smem_i, smem_u, pvals, pidxs, tmaxu, by, bx, M, N, vocab, vstart, num_tiles, tx)
#define vllm_head_second_half_epilogue(BM, BN, THREADS, slo, drop, xnorm, rtemp, rthresh, ubuf, cols_sh, s_mask, ncols, ncnt, by, bx, M, N, num_active, tx) \
  vllm_vocab_lower_half_epilogue<BM, BN, THREADS>(C_local, slo, reinterpret_cast<const vllm_head_norms*>(drop), reinterpret_cast<const vllm_head_norms*>(xnorm), rtemp, rthresh, ubuf, cols_sh, s_mask, ncols, ncnt, by, bx, M, N, num_active, tx)
"""


@dataclasses.dataclass(frozen=True)
class HeadHalves:
    """Both tables, what a row needs to use them, and the directions of the bound's groups."""

    hi: torch.Tensor  # [tiles, K / GROUP, TILE_ROWS, HALF] codes
    lo: torch.Tensor  # [N, K / 2]
    scale_hi: torch.Tensor  # [N]
    scale_lo: torch.Tensor
    row_bound: torch.Tensor  # [N, GROUPS]: norms of the rest after hi
    row_drop: torch.Tensor  # [N, GROUPS]: how much less each is after lo
    row_bound_both: torch.Tensor  # [N, GROUPS]: norms of the rest after both
    ones: torch.Tensor  # [N]
    mid: torch.Tensor  # [N, DIRECTIONS / 2]: codes of the rest after hi along the directions
    scale_mid: torch.Tensor  # [N]
    mid_drop: torch.Tensor  # [N, GROUPS]: how much less each norm of the rest is after hi and mid
    row_mma_tol: torch.Tensor  # [N]: rounding of a full-precision score, as with the 8-bit copy
    directions: torch.Tensor  # [DIRECTIONS, K] BF16
    eps: float  # how far products with the stored directions may be off, of the input's norm


def in_one_pass(rows: int, top_k: int) -> bool:
    """Whether a step reads both halves of every row at once, as fast as the 8-bit copy, instead of ``lo`` for the rows that
    can still win. The more rows a step holds and the more winners each row asks for, the more vocabulary rows are left."""
    return rows > 16 or (top_k > 1 and rows > 8)


def has_middle(rows: int) -> bool:
    """Whether a step reads ``mid`` of the survivors before ``lo``."""
    return True


def reads_halves(layer: nn.Module) -> bool:
    """Whether this head's screening copy is two halves: one rank holds the whole head and
    writes FP32 logits (``worker/packed_bf16.py`` decides it when it packs the head)."""
    return getattr(layer, "tilelang_head_halves", False)


@functools.lru_cache(maxsize=2)
def _orthonormal(k: int, device: torch.device) -> torch.Tensor:
    """``[k, DIRECTIONS]`` FP64 orthonormal columns: the stored ones, or plain columns for other widths."""
    stored = Path(__file__).with_name("head_directions.bin").read_bytes()
    if len(stored) != k * DIRECTIONS:
        return torch.eye(k, dtype=torch.float64, device=device)[:, :DIRECTIONS]
    rows = torch.frombuffer(bytearray(stored), dtype=torch.int8).view(DIRECTIONS, k)
    return torch.linalg.qr(rows.to(device).double().T).Q


def _encode(rest: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """16 even levels a row with the scale of least error: codes, scales, and the values they stand for."""
    amax = rest.abs().amax(1)
    least = torch.full_like(amax, float("inf"))
    scale = torch.zeros_like(amax)
    for clip in _CLIPS:
        s = amax * (clip * 32 / 15)
        error = torch.linalg.vector_norm(rest - _levels(rest, s) / 32 * s[:, None], dim=1)
        scale = torch.where(error < least, s, scale)
        least = torch.minimum(least, error)
    levels = _levels(rest, scale)
    return ((levels + 15) / 2).to(torch.uint8), scale, levels / 32 * scale[:, None]


def _levels(rest: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    unit = (scale / 32).clamp_min(1e-30)[:, None]
    return 2 * torch.round((rest / unit + 15) / 2).clamp_(0, 15) - 15


def _pack(codes: torch.Tensor) -> torch.Tensor:
    pairs = codes.view(len(codes), -1, 2, HALF)
    return (pairs[:, :, 0] | (pairs[:, :, 1] << 4)).reshape(len(codes), -1)


def _group_norms(rest: torch.Tensor, basis: torch.Tensor, slack: torch.Tensor) -> torch.Tensor:
    """Upper bounds of the norms of ``rest``'s rows in every group, with the slack for rounded scores."""
    squares = (rest @ basis[:, : GROUP_ENDS[-1]]).double().square()
    parts = [squares[:, a:z].sum(1) for a, z in zip((0, *GROUP_ENDS), GROUP_ENDS)]
    whole = rest.double().square().sum(1)
    parts.append((whole * (1 + 1e-5) - sum(parts)).clamp_min(0))
    return (torch.stack(parts, dim=1).sqrt() * (1 + 1e-5)).float() + slack[:, None]


def build(packed: "V.PackedBf16Weight", *, out: torch.Tensor | None = None, rows_at_once: int = 4096) -> HeadHalves:
    """Both tables of a packed head with their certified bounds; ``out`` (N x K bytes) holds the tables."""
    n, k = packed.values.shape[0], packed.values.shape[1] * 2 // 3
    device = packed.values.device
    tiles = -(-n // TILE_ROWS)
    bytes_hi = tiles * TILE_ROWS * k // 2
    if out is None or out.numel() < bytes_hi + n * k // 2:
        out = torch.empty(bytes_hi + n * k // 2, dtype=torch.uint8, device=device)
    hi = out.view(-1)[:bytes_hi].view(tiles, k // GROUP, TILE_ROWS, HALF)
    lo = out.view(-1)[bytes_hi : bytes_hi + n * k // 2].view(n, k // 2)
    assert rows_at_once % TILE_ROWS == 0
    scale_hi, scale_lo, scale_mid, tol = (torch.empty(n, dtype=torch.float32, device=device) for _ in range(4))
    bound, drop, both, mid_drop = (torch.empty((n, GROUPS), dtype=torch.float32, device=device) for _ in range(4))
    mid = torch.empty((n, DIRECTIONS // 2), dtype=torch.uint8, device=device)
    exact = _orthonormal(k, device)
    basis = exact.float()
    directions = basis.T.bfloat16().contiguous()
    eps = torch.linalg.matrix_norm(directions.double() - exact.T, ord=2).item() * 1.001 + 8e-4
    offsets = packed.row_offsets.tolist()
    for a in range(0, n, rows_at_once):
        z = min(a + rows_at_once, n)
        first, last = offsets[a], offsets[z]
        weight = V.unpack_bf16_weight(
            dataclasses.replace(
                packed,
                values=packed.values[a:z],
                exception_rows=packed.exception_rows[first:last] - a,
                exception_entries=packed.exception_entries[first:last],
                exceptions=last - first,
            )
        ).float()
        finite = torch.isfinite(weight).all(dim=1)
        weight = torch.where(torch.isfinite(weight), weight, 0.0)
        norm = torch.linalg.vector_norm(weight, dim=1)
        # Covers the rounding of both passes' products many times over, as the 8-bit copy's does.
        slack = norm * 5e-4 + 1e-7
        codes, scale_hi[a:z], values = _encode(weight)
        rows = _pack(codes)
        full = nn.functional.pad(rows, (0, 0, 0, -len(rows) % TILE_ROWS))
        first_tile = a // TILE_ROWS
        full = full.view(-1, TILE_ROWS, k // GROUP, HALF).transpose(1, 2)
        hi[first_tile : first_tile + len(full)] = full
        rest = weight - values
        one = _group_norms(rest, basis, slack)
        codes, scale_mid[a:z], along = _encode(rest @ basis)
        mid[a:z] = _pack(codes)
        # The kernel multiplies ``mid`` with rounded products of the input and rounded directions.
        off = torch.linalg.vector_norm(along, dim=1) * (eps + 2.1 / 1024)
        between = _group_norms(rest - along @ basis.T, basis, slack + off)
        mid_drop[a:z] = torch.where(finite[:, None], one - between - 2e-7 * (one + between), 0.0)
        codes, scale_lo[a:z], values = _encode(rest)
        lo[a:z] = _pack(codes)
        two = _group_norms(rest - values, basis, slack)
        # A row with an infinity or a NaN is always read in full.
        bound[a:z] = torch.where(finite[:, None], one, float("inf"))
        both[a:z] = torch.where(finite[:, None], two, float("inf"))
        drop[a:z] = torch.where(finite[:, None], one - two - 2e-7 * (one + two), 0.0)
        tol[a:z] = norm * 5e-4 + 1e-6
    return HeadHalves(hi, lo, scale_hi, scale_lo, bound, drop, both, torch.ones_like(tol), mid, scale_mid, mid_drop, tol,
                      directions, eps)


def rows_of_hi(halves: HeadHalves) -> torch.Tensor:
    """``hi`` by rows as ``lo`` is (for tests)."""
    return halves.hi.transpose(1, 2).flatten(2).flatten(0, 1)[: len(halves.lo)]


def ensure(layer: nn.Module) -> HeadHalves:
    """The layer's tables, built once (into the display carveout's screening bytes if it has them)."""
    halves = getattr(layer, "_tilelang_vocab_halves", None)
    if halves is None or halves.hi.device != layer.weight.device:
        out = getattr(layer, "_carveout_screen_wq", None)
        if out is not None and out.device != layer.weight.device:
            out = None
        halves = build(V._packed_weight(layer), out=out)
        layer._tilelang_vocab_halves = halves
    return halves


_JIT = tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})


@_JIT
def direction_products(K: int, threads: int = 64, block_D: int = 32, block_M: int = 16):
    """Inputs times the directions, in parts of ``_CHUNK`` columns that ``input_norms`` adds up."""
    chunks = K // _CHUNK
    assert K % _CHUNK == 0
    M = T.dynamic("M")

    @T.prim_func
    def vocab_direction_products(
        A: T.Tensor((M, K), T.bfloat16),
        U: T.Tensor((DIRECTIONS, K), T.bfloat16),
        products: T.Tensor((chunks, M, DIRECTIONS), T.float32),
    ):
        with T.Kernel(DIRECTIONS // block_D, chunks, T.ceildiv(M, block_M), threads=threads) as (bd, bc, by):
            pdl.chain()
            A_shared = T.alloc_shared((block_M, _CHUNK), T.bfloat16)
            U_shared = T.alloc_shared((block_D, _CHUNK), T.bfloat16)
            C_local = T.alloc_fragment((block_M, block_D), T.float32)
            T.clear(C_local)
            T.copy(A[by * block_M, bc * _CHUNK], A_shared)
            T.copy(U[bd * block_D, bc * _CHUNK], U_shared)
            T.gemm(A_shared, U_shared, C_local, transpose_B=True)
            T.copy(C_local, products[bc, by * block_M, bd * block_D])

    return vocab_direction_products


@_JIT
def input_norms(K: int, threads: int = 256):
    """Every input's products with the directions, and upper bounds of its norm in each group (``vllm_head_input_norms``)."""
    chunks = K // _CHUNK
    M = T.dynamic("M")

    @T.prim_func
    def vocab_input_norms(
        products: T.Tensor((chunks, M, DIRECTIONS), T.float32),
        x_norm: T.Tensor((M,), T.float32),
        x_norms: T.Tensor((M, GROUPS), T.float32),
        projected: T.Tensor((M, DIRECTIONS), T.bfloat16),
        eps: T.float32,
    ):
        with T.Kernel(M, threads=threads) as (row,):
            pdl.chain()
            T.import_source(_HEADER)
            squares = T.alloc_shared((DIRECTIONS,), T.float32)
            sums = T.alloc_shared((3,), T.float32)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle", f"vllm_head_input_norms<{chunks}, {DIRECTIONS}, {GROUP_ENDS[0]}, {GROUP_ENDS[1]}, {GROUP_ENDS[2]}, {threads}>",
                T.address_of(products[0, 0, 0]), T.address_of(x_norm[0]),
                T.address_of(x_norms[0, 0]), T.address_of(projected[0, 0]), eps, M, row, tx, T.address_of(squares[0]), T.address_of(sums[0]))

    return vocab_input_norms


@_JIT
def first_half_partials(
    N: int, K: int, block_M: int = 16, block_N: int = 32, num_stages: int = 4, threads: int = 128, step_groups: int = 2,
    act_stages: int | None = None, coupled: bool = False,
):
    """``screen_vocab_greedy_partials`` (``coupled``: ``screen_vocab_coupled_partials``) for FP32 heads on the upper halves."""
    assert block_N == TILE_ROWS
    STEP = GROUP * step_groups
    steps = K // STEP
    slices = HALF // VEC
    items = block_N * step_groups * slices
    num_tiles = (N + block_N - 1) // block_N
    warps_n = (threads // 32) // (1 if block_M == 16 else 2)
    M = T.dynamic("M")
    source = (V._coupled_full_header() if coupled else V._GREEDY_HEADER) + _HEADER
    if block_M == 16 and N * K > V._SINGLE_TILE_EVICT_MIN_ELEMS:
        source += V._EVICT_FIRST_16B_HEADER

    @T.prim_func
    def vocab_first_half_partials(
        A: T.Tensor((M, K), T.bfloat16),
        W_hi: T.Tensor((num_tiles, K // GROUP, TILE_ROWS, HALF), T.uint8),
        row_scale: T.Tensor((N,), T.float32),
        row_bound: T.Tensor((N, GROUPS), T.float32),
        x_norms: T.Tensor((M, GROUPS), T.float32),
        row_temp: T.Tensor((M,), T.float32),
        row_word_seed: T.Tensor((M,), T.uint32),
        cut_cols: T.Tensor((M,), T.int32),
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        tile_max_u: T.Tensor((M, num_tiles), T.float32),
        u_buf: T.Tensor((M, N), T.float32),
        counts: T.Tensor((2,), T.int32),
        vocab: T.int32,
        vocab_start: T.int32,
    ):
        with T.Kernel(num_tiles, T.ceildiv(M, block_M), threads=threads) as (bx, by):
            pdl.chain()
            T.import_source(source)
            A_shared = T.alloc_shared((block_M, STEP), T.bfloat16)
            q_shared = T.alloc_shared((step_groups, block_N, HALF), T.uint8)
            B_shared = T.alloc_shared((block_N, STEP), T.bfloat16)
            smem_v = T.alloc_shared((block_M * warps_n,), T.float32)
            smem_i = T.alloc_shared((block_M * warps_n,), T.int32)
            smem_u = T.alloc_shared((block_M * warps_n,), T.float32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            codes = T.alloc_local((VEC,), T.uint8)
            out_a = T.alloc_local((VEC,), T.bfloat16)
            out_b = T.alloc_local((VEC,), T.bfloat16)
            tx = T.get_thread_binding()
            if bx == 0 and by == 0 and tx == 0:
                counts[0] = 0
                counts[1] = 0
            T.clear(C_local)
            last = num_stages - 1
            act_stage = 0 if act_stages is None else last - act_stages + 1
            for s in (
                T.serial(steps) if num_stages <= 1
                else T.Pipelined(steps, order=[0, 1, 2, 3], stage=[act_stage, 0, last, last])
            ):
                T.copy(A[by * block_M, s * STEP], A_shared)
                T.copy(W_hi[bx, s * step_groups : (s + 1) * step_groups, :, :], q_shared)
                for step in T.serial(T.ceildiv(items, threads)):
                    item = step * threads + tx
                    if items % threads == 0 or item < items:
                        j = item // (step_groups * slices)
                        g = item // slices % step_groups
                        c = item % slices * VEC
                        for v in T.vectorized(VEC):
                            codes[v] = q_shared[g, j, c + v]
                        T.call_extern("handle", "vllm_vocab_decode_q4_vec32", T.address_of(codes[0]),
                                      T.address_of(out_a[0]), T.address_of(out_b[0]))
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + c + v] = out_a[v]
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + HALF + c + v] = out_b[v]
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            if coupled:
                T.call_extern(
                    "handle", "vllm_head_first_half_coupled_epilogue", block_M, block_N, threads,
                    T.address_of(row_scale[0]), T.address_of(row_bound[0, 0]), T.address_of(x_norms[0, 0]), T.address_of(row_temp[0]),
                    T.address_of(row_word_seed[0]), T.address_of(cut_cols[0]), T.address_of(u_buf[0, 0]), T.address_of(smem_v[0]),
                    T.address_of(smem_i[0]), T.address_of(smem_u[0]), T.address_of(partial_vals[0, 0]),
                    T.address_of(partial_idxs[0, 0]), T.address_of(tile_max_u[0, 0]), by, bx, M, N, vocab, vocab_start, num_tiles, tx)
            else:
                T.call_extern(
                    "handle", "vllm_head_first_half_epilogue", block_M, block_N, threads,
                    T.address_of(row_scale[0]), T.address_of(row_bound[0, 0]), T.address_of(x_norms[0, 0]), T.address_of(cut_cols[0]),
                    T.address_of(u_buf[0, 0]), T.address_of(smem_v[0]), T.address_of(smem_i[0]), T.address_of(smem_u[0]),
                    T.address_of(partial_vals[0, 0]), T.address_of(partial_idxs[0, 0]), T.address_of(tile_max_u[0, 0]),
                    by, bx, M, N, vocab, num_tiles, tx)

    return vocab_first_half_partials



@_JIT
def both_halves_partials(
    N: int, K: int, block_M: int = 16, block_N: int = 32, num_stages: int = 3, threads: int = 128, step_groups: int = 2,
    act_stages: int | None = None, coupled: bool = False,
):
    """``first_half_partials`` that adds ``lo`` of every row in the same pass: today's bytes, and few full rows after it."""
    assert block_N == TILE_ROWS
    STEP, HSTEP = GROUP * step_groups, HALF * step_groups
    steps = K // STEP
    slices = HALF // VEC
    items = block_N * step_groups * slices
    num_tiles = (N + block_N - 1) // block_N
    warps_n = (threads // 32) // (1 if block_M == 16 else 2)
    M = T.dynamic("M")
    source = (V._coupled_full_header() if coupled else V._GREEDY_HEADER) + _HEADER
    if block_M == 16 and N * K > V._SINGLE_TILE_EVICT_MIN_ELEMS:
        source += V._EVICT_FIRST_16B_HEADER

    @T.prim_func
    def vocab_both_halves_partials(
        A: T.Tensor((M, K), T.bfloat16),
        W_hi: T.Tensor((num_tiles, K // GROUP, TILE_ROWS, HALF), T.uint8),
        W_lo: T.Tensor((N, K // 2), T.uint8),
        scale_hi: T.Tensor((N,), T.float32),
        scale_lo: T.Tensor((N,), T.float32),
        ones: T.Tensor((N,), T.float32),
        row_bound: T.Tensor((N, GROUPS), T.float32),
        x_norms: T.Tensor((M, GROUPS), T.float32),
        row_temp: T.Tensor((M,), T.float32),
        row_word_seed: T.Tensor((M,), T.uint32),
        cut_cols: T.Tensor((M,), T.int32),
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        tile_max_u: T.Tensor((M, num_tiles), T.float32),
        u_buf: T.Tensor((M, N), T.float32),
        vocab: T.int32,
        vocab_start: T.int32,
    ):
        with T.Kernel(num_tiles, T.ceildiv(M, block_M), threads=threads) as (bx, by):
            pdl.chain()
            T.import_source(source)
            A_shared = T.alloc_shared((block_M, STEP), T.bfloat16)
            hi_shared = T.alloc_shared((step_groups, block_N, HALF), T.uint8)
            lo_shared = T.alloc_shared((block_N, HSTEP), T.uint8)
            B_hi = T.alloc_shared((block_N, STEP), T.bfloat16)
            B_lo = T.alloc_shared((block_N, STEP), T.bfloat16)
            smem_v = T.alloc_shared((block_M * warps_n,), T.float32)
            smem_i = T.alloc_shared((block_M * warps_n,), T.int32)
            smem_u = T.alloc_shared((block_M * warps_n,), T.float32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            C_lo = T.alloc_fragment((block_M, block_N), T.float32)
            codes = T.alloc_local((VEC,), T.uint8)
            out_a = T.alloc_local((VEC,), T.bfloat16)
            out_b = T.alloc_local((VEC,), T.bfloat16)
            tx = T.get_thread_binding()
            T.clear(C_local)
            T.clear(C_lo)
            last = num_stages - 1
            act_stage = 0 if act_stages is None else last - act_stages + 1
            for s in (
                T.serial(steps) if num_stages <= 1
                else T.Pipelined(steps, order=[0, 1, 2, 3, 4, 5, 6], stage=[act_stage, 0, 0, last, last, last, last])
            ):
                T.copy(A[by * block_M, s * STEP], A_shared)
                T.copy(W_hi[bx, s * step_groups : (s + 1) * step_groups, :, :], hi_shared)
                T.copy(W_lo[bx * block_N, s * HSTEP], lo_shared)
                for step in T.serial(T.ceildiv(items, threads)):
                    item = step * threads + tx
                    if items % threads == 0 or item < items:
                        j = item // (step_groups * slices)
                        g = item // slices % step_groups
                        c = item % slices * VEC
                        for v in T.vectorized(VEC):
                            codes[v] = hi_shared[g, j, c + v]
                        T.call_extern("handle", "vllm_vocab_decode_q4_vec32", T.address_of(codes[0]),
                                      T.address_of(out_a[0]), T.address_of(out_b[0]))
                        for v in T.vectorized(VEC):
                            B_hi[j, g * GROUP + c + v] = out_a[v]
                        for v in T.vectorized(VEC):
                            B_hi[j, g * GROUP + HALF + c + v] = out_b[v]
                for step in T.serial(T.ceildiv(items, threads)):
                    item = step * threads + tx
                    if items % threads == 0 or item < items:
                        j = item // (step_groups * slices)
                        g = item // slices % step_groups
                        c = item % slices * VEC
                        for v in T.vectorized(VEC):
                            codes[v] = lo_shared[j, g * HALF + c + v]
                        T.call_extern("handle", "vllm_vocab_decode_q4_vec32", T.address_of(codes[0]),
                                      T.address_of(out_a[0]), T.address_of(out_b[0]))
                        for v in T.vectorized(VEC):
                            B_lo[j, g * GROUP + c + v] = out_a[v]
                        for v in T.vectorized(VEC):
                            B_lo[j, g * GROUP + HALF + c + v] = out_b[v]
                T.gemm(A_shared, B_hi, C_local, transpose_B=True)
                T.gemm(A_shared, B_lo, C_lo, transpose_B=True)
            for i, j in T.Parallel(block_M, block_N):
                col = T.min(bx * block_N + j, N - 1)
                C_local[i, j] = C_local[i, j] * scale_hi[col] + C_lo[i, j] * scale_lo[col]
            if coupled:
                T.call_extern(
                    "handle", "vllm_head_first_half_coupled_epilogue", block_M, block_N, threads,
                    T.address_of(ones[0]), T.address_of(row_bound[0, 0]), T.address_of(x_norms[0, 0]), T.address_of(row_temp[0]),
                    T.address_of(row_word_seed[0]), T.address_of(cut_cols[0]), T.address_of(u_buf[0, 0]), T.address_of(smem_v[0]),
                    T.address_of(smem_i[0]), T.address_of(smem_u[0]), T.address_of(partial_vals[0, 0]),
                    T.address_of(partial_idxs[0, 0]), T.address_of(tile_max_u[0, 0]), by, bx, M, N, vocab, vocab_start, num_tiles, tx)
            else:
                T.call_extern(
                    "handle", "vllm_head_first_half_epilogue", block_M, block_N, threads,
                    T.address_of(ones[0]), T.address_of(row_bound[0, 0]), T.address_of(x_norms[0, 0]), T.address_of(cut_cols[0]),
                    T.address_of(u_buf[0, 0]), T.address_of(smem_v[0]), T.address_of(smem_i[0]), T.address_of(smem_u[0]),
                    T.address_of(partial_vals[0, 0]), T.address_of(partial_idxs[0, 0]), T.address_of(tile_max_u[0, 0]),
                    by, bx, M, N, vocab, num_tiles, tx)

    return vocab_both_halves_partials


@_JIT
def first_half_scores(N: int, K: int, block_M: int = 16, block_N: int = 32, num_stages: int = 4, threads: int = 128,
                      step_groups: int = 2, act_stages: int | None = None):
    """Approximate BF16 logits from ``hi`` alone: the drafter's base scores, whose best 16 are scored again in full."""
    assert block_N == TILE_ROWS
    STEP = GROUP * step_groups
    steps = K // STEP
    slices = HALF // VEC
    items = block_N * step_groups * slices
    num_tiles = (N + block_N - 1) // block_N
    M = T.dynamic("M")
    source = V._GREEDY_HEADER + _HEADER
    if block_M == 16 and N * K > V._SINGLE_TILE_EVICT_MIN_ELEMS:
        source += V._EVICT_FIRST_16B_HEADER

    @T.prim_func
    def vocab_first_half_scores(
        A: T.Tensor((M, K), T.bfloat16),
        W_hi: T.Tensor((num_tiles, K // GROUP, TILE_ROWS, HALF), T.uint8),
        row_scale: T.Tensor((N,), T.float32),
        scores: T.Tensor((M, N), T.bfloat16),
    ):
        with T.Kernel(num_tiles, T.ceildiv(M, block_M), threads=threads) as (bx, by):
            pdl.chain()
            T.import_source(source)
            A_shared = T.alloc_shared((block_M, STEP), T.bfloat16)
            q_shared = T.alloc_shared((step_groups, block_N, HALF), T.uint8)
            B_shared = T.alloc_shared((block_N, STEP), T.bfloat16)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            codes = T.alloc_local((VEC,), T.uint8)
            out_a = T.alloc_local((VEC,), T.bfloat16)
            out_b = T.alloc_local((VEC,), T.bfloat16)
            tx = T.get_thread_binding()
            T.clear(C_local)
            last = num_stages - 1
            act_stage = 0 if act_stages is None else last - act_stages + 1
            for s in (
                T.serial(steps) if num_stages <= 1
                else T.Pipelined(steps, order=[0, 1, 2, 3], stage=[act_stage, 0, last, last])
            ):
                T.copy(A[by * block_M, s * STEP], A_shared)
                T.copy(W_hi[bx, s * step_groups : (s + 1) * step_groups, :, :], q_shared)
                for step in T.serial(T.ceildiv(items, threads)):
                    item = step * threads + tx
                    if items % threads == 0 or item < items:
                        j = item // (step_groups * slices)
                        g = item // slices % step_groups
                        c = item % slices * VEC
                        for v in T.vectorized(VEC):
                            codes[v] = q_shared[g, j, c + v]
                        T.call_extern("handle", "vllm_vocab_decode_q4_vec32", T.address_of(codes[0]),
                                      T.address_of(out_a[0]), T.address_of(out_b[0]))
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + c + v] = out_a[v]
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + HALF + c + v] = out_b[v]
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            for i, j in T.Parallel(block_M, block_N):
                row, col = by * block_M + i, bx * block_N + j
                if row < M and col < N:
                    scores[row, col] = T.Cast(T.bfloat16, C_local[i, j] * row_scale[col])

    return vocab_first_half_scores


@_JIT
def second_half_columns(N: int, K: int, block_M: int = 16, block_N: int = 8, threads: int = 32, step_groups: int = 2, grid_x: int = 384):
    """4-bit codes of ``active_cols`` (``lo``, or ``mid`` with the inputs' products as ``A``) against every token row: the columns
    that some row can still pick, compacted."""
    STEP = GROUP * step_groups
    steps = K // STEP
    slices = HALF // VEC
    items = block_N * step_groups * slices
    assert block_N <= 32 and items % threads == 0
    loads = items // threads
    launch_x = min(grid_x, (N + block_N - 1) // block_N)
    M = T.dynamic("M")

    @T.prim_func
    def vocab_second_half_columns(
        A: T.Tensor((M, K), T.bfloat16),
        W_lo: T.Tensor((N, K // 2), T.uint8),
        scale_lo: T.Tensor((N,), T.float32),
        drop: T.Tensor((N, GROUPS), T.float32),
        x_norms: T.Tensor((M, GROUPS), T.float32),
        row_temp: T.Tensor((M,), T.float32),
        row_thresh: T.Tensor((M,), T.float32),
        u_buf: T.Tensor((M, N), T.float32),
        active_cols: T.Tensor((N,), T.int32),
        active_count: T.Tensor((1,), T.int32),
        next_cols: T.Tensor((N,), T.int32),
        next_count: T.Tensor((1,), T.int32),
    ):
        with T.Kernel(launch_x, T.ceildiv(M, block_M), threads=threads) as (bx_grid, by):
            pdl.chain()
            T.import_source(V._GREEDY_HEADER + _HEADER)
            A_shared = T.alloc_shared((block_M, STEP), T.bfloat16)
            B_shared = T.alloc_shared((block_N, STEP), T.bfloat16)
            cols_shared = T.alloc_shared((block_N,), T.int32)
            s_mask = T.alloc_shared((2,), T.int32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            now = T.alloc_local((loads, VEC), T.uint8)
            out_a = T.alloc_local((VEC,), T.bfloat16)
            out_b = T.alloc_local((VEC,), T.bfloat16)
            tx = T.get_thread_binding()
            num_active = T.alloc_var(T.int32, init=active_count[0])
            for tile_it in T.serial(T.ceildiv(T.max(T.ceildiv(num_active, block_N) - bx_grid, 0), launch_x)):
                bx = bx_grid + tile_it * launch_x
                for j_init in T.serial(T.ceildiv(block_N, threads)):
                    if j_init * threads + tx < block_N:
                        cols_shared[j_init * threads + tx] = active_cols[T.min(bx * block_N + j_init * threads + tx, num_active - 1)]
                T.clear(C_local)
                T.sync_threads()
                for i in range(loads):
                    item = i * threads + tx
                    for v in T.vectorized(VEC):
                        now[i, v] = W_lo[cols_shared[item // (step_groups * slices)], item // slices % step_groups * HALF + item % slices * VEC + v]
                for s in T.serial(steps):
                    for i in range(loads):
                        item = i * threads + tx
                        j = item // (step_groups * slices)
                        at = item // slices % step_groups * GROUP + item % slices * VEC
                        T.call_extern("handle", "vllm_vocab_decode_q4_vec32", T.address_of(now[i, 0]),
                                      T.address_of(out_a[0]), T.address_of(out_b[0]))
                        for v in T.vectorized(VEC):
                            B_shared[j, at + v] = out_a[v]
                        for v in T.vectorized(VEC):
                            B_shared[j, at + HALF + v] = out_b[v]
                    # The next step's bytes travel while this one multiplies.
                    if s + 1 < steps:
                        for i in range(loads):
                            item = i * threads + tx
                            for v in T.vectorized(VEC):
                                now[i, v] = W_lo[cols_shared[item // (step_groups * slices)],
                                                 (s + 1) * (STEP // 2) + item // slices % step_groups * HALF + item % slices * VEC + v]
                    T.copy(A[by * block_M, s * STEP], A_shared)
                    T.sync_threads()
                    T.gemm(A_shared, B_shared, C_local, transpose_B=True)
                    T.sync_threads()
                T.call_extern(
                    "handle", "vllm_head_second_half_epilogue", block_M, block_N, threads,
                    T.address_of(scale_lo[0]), T.address_of(drop[0, 0]), T.address_of(x_norms[0, 0]), T.address_of(row_temp[0]),
                    T.address_of(row_thresh[0]), T.address_of(u_buf[0, 0]), T.address_of(cols_shared[0]), T.address_of(s_mask[0]),
                    T.address_of(next_cols[0]), T.address_of(next_count[0]), by, bx, M, N, num_active, tx)

    return vocab_second_half_columns


def first_call(n: int, k: int, block_M: int, coupled: bool = False) -> tuple:
    config = V.screen_tile_config(block_M, k, FIRST_CONFIGS)
    return prepare.call(first_half_partials, n, k, block_M=block_M, coupled=coupled, **config)


def other_calls(n: int, k: int, row_tiles: tuple[int, ...]) -> dict:
    """The kernels beside the first pass: input norms, and the second pass of every token tile."""
    return {
        "products": prepare.call(direction_products, k),
        "norms": prepare.call(input_norms, k),
        **{tile: prepare.call(second_half_columns, n, k, block_M=tile, **SECOND_CONFIGS[tile]) for tile in row_tiles},
        **{("middle", tile): prepare.call(second_half_columns, n, DIRECTIONS, block_M=tile, **SECOND_CONFIGS[tile]) for tile in row_tiles},
        **{
            ("both", tile, coupled): prepare.call(
                both_halves_partials, n, k, block_M=tile, coupled=coupled, **V.screen_tile_config(tile, k, BOTH_CONFIGS))
            for tile in row_tiles for coupled in (False, True) if tile <= 64 or not coupled
        },
    }


def score_calls(n: int, k: int) -> dict:
    """``first_half_scores`` for every token tile the drafter launches."""
    return {
        tile: prepare.call(first_half_scores, n, k, block_M=tile, **V.screen_tile_config(tile, k, FIRST_CONFIGS))
        for tile in V.ROW_TILES
    }


def approximate_scores(halves: HeadHalves, kernels: dict, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """``x`` times the upper halves: scores good enough to name the 16 candidates that are scored again in full."""
    if out is None:
        out = torch.empty((len(x), len(halves.lo)), dtype=torch.bfloat16, device=x.device)
    kernels[V.row_tile(len(x))](x, halves.hi, halves.scale_hi, out)
    return out


@dataclasses.dataclass(frozen=True)
class Pass:
    """One step's buffers: the inputs' norms, and the columns that go on to full precision."""

    products: torch.Tensor
    x_norms: torch.Tensor
    projected: torch.Tensor
    next_cols: torch.Tensor
    mid_cols: torch.Tensor
    counts: torch.Tensor  # of next_cols and of mid_cols
    zero_temp: torch.Tensor  # a greedy step's temperatures and seeds
    zero_seed: torch.Tensor


def _buffers(layer: nn.Module, x: torch.Tensor) -> Pass:
    rows, k = x.shape
    n = layer.weight.shape[0]
    scratch = getattr(layer, "_tilelang_vocab_halves_scratch", None)
    if scratch is None or scratch.next_cols.device != x.device or len(scratch.zero_temp) < rows:
        cap = max(rows, V.ROW_TILES[-1])
        make = functools.partial(torch.zeros, device=x.device)
        scratch = Pass(
            make(k // _CHUNK * cap * DIRECTIONS), make((cap, GROUPS)),
            make((cap, DIRECTIONS), dtype=torch.bfloat16), make(n, dtype=torch.int32), make(n, dtype=torch.int32),
            make(2, dtype=torch.int32), make(cap), make(cap, dtype=torch.uint32))
        layer._tilelang_vocab_halves_scratch = scratch
    V.retain_cuda_graph_capture_resource(scratch)
    chunks = k // _CHUNK
    return Pass(scratch.products[: chunks * rows * DIRECTIONS].view(chunks, rows, DIRECTIONS), scratch.x_norms[:rows],
                scratch.projected[:rows], scratch.next_cols, scratch.mid_cols, scratch.counts, scratch.zero_temp[:rows], scratch.zero_seed[:rows])


def first_pass(layer, kernel, x, x_norm, cut_cols, partial_vals, partial_idxs, tile_max_u, u_buf, vocab, vocab_start,
               row_temp=None, row_word_seed=None, both=None) -> None:
    """In place of the 8-bit screen: every row's score from ``hi`` with its bound, or from ``hi`` and ``lo`` with
    the kernel of token tile ``both``."""
    halves, step, kernels = ensure(layer), _buffers(layer, x), layer._tilelang_vocab_halves_kernels
    kernels["products"](x, halves.directions, step.products)
    kernels["norms"](step.products, x_norm, step.x_norms, step.projected, halves.eps)
    sampling = (step.zero_temp, step.zero_seed) if row_temp is None else (row_temp, row_word_seed)
    if both is not None:
        kernels["both", both, row_temp is not None](
            x, halves.hi, halves.lo, halves.scale_hi, halves.scale_lo, halves.ones, halves.row_bound_both, step.x_norms,
            *sampling, cut_cols, partial_vals, partial_idxs, tile_max_u, u_buf, vocab, vocab_start)
    else:
        kernel(x, halves.hi, halves.scale_hi, halves.row_bound, step.x_norms, *sampling, cut_cols, partial_vals, partial_idxs,
               tile_max_u, u_buf, step.counts, vocab, vocab_start)


def second_pass(layer, tile, x, row_thresh, u_buf, active_cols, active_count, row_temp=None) -> tuple[torch.Tensor, torch.Tensor]:
    """After the first compaction: the columns that can still win once ``mid``, and then ``lo``, are added, and their count."""
    halves, step, kernels = ensure(layer), _buffers(layer, x), layer._tilelang_vocab_halves_kernels
    next_count, mid_count = step.counts[:1], step.counts[1:]
    given = (step.x_norms, step.zero_temp if row_temp is None else row_temp, row_thresh, u_buf)
    if has_middle(len(x)):
        kernels["middle", tile](step.projected, halves.mid, halves.scale_mid, halves.mid_drop, *given, active_cols, active_count,
                                step.mid_cols, mid_count)
        active_cols, active_count = step.mid_cols, mid_count
    kernels[tile](x, halves.lo, halves.scale_lo, halves.row_drop, *given, active_cols, active_count, step.next_cols, next_count)
    return step.next_cols, next_count
