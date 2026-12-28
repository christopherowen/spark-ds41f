"""The output head's screening copy as two halves of 4 bits: tables, the two kernels and the whole head built on them.

A weight is about ``hi * scale_hi + lo * scale_lo``; a code n in 0..15 stands for (2n - 15) / 32, which BF16 holds exactly.
``lo`` codes what ``hi`` leaves over. Each table holds K / 2 bytes a row: byte c of a 128-column group carries column c in its
low nibble and column c + 64 in its high one. The first pass reads ``hi`` of every row and bounds each score from above with the
residual's norm; the second reads ``lo`` of the rows that can still win and subtracts what the smaller residual saves.
"""

import tilelang
import tilelang.language as T
import torch

from spark_ds41.tilelang import pdl
from spark_ds41.tilelang.vocab import (
    _EVICT_FIRST_16B_HEADER,
    _GREEDY_HEADER,
    _SINGLE_TILE_EVICT_MIN_ELEMS,
    GROUP,
    HALF,
    VEC,
    _coupled_full_header,
)

CLIPS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.17, 0.14, 0.12, 0.1)

HEADER = r"""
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
    const float* __restrict__ drop,
    const float* __restrict__ x_norm,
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
      const float xn = x_norm[row];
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
#define vllm_vocab_lower_half_epilogue_clocal(BM, BN, THREADS, slo, drop, xnorm, rtemp, rthresh, ubuf, cols_sh, s_mask, ncols, ncnt, by, bx, M, N, num_active, tx) \
  vllm_vocab_lower_half_epilogue<BM, BN, THREADS>(C_local, slo, drop, xnorm, rtemp, rthresh, ubuf, cols_sh, s_mask, ncols, ncnt, by, bx, M, N, num_active, tx)
"""

NO_WARP_SPLIT = {tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}


def codes_and_values(w):
    """``(codes, scale, values)`` of FP32 rows; the scale has the least residual norm."""
    amax = w.abs().amax(1).clamp_min(1e-20)
    best, scale = torch.full_like(amax, float("inf")), torch.zeros_like(amax)
    for clip in CLIPS:
        s = amax * clip * (32.0 / 15.0)
        n = torch.round((w / s[:, None] * 32.0 + 15.0) / 2.0).clamp_(0, 15)
        error = torch.linalg.vector_norm(w - (2 * n - 15) / 32.0 * s[:, None], dim=1)
        better = error < best
        best, scale = torch.where(better, error, best), torch.where(better, s, scale)
    codes = torch.round((w / scale[:, None] * 32.0 + 15.0) / 2.0).clamp_(0, 15)
    return codes.to(torch.uint8), scale, (2 * codes - 15) / 32.0 * scale[:, None]


def pack_codes(codes):
    rows, k = codes.shape
    grouped = codes.view(rows, k // GROUP, 2, HALF)
    return (grouped[:, :, 0] | (grouped[:, :, 1] << 4)).reshape(rows, k // 2).contiguous()


def build_tables(weight, rows_at_once=4096):
    """``dict(hi, lo, scale_hi, scale_lo, bound, drop)`` of a BF16 head: ``bound`` for the first pass, ``drop`` what the
    second takes off it (rounded down). The allowance for FP32 arithmetic is the serving table's."""
    parts = []
    for w in weight.split(rows_at_once):
        w = w.float()
        hi, scale_hi, v_hi = codes_and_values(w)
        rest = w - v_hi
        lo, scale_lo, v_lo = codes_and_values(rest)
        slack = torch.linalg.vector_norm(w, dim=1) * 5e-4 + 1e-7
        one = torch.linalg.vector_norm(rest, dim=1) * 1.0005 + slack
        two = torch.linalg.vector_norm(rest - v_lo, dim=1) * 1.0005 + slack
        parts.append((pack_codes(hi), pack_codes(lo), scale_hi, scale_lo, one, (one - two) * 0.99999))
    return dict(zip(("hi", "lo", "scale_hi", "scale_lo", "bound", "drop"), (torch.cat(p) for p in zip(*parts))))


@tilelang.jit(pass_configs=NO_WARP_SPLIT)
def first_half_partials(
    N: int, K: int, block_M: int = 16, block_N: int = 32, num_stages: int = 4, threads: int = 128, step_groups: int = 2,
    act_stages: int | None = None, coupled: bool = False,
):
    """``screen_vocab_greedy_partials`` (``coupled``: ``screen_vocab_coupled_partials``) for FP32 heads on the upper halves."""
    STEP, HSTEP = GROUP * step_groups, HALF * step_groups
    steps = K // STEP
    slices = HALF // VEC
    items = block_N * step_groups * slices
    num_tiles = (N + block_N - 1) // block_N
    warps_n = (threads // 32) // (1 if block_M == 16 else 2)
    M = T.dynamic("M")
    source = (_coupled_full_header() if coupled else _GREEDY_HEADER) + HEADER
    if block_M == 16 and N * K > _SINGLE_TILE_EVICT_MIN_ELEMS:
        source += _EVICT_FIRST_16B_HEADER

    @T.prim_func
    def vocab_first_half_partials(
        A: T.Tensor((M, K), T.bfloat16),
        W_hi: T.Tensor((N, K // 2), T.uint8),
        row_scale: T.Tensor((N,), T.float32),
        row_bound: T.Tensor((N,), T.float32),
        x_norm: T.Tensor((M,), T.float32),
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
                T.serial(steps) if num_stages <= 1
                else T.Pipelined(steps, order=[0, 1, 2, 3], stage=[act_stage, 0, last, last])
            ):
                T.copy(A[by * block_M, s * STEP], A_shared)
                T.copy(W_hi[bx * block_N, s * HSTEP], q_shared)
                for step in T.serial(T.ceildiv(items, threads)):
                    item = step * threads + tx
                    if items % threads == 0 or item < items:
                        j = item // (step_groups * slices)
                        g = item // slices % step_groups
                        c = item % slices * VEC
                        for v in T.vectorized(VEC):
                            codes[v] = q_shared[j, g * HALF + c + v]
                        T.call_extern("handle", "vllm_vocab_decode_q4_vec32", T.address_of(codes[0]),
                                      T.address_of(out_a[0]), T.address_of(out_b[0]))
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + c + v] = out_a[v]
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + HALF + c + v] = out_b[v]
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            if coupled:
                T.call_extern(
                    "handle", "vllm_vocab_coupled_screen_epilogue_clocal", block_M, block_N, threads, 0,
                    T.address_of(row_scale[0]), T.address_of(row_bound[0]), T.address_of(x_norm[0]), T.address_of(row_temp[0]),
                    T.address_of(row_word_seed[0]), T.address_of(cut_cols[0]), T.address_of(u_buf[0, 0]), T.address_of(smem_v[0]),
                    T.address_of(smem_i[0]), T.address_of(smem_u[0]), T.address_of(partial_vals[0, 0]),
                    T.address_of(partial_idxs[0, 0]), T.address_of(tile_max_u[0, 0]), by, bx, M, N, vocab, vocab_start, num_tiles, tx)
            else:
                T.call_extern(
                    "handle", "vllm_vocab_screen_epilogue_clocal", block_M, block_N, threads, 0,
                    T.address_of(row_scale[0]), T.address_of(row_bound[0]), T.address_of(x_norm[0]), T.address_of(cut_cols[0]),
                    T.address_of(u_buf[0, 0]), T.address_of(smem_v[0]), T.address_of(smem_i[0]), T.address_of(smem_u[0]),
                    T.address_of(partial_vals[0, 0]), T.address_of(partial_idxs[0, 0]), T.address_of(tile_max_u[0, 0]),
                    by, bx, M, N, vocab, num_tiles, tx)

    return vocab_first_half_partials


@tilelang.jit(pass_configs=NO_WARP_SPLIT)
def second_half_columns(N: int, K: int, block_M: int = 16, block_N: int = 8, threads: int = 32, step_groups: int = 2, grid_x: int = 384):
    """The lower halves of ``active_cols`` against every token row: the columns that some row can still pick, compacted."""
    STEP = GROUP * step_groups
    steps = K // STEP
    slices = HALF // VEC
    items = block_N * step_groups * slices
    assert block_N <= 32 and steps % 2 == 0 and items % threads == 0
    loads = items // threads
    launch_x = min(grid_x, (N + block_N - 1) // block_N)
    M = T.dynamic("M")

    @T.prim_func
    def vocab_second_half_columns(
        A: T.Tensor((M, K), T.bfloat16),
        W_lo: T.Tensor((N, K // 2), T.uint8),
        scale_lo: T.Tensor((N,), T.float32),
        drop: T.Tensor((N,), T.float32),
        x_norm: T.Tensor((M,), T.float32),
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
            T.import_source(_GREEDY_HEADER + HEADER)
            A_shared = T.alloc_shared((block_M, STEP), T.bfloat16)
            B_shared = T.alloc_shared((block_N, STEP), T.bfloat16)
            cols_shared = T.alloc_shared((block_N,), T.int32)
            s_mask = T.alloc_shared((2,), T.int32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            now = T.alloc_local((loads, VEC), T.uint8)
            ahead = T.alloc_local((loads, VEC), T.uint8)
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
                for half in T.serial(steps // 2):
                    for odd in range(2):
                        s = half * 2 + odd
                        src, dst = (now, ahead) if odd == 0 else (ahead, now)
                        T.copy(A[by * block_M, s * STEP], A_shared)
                        if s + 1 < steps:
                            for i in range(loads):
                                item = i * threads + tx
                                for v in T.vectorized(VEC):
                                    dst[i, v] = W_lo[cols_shared[item // (step_groups * slices)],
                                                     (s + 1) * (STEP // 2) + item // slices % step_groups * HALF + item % slices * VEC + v]
                        for i in range(loads):
                            item = i * threads + tx
                            j = item // (step_groups * slices)
                            at = item // slices % step_groups * GROUP + item % slices * VEC
                            T.call_extern("handle", "vllm_vocab_decode_q4_vec32", T.address_of(src[i, 0]),
                                          T.address_of(out_a[0]), T.address_of(out_b[0]))
                            for v in T.vectorized(VEC):
                                B_shared[j, at + v] = out_a[v]
                            for v in T.vectorized(VEC):
                                B_shared[j, at + HALF + v] = out_b[v]
                        T.sync_threads()
                        T.gemm(A_shared, B_shared, C_local, transpose_B=True)
                        T.sync_threads()
                T.call_extern(
                    "handle", "vllm_vocab_lower_half_epilogue_clocal", block_M, block_N, threads,
                    T.address_of(scale_lo[0]), T.address_of(drop[0]), T.address_of(x_norm[0]), T.address_of(row_temp[0]),
                    T.address_of(row_thresh[0]), T.address_of(u_buf[0, 0]), T.address_of(cols_shared[0]), T.address_of(s_mask[0]),
                    T.address_of(next_cols[0]), T.address_of(next_count[0]), by, bx, M, N, num_active, tx)

    return vocab_second_half_columns


class TwoPassHead:
    """The whole head of a prepared one-Spark ``layer`` (FP32 logits) with the two halves in place of the 8-bit pass."""

    def __init__(self, layer, tables, first=None, second=None, refine_grid=None):
        from spark_ds41.tilelang import vocab as v

        self.v, self.layer, self.t = v, layer, tables
        self.n, self.k = int(layer.weight.shape[0]), layer.packed_bf16_in_features
        self.first, self.second, self.refine_grid = first or {}, second or {}, refine_grid
        self.kernels = {}

    def _kernels(self, tile, coupled):
        v, n, k = self.v, self.n, self.k
        if (tile, coupled) not in self.kernels:
            config = self.first.get(tile) or v.screen_tile_config(tile, k)
            screen = first_half_partials(n, k, block_M=tile, coupled=coupled, **config)
            wide = dict(block_N=32, threads=128 if tile == 32 else 256, step_groups=1, grid_x=192)
            second = second_half_columns(n, k, block_M=tile, **(self.second.get(tile) or ({} if tile == 16 else wide)))
            refine = None
            if self.refine_grid and tile == 16:
                r_bn, r_th, r_sg = v._refine_tile_config(n, k, tile, config)
                fn = v.refine_vocab_coupled_partials if coupled else v.refine_vocab_greedy_partials
                refine = fn(n, k, self.layer.packed_bf16_exponent_base, block_M=tile, block_N=r_bn, threads=r_th,
                            step_groups=r_sg, out_dtype=T.float32, grid_x=self.refine_grid)
            self.kernels[tile, coupled] = screen, second, refine
        return self.kernels[tile, coupled]

    def _buffers(self, rows, refine_tiles, tiles, device):
        b = self.v._vocab_screen_buffers(self.layer, rows, self.n, tiles, 4, device, refine_num_tiles=refine_tiles)
        if not hasattr(self, "next"):
            self.next = (torch.empty(self.n, dtype=torch.int32, device=device), torch.zeros(1, dtype=torch.int32, device=device),
                         torch.zeros(128, device=device), torch.zeros(128, dtype=torch.uint32, device=device))
        return b

    def greedy(self, x, top_k=1, second=True):
        v, layer, t = self.v, self.layer, self.t
        rows, tile = len(x), v.row_tile(len(x))
        xnorm, _, thresh, compact, refine, finish, tiles = layer.tilelang_vocab_greedy[tile]
        screen, lower, own_refine = self._kernels(tile, False)
        refine_tiles = layer._tilelang_vocab_refine_num_tiles[tile]
        pv, pi, pairs, tile_u, u, xn, cut, cols, count, no_cut, rv, ri = self._buffers(rows, refine_tiles, tiles, x.device)
        next_cols, next_count, temp, seed = self.next
        temp, seed = temp[:rows], seed[:rows]
        tol = v._ensure_screen_weights(layer)[3]
        topk = torch.zeros((rows, 2 * top_k), device=x.device) if top_k > 1 else None
        xnorm(x, xn, count, no_cut)
        next_count.zero_()
        screen(x, t["hi"], t["scale_hi"], t["bound"], xn, temp, seed, no_cut, pv, pi, tile_u, u, self.n, 0)
        thresh(x, layer.weight, layer.weight_exception_entries, layer.weight_row_offsets, xn, tol, pv, pi, tile_u, u, cut, self.n, top_k)
        compact(cut, tile_u, u, cols, count, self.n)
        self.after_first = count
        if second:
            lower(x, t["lo"], t["scale_lo"], t["drop"], xn, temp, cut, u, cols, count, next_cols, next_count)
            cols, count = next_cols, next_count
        self.after_second = count
        (own_refine or refine)(x, layer.weight, layer.weight_exception_entries, layer.weight_row_offsets, cols, count, no_cut, u, rv, ri)
        finish(rv, ri, u, cols, count, pairs, topk.view(-1) if top_k > 1 else pairs.view(-1), 0, top_k)
        return (pairs, topk) if top_k > 1 else pairs

    def sampled(self, x, expanded_idx_mapping, temperature, seeds, pos, second=True):
        v, layer, t = self.v, self.layer, self.t
        rows, tile = len(x), v.row_tile(len(x))
        xnorms, _, thresh, all_thresh, compact, refine, finish, tiles = layer.tilelang_vocab_coupled[tile]
        screen, lower, own_refine = self._kernels(tile, True)
        refine_tiles = layer._tilelang_vocab_coupled_refine_num_tiles[tile]
        pv, pi, pairs, tile_u, u, xn, cut, cols, count, no_cut, rv, ri = self._buffers(rows, refine_tiles, tiles, x.device)
        next_cols, next_count, _, _ = self.next
        temp = torch.empty(rows, device=x.device)
        seed = torch.empty(rows, dtype=torch.uint32, device=x.device)
        low = torch.empty((rows, 4), device=x.device)
        tol = v._ensure_screen_weights(layer)[3]
        entries = v._nonempty_exc_entries(layer)
        xnorms["int64"](x, expanded_idx_mapping, temperature, seeds, pos, xn, temp, seed, count, no_cut)
        next_count.zero_()
        screen(x, t["hi"], t["scale_hi"], t["bound"], xn, temp, seed, no_cut, pv, pi, tile_u, u, self.n, 0)
        thresh(x, layer.weight, entries, layer.weight_row_offsets, xn, tol, temp, seed, pv, pi, low, self.n, 0, 1)
        all_thresh(low, cut, 1)
        compact(cut, tile_u, u, cols, count, self.n)
        self.after_first = count
        if second:
            lower(x, t["lo"], t["scale_lo"], t["drop"], xn, temp, cut, u, cols, count, next_cols, next_count)
            cols, count = next_cols, next_count
        self.after_second = count
        (own_refine or refine)(x, layer.weight, entries, layer.weight_row_offsets, cols, count, no_cut, temp, seed, u, rv, ri, 0)
        finish(rv, ri, u, cols, count, pairs, pairs.view(-1), 0, 1)
        return pairs
