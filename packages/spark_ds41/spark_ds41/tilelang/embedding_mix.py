# SPDX-License-Identifier: Apache-2.0
"""Precomputed coefficients for the first text-only entry of V4.1 Flash.

Build a new table from immutable, replicated token embeddings and the first
layer's weights after every load. Never index this table for supplied or
modified embeddings, adapter overrides, or subsequent layers. A distinct
last row represents the zero vector used in sequence-parallel padding.
"""

from collections.abc import Callable

from functools import cache

import tilelang
import tilelang.language as T
import torch

from spark_ds41.tilelang import pdl, prepare as jit_prepare
from spark_ds41.tilelang.gemm import cast_block_mxfp8


@torch.no_grad()
def build_table(
    lookup: Callable[[torch.Tensor], torch.Tensor],
    vocab_size: int,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    *,
    chunk: int = 1024,
    reference_fp32: bool = False,
) -> torch.Tensor:
    """Store 24 FP32 coefficients and the inverse RMS for each vocabulary ID.

    The default uses FP64 arithmetic at load time and a two-float inverse.
    The FP32 control uses the full four-stream matrix. Its batch size matters.
    """
    if fn.shape != (24, 4 * 5120) or scale.shape != (3,) or base.shape != (24,):
        raise ValueError("Expected first-layer Flash mHC weights")
    if chunk < 1 or vocab_size < 1:
        raise ValueError("Empty vocabulary or invalid chunk")
    if reference_fp32 and torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("The FP32 control requires IEEE matmul")
    device = fn.device
    dtype = torch.float32 if reference_fp32 else torch.float64
    correct_rounding = not reference_fp32
    if reference_fp32:
        weights = fn.float().T
    else:
        weights = fn.view(24, 4, 5120).double().sum(1).T
    scales = torch.cat(
        (scale[0].expand(4), scale[1].expand(4), scale[2].expand(16))
    ).to(dtype)
    bias = base.to(dtype)
    table = torch.empty(
        (vocab_size, 26 if correct_rounding else 25), device=device, dtype=torch.float32
    )
    for start in range(0, vocab_size, chunk):
        end = min(start + chunk, vocab_size)
        ids = torch.arange(start, end, device=device, dtype=torch.int64)
        embedding = lookup(ids)
        if embedding.shape != (end - start, 5120) or embedding.dtype != torch.bfloat16:
            raise ValueError("Expected unpacked BF16 vocabulary rows")
        x = embedding.to(dtype)
        inv = torch.rsqrt(x.square().mean(1, keepdim=True) + 1e-20)
        if reference_fp32:
            # The reference computes two separate sums of squares.
            streams = x[:, None, :].expand(-1, 4, -1).contiguous()
            proj = streams.flatten(1) @ weights
            ss = streams.square().sum((1, 2)).unsqueeze(1)
            mix_inv = torch.rsqrt(ss / (4 * 5120) + 1e-20)
        else:
            proj = x @ weights
            mix_inv = inv
        z = (proj * mix_inv) * scales + bias
        pre = z[:, :4].sigmoid() + 1e-6
        post = 2 * z[:, 4:8].sigmoid()
        mix = z[:, 8:].reshape(-1, 4, 4).softmax(-1) + 1e-6
        mix = mix / (mix.sum(1, keepdim=True) + 1e-6)
        for _ in range(19):
            mix = mix / (mix.sum(2, keepdim=True) + 1e-6)
            mix = mix / (mix.sum(1, keepdim=True) + 1e-6)
        fields = [pre, post, mix.flatten(1), inv]
        if correct_rounding:
            fields.append(inv - inv.float().double())
        table[start:end] = torch.cat(fields, dim=1)
    if not torch.isfinite(table).all().item():
        raise ValueError("Nonfinite first-layer coefficients")
    return table


# BF16 inputs multiply exactly in FP32 for the range of these weights.
# Keep the residual of the high product and the low part of the reciprocal.
# FastTwoSum moves a full ULP before we check for a BF16 rounding tie.
_ROUND_HEADER = r"""
__device__ __forceinline__ float spark_norm_product(
    float x, float w, float inv, float tail) {
  const float p = __fmul_rn(x, w);
  const float hi = __fmul_rn(p, inv);
  const float lo = __fadd_rn(__fmaf_rn(p, inv, -hi), __fmul_rn(p, tail));
  const float sum = __fadd_rn(hi, lo);
  const float err = __fadd_rn(__fsub_rn(hi, sum), lo);
  unsigned bits = __float_as_uint(sum);
  if ((bits & 65535u) == 32768u && err != 0.f)
    bits += (sum > 0.f) == (err > 0.f) ? 1u : -1u;
  return __uint_as_float(bits);
}
"""


@tilelang.jit
def embedding_mix_kernel(id_dtype: str, width: int, write_bf16: bool, threads: int):
    rows = T.dynamic("rows")
    vocab = T.dynamic("vocab")

    @T.prim_func
    def embedding_mix(
        ids: T.Tensor((rows,), id_dtype),
        X: T.Tensor((rows, 5120), T.bfloat16),
        table: T.Tensor((vocab, width), T.float32),
        W: T.Tensor((5120,), T.bfloat16),
        R: T.Tensor((rows, 4, 5120), T.bfloat16),
        Post: T.Tensor((rows, 4), T.float32),
        Mix: T.Tensor((rows, 4, 4), T.float32),
        Y: T.Tensor((rows, 5120), T.bfloat16),
        Pre: T.Tensor((rows, 4), T.float32),
        Q: T.Tensor((rows, 5120), T.float8_e4m3fn),
        S: T.Tensor((rows, 160), T.uint8),
    ):
        with T.Kernel(640 // threads, rows, threads=threads) as (part, row):
            pdl.chain()
            tx = T.get_thread_binding()
            col = (part * threads + tx) * 8
            token = T.alloc_var(T.int64, init=T.cast(ids[row], T.int64))
            # The last row holds the mix for zero-filled padding.
            idx = T.alloc_var(
                T.int32, init=T.if_then_else(
                    (token >= 0) & (token < vocab), T.cast(token, T.int32), vocab - 1
                )
            )
            if part == 0:
                if tx < 4:
                    Pre[row, tx] = table[idx, tx]
                    Post[row, tx] = table[idx, tx + 4]
                if tx < 16:
                    Mix[row, tx // 4, tx % 4] = table[idx, tx + 8]

            x = T.alloc_local((8,), T.bfloat16)
            w = T.alloc_local((8,), T.bfloat16)
            y = T.alloc_local((8,), T.bfloat16)
            q = T.alloc_local((8,), T.float8_e4m3fn)
            inv = T.alloc_var(T.float32, init=table[idx, 24])
            for v in T.vectorized(8):
                x[v] = X[row, col + v]
                w[v] = W[col + v]
            for stream in T.unroll(4):
                for v in T.vectorized(8):
                    R[row, stream, col + v] = x[v]
            if width == 26:
                T.import_source(_ROUND_HEADER)
                tail = T.alloc_var(T.float32, init=table[idx, 25])
                for v in T.unroll(8):
                    y[v] = T.cast(T.call_extern(
                        T.float32, "spark_norm_product", T.cast(x[v], T.float32),
                        T.cast(w[v], T.float32), inv, tail,
                    ), T.bfloat16)
            else:
                for v in T.unroll(8):
                    y[v] = T.cast(
                        T.cast(x[v], T.float32) * inv * T.cast(w[v], T.float32),
                        T.bfloat16,
                    )
            if write_bf16:
                for v in T.vectorized(8):
                    Y[row, col + v] = y[v]
            cast_block_mxfp8(y, q, 8, Q, S, row, col)

    return embedding_mix


_kernel = cache(embedding_mix_kernel)
_ID_DTYPES = {torch.int32: "int32", torch.int64: "int64"}


def declare(mode: str) -> None:
    width = 25 if mode == "reference" else 26
    variants = [
        (dtype, width, write, threads)
        for dtype in _ID_DTYPES.values()
        for write in (False, True)
        for threads in (32, 128)
    ]
    jit_prepare.declare(
        lambda: [jit_prepare.call(embedding_mix_kernel, *args) for args in variants],
        bind=lambda: [_kernel(*args) for args in variants],
    )


def entry(ids, x, meta, weight, *, write_bf16=True):
    """Produce the same buffer layout as TileLangMHC.pre for valid text rows.

    The caller must pass the same valid token IDs that produced x, including
    any ID remapping. The table must originate from that exact weight set.
    """
    from spark_ds41.tilelang.linear import empty_mxfp8

    n = ids.numel()
    if (
        ids.ndim != 1
        or ids.dtype not in (torch.int32, torch.int64)
        or x.shape != (n, 5120)
        or weight.shape != (5120,)
        or meta.ndim != 2
        or meta.size(1) not in (25, 26)
        or not meta.size(0)
        or meta.dtype != torch.float32
        or x.dtype != torch.bfloat16
        or weight.dtype != x.dtype
        or not x.is_cuda
        or not all(t.is_contiguous() and t.device == x.device for t in (ids, x, meta, weight))
    ):
        raise ValueError("Incompatible first-layer inputs")
    residual = x.new_empty((n, 4, 5120))
    pre = meta.new_empty((n, 4))
    post = meta.new_empty((n, 4))
    mix = meta.new_empty((n, 4, 4))
    y = torch.empty_like(x)
    cast = empty_mxfp8(y)
    if n:
        kernel = _kernel(_ID_DTYPES[ids.dtype], meta.size(1), write_bf16, 32 if n <= 8 else 128)
        kernel(
            ids, x, meta, weight, residual, post, mix, y, pre,
            cast.values[:n], cast.scales[:n],
        )
    return residual, post, mix, y, pre, cast


@torch.no_grad()
def prepare(model, mode):
    """Build the table on the rank that owns layer zero after loading."""
    if mode not in ("math", "reference"):
        raise ValueError("Choose math or reference")
    cfg = model.config
    if (
        model.start_layer != 0
        or model.end_layer < 1
        or getattr(model.embed_tokens, "tp_size", None) != 1
        or cfg.hidden_size != 5120
        or cfg.hc_mult != 4
        or cfg.hc_sinkhorn_iters != 20
        or cfg.hc_eps != 1e-6
        or cfg.rms_norm_eps != 1e-20
        or getattr(cfg, "hc_post_alpha", 2) != 2
    ):
        raise ValueError("Expected replicated Flash embeddings and unmodified mHC parameters")
    layer = model.layers[0]
    weights = layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base
    use_ref = mode == "reference"
    table = build_table(
        model.embed_tokens, cfg.vocab_size, *weights,
        chunk=256 if use_ref else 1024, reference_fp32=use_ref,
    )
    # Sequence-parallel tails have zero embeddings, distinct from token zero.
    pad = build_table(
        lambda ids: torch.zeros((1, 5120), device=ids.device, dtype=torch.bfloat16),
        1, *weights, reference_fp32=use_ref,
    )
    return torch.cat((table, pad))


def maybe_entry(
    ids, x, meta, weight, *, sp=None, write_bf16=True,
):
    """Use only the original text lookup. None requests the normal model path."""
    if ids is None or meta is None or ids.ndim != 1 or x.ndim != 2:
        return None
    if sp is not None:
        if ids.numel() != sp.num_tokens or x.shape[0] != sp.local_rows:
            return None
        ids = ids[sp.start : sp.start + sp.real_rows]
        if sp.local_rows > sp.real_rows:
            ids = torch.nn.functional.pad(
                ids, (0, sp.local_rows - sp.real_rows), value=meta.shape[0] - 1
            )
    if ids.numel() != x.shape[0] or not x.is_contiguous() or not ids.is_contiguous():
        return None
    from spark_ds41.tilelang.mhc import wait_sinkhorn

    wait_sinkhorn(x.device)
    return entry(ids, x, meta, weight, write_bf16=write_bf16)
