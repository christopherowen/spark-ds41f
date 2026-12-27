# SPDX-License-Identifier: Apache-2.0
"""TileLang row-marking and tail-expert route pruning kernels for ``lite`` decode.

``mark_lite_rows`` populates ``rows[t]`` per forward token:
- ``0``: stock or steered request, prefill chunk, graph padding, or special/image/DSML
  token (``>= IMAGE_SENTINEL_BASE_ID``) — left 0-ULP untouched;
- ``1``: ``lite`` decode token. Every marked decode row takes the anchor
  mode: a token's pruning must not depend on its position within the step,
  which varies with batch composition and acceptance history. (Mode ``2``
  remains understood by the pruner for rows marked by other producers.)

``prune_lite_routes`` runs on covered intermediate MoE layers only in Case-1
specialized CUDA graphs or active eager lite steps. For rows with ``rows[t] > 0``
and live routes (``topk_ids[t, 0] >= 0``), it sorts the selected experts by
descending unbiased routing weight, caps the active slots to ``anchor_top_k``
(mode ``1``) or ``draft_top_k`` (mode ``2``), drops tail slots beyond ``min_top_k``
whose weight share falls below ``min_weight_share``, sets pruned slots to
``(-1, 0.0)`` so ``moe_dispatch_v41`` skips them completely, and renormalizes the
remaining weights to preserve the row's exact total routed scale.
"""

# No `from __future__ import annotations`: TileLang reads prim_func annotations
# eagerly and symbolic dimensions must resolve at definition time.
from functools import cache

import torch

from vllm.tilelang_utils import T, tilelang
from . import pdl

_THREADS = 128
_DTYPES = {torch.int32: "int32", torch.int64: "int64"}
_SPECIAL_TOKEN_FLOOR = 128800


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def mark_lite_rows_kernel(idx_dtype: str, input_dtype: str):
    tokens = T.dynamic("tokens")
    num_reqs = T.dynamic("num_reqs")
    starts_len = T.dynamic("starts_len")
    max_reqs = T.dynamic("max_reqs")

    @T.prim_func
    def mark_lite_rows(
        rows: T.Tensor((tokens,), T.int32),
        idx_mapping: T.Tensor((num_reqs,), idx_dtype),
        query_start_loc: T.Tensor((starts_len,), T.int32),
        marks: T.Tensor((max_reqs,), T.int32),
        num_computed_tokens: T.Tensor((max_reqs,), T.int32),
        prefill_len: T.Tensor((max_reqs,), T.int32),
        input_ids: T.Tensor((tokens,), input_dtype),
    ):
        with T.Kernel(T.ceildiv(tokens, _THREADS), threads=_THREADS) as bx:
            t = bx * _THREADS + T.get_thread_binding()
            mode = T.alloc_var(T.int32, init=0)
            if t < tokens:
                tok_id = T.cast(input_ids[t], T.int32)
                if (tok_id >= 0) & (tok_id < _SPECIAL_TOKEN_FLOOR):
                    for r in T.serial(num_reqs):
                        q0 = query_start_loc[r]
                        q1 = query_start_loc[r + 1]
                        if (q0 <= t) & (t < q1):
                            slot = idx_mapping[r]
                            if (marks[slot] != 0) & (
                                num_computed_tokens[slot] >= prefill_len[slot]
                            ):
                                mode = T.int32(1)
                rows[t] = mode

    return mark_lite_rows


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def prune_lite_routes_kernel(top_k: int = 6):
    tokens = T.dynamic("tokens")

    @T.prim_func
    def prune_lite_routes(
        topk_ids: T.Tensor((tokens, top_k), T.int64),
        topk_weights: T.Tensor((tokens, top_k), T.float32),
        row_modes: T.Tensor((tokens,), T.int32),
        anchor_top_k: T.int32,
        draft_top_k: T.int32,
        min_top_k: T.int32,
        min_weight_share: T.float32,
    ):
        with T.Kernel(T.ceildiv(tokens, _THREADS), threads=_THREADS) as bx:
            pdl.chain()
            t = bx * _THREADS + T.get_thread_binding()
            ids_local = T.alloc_local((top_k,), T.int64)
            w_local = T.alloc_local((top_k,), T.float32)
            keep_local = T.alloc_local((top_k,), T.int32)
            if t < tokens:
                mode = row_modes[t]
                if mode > 0:
                    for k in T.unroll(top_k):
                        ids_local[k] = topk_ids[t, k]
                        w_local[k] = T.if_then_else(
                            ids_local[k] >= 0, topk_weights[t, k], T.float32(-1.0)
                        )
                    if ids_local[0] >= 0:
                        # Unrolled descending sort by unbiased weight (preserving
                        # deterministic slot order on exact ties).
                        for i in T.unroll(top_k):
                            for j in T.unroll(top_k - 1):
                                if w_local[j] < w_local[j + 1]:
                                    tmp_w = w_local[j]
                                    w_local[j] = w_local[j + 1]
                                    w_local[j + 1] = tmp_w
                                    tmp_id = ids_local[j]
                                    ids_local[j] = ids_local[j + 1]
                                    ids_local[j + 1] = tmp_id

                        total_w = T.alloc_var(T.float32, init=T.float32(0.0))
                        for k in T.unroll(top_k):
                            if ids_local[k] >= 0:
                                total_w = total_w + w_local[k]

                        if total_w > T.float32(0.0):
                            k_cap = T.if_then_else(mode == 1, anchor_top_k, draft_top_k)
                            w_floor = min_weight_share * total_w
                            kept_w = T.alloc_var(T.float32, init=T.float32(0.0))
                            for k in T.unroll(top_k):
                                keep = T.if_then_else(
                                    (ids_local[k] >= 0)
                                    & (k < k_cap)
                                    & ((k < min_top_k) | (w_local[k] >= w_floor)),
                                    1,
                                    0,
                                )
                                keep_local[k] = keep
                                if keep != 0:
                                    kept_w = kept_w + w_local[k]

                            scale = T.if_then_else(
                                kept_w > T.float32(0.0),
                                total_w / kept_w,
                                T.float32(0.0),
                            )
                            for k in T.unroll(top_k):
                                if keep_local[k] != 0:
                                    topk_ids[t, k] = ids_local[k]
                                    topk_weights[t, k] = w_local[k] * scale
                                else:
                                    topk_ids[t, k] = T.int64(-1)
                                    topk_weights[t, k] = T.float32(0.0)

    return prune_lite_routes


@cache
def _bound_mark(idx_dtype: str, input_dtype: str):
    return mark_lite_rows_kernel(idx_dtype, input_dtype)


@cache
def _bound_prune(top_k: int):
    return prune_lite_routes_kernel(top_k)


def mark_lite_rows(
    rows: torch.Tensor,
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    marks: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    prefill_len: torch.Tensor,
    input_ids: torch.Tensor,
) -> None:
    """Populate per-token ``rows`` modes (``0``, ``1``, or ``2``) for the step."""
    if rows.numel() == 0:
        return
    if query_start_loc.shape[0] != idx_mapping.shape[0] + 1:
        raise ValueError(
            f"{idx_mapping.shape[0]} requests need {idx_mapping.shape[0] + 1} "
            f"query bounds, not {query_start_loc.shape[0]}"
        )
    _bound_mark(_DTYPES[idx_mapping.dtype], _DTYPES[input_ids.dtype])(
        rows,
        idx_mapping,
        query_start_loc,
        marks,
        num_computed_tokens,
        prefill_len,
        input_ids,
    )


def prune_lite_routes(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    row_modes: torch.Tensor,
    *,
    anchor_top_k: int,
    draft_top_k: int,
    min_top_k: int,
    min_weight_share: float,
) -> None:
    """Prune tail MoE routes in place for marked lite decode rows."""
    tokens = topk_ids.shape[0]
    if tokens == 0:
        return
    top_k = int(topk_ids.shape[1])
    _bound_prune(top_k)(
        topk_ids,
        topk_weights,
        row_modes[:tokens],
        int(anchor_top_k),
        int(draft_top_k),
        int(min_top_k),
        float(min_weight_share),
    )


__all__ = [
    "mark_lite_rows",
    "mark_lite_rows_kernel",
    "prune_lite_routes",
    "prune_lite_routes_kernel",
]
