# SPDX-License-Identifier: Apache-2.0
"""Decode MoE tail-expert pruning state and pure-PyTorch reference for ``lite``.

When ``lite.moe`` is enabled, intermediate MoE layers attach a ``LiteMoEPruning``
module to ``DeepseekV4Model`` (with non-persistent ``rows`` buffer so checkpoint
loading is unaffected and CUDA-graph Case 1 captures the GPU buffer address).
Case 0 CUDA graphs (pure stock batches) capture with ``capture_enabled = False``,
recording zero pruning launches and zero overhead on stock requests.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn

from spark_ds41.lite import LiteFeatureConfig, get_lite_config

SPECIAL_TOKEN_FLOOR = 128800


def prune_lite_routes_reference(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    row_modes: torch.Tensor,
    *,
    anchor_top_k: int = 4,
    draft_top_k: int = 3,
    min_top_k: int = 2,
    min_weight_share: float = 0.08,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation matching ``tilelang.lite_moe.prune_lite_routes``."""
    out_ids = topk_ids.clone()
    out_w = topk_weights.clone()
    tokens, top_k = out_ids.shape
    for t in range(tokens):
        mode = int(row_modes[t].item())
        if mode <= 0:
            continue
        row_ids = out_ids[t]
        if int(row_ids[0].item()) < 0:
            continue
        row_w = torch.where(
            row_ids >= 0,
            out_w[t],
            torch.full_like(out_w[t], -1.0),
        )
        # Stable descending sort by unbiased weight.
        order = torch.argsort(row_w, descending=True, stable=True)
        sorted_ids = row_ids[order]
        sorted_w = row_w[order]
        valid = sorted_ids >= 0
        total_w = float(sorted_w[valid].sum().item())
        if total_w <= 0.0:
            continue
        k_cap = anchor_top_k if mode == 1 else draft_top_k
        w_floor = min_weight_share * total_w
        idx_arange = torch.arange(top_k, device=out_ids.device)
        keep = valid & (idx_arange < k_cap) & (
            (idx_arange < min_top_k) | (sorted_w >= w_floor)
        )
        kept_w = float(sorted_w[keep].sum().item())
        scale = (total_w / kept_w) if kept_w > 0.0 else 0.0
        out_ids[t] = torch.where(keep, sorted_ids, torch.full_like(sorted_ids, -1))
        out_w[t] = torch.where(keep, sorted_w * scale, torch.zeros_like(sorted_w))
    return out_ids, out_w


class LiteMoEPruning(nn.Module):
    """Per-model decode MoE tail-expert pruning state for ``lite`` requests."""

    def __init__(
        self,
        *,
        layers: Iterable[int],
        max_tokens: int,
        top_k: int,
        anchor_top_k: int,
        draft_top_k: int,
        min_top_k: int,
        min_weight_share: float,
        adaptive_batch_pruning: bool = False,
    ) -> None:
        super().__init__()
        active = frozenset(int(idx) for idx in layers)
        self.layers: frozenset[int] = active
        self._noop: bool = len(active) == 0
        self.top_k = int(top_k)
        self.anchor_top_k = int(anchor_top_k)
        self.draft_top_k = int(draft_top_k)
        self.min_top_k = int(min_top_k)
        self.min_weight_share = float(min_weight_share)
        self.adaptive_batch_pruning = bool(adaptive_batch_pruning)
        self.register_buffer(
            "rows", torch.zeros(max_tokens, dtype=torch.int32), persistent=False
        )
        self.step_active: bool = False
        self.capture_enabled: bool | None = None
        self._active_rows: torch.Tensor | None = None

    def set_active_rows(self, active_rows: torch.Tensor | None) -> None:
        self._active_rows = active_rows

    def step_rows(self, num_tokens: int) -> torch.Tensor:
        if num_tokens > self.rows.shape[0]:
            raise ValueError(
                f"step has {num_tokens} tokens, above lite_moe buffer {self.rows.shape[0]}"
            )
        return self.rows[:num_tokens]

    def should_launch(self) -> bool:
        if self._noop:
            return False
        if self.capture_enabled is not None:
            return self.capture_enabled
        if self.step_active:
            return True
        return bool(
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        )

    def declare_kernels(self) -> None:
        if self._noop:
            return
        from spark_ds41.tilelang import prepare, lite_moe as tl_lite_moe

        top_k = self.top_k
        prepare.declare(
            lambda: [
                prepare.call(tl_lite_moe.prune_lite_routes_kernel, top_k),
                prepare.call(tl_lite_moe.mark_lite_rows_kernel, "int32", "int32"),
                prepare.call(tl_lite_moe.mark_lite_rows_kernel, "int32", "int64"),
                prepare.call(tl_lite_moe.mark_lite_rows_kernel, "int64", "int32"),
                prepare.call(tl_lite_moe.mark_lite_rows_kernel, "int64", "int64"),
            ]
        )

    def effective_pruning_caps(self, tokens: int) -> tuple[int, int, float]:
        """Return ``(anchor_top_k, draft_top_k, min_weight_share)`` for ``tokens``.

        When ``adaptive_batch_pruning`` is disabled (default), returns the fixed
        configured caps identically for every batch size so decode routing stays
        strictly batch-invariant. When opted in, keeps aggressive tail pruning at
        low concurrency (``tokens <= 24``, ``c = 1..4``), raises draft routing by
        one expert in the mid-batch regime (``25 <= tokens < 96``, ``c = 5..8``)
        where experts are already partially shared across requests, and relaxes
        toward full top-k routing at ``tokens >= 96`` (``c >= 16``). Constant per
        CUDA graph capture bucket and enforces ``draft_top_k <= anchor_top_k``.
        """
        if not self.adaptive_batch_pruning:
            return self.anchor_top_k, self.draft_top_k, self.min_weight_share
        if tokens <= 24:
            eff_anchor = min(self.top_k, max(self.min_top_k, self.anchor_top_k))
            eff_draft = min(eff_anchor, max(self.min_top_k, self.draft_top_k))
            return eff_anchor, eff_draft, self.min_weight_share
        if tokens < 96:
            eff_anchor = min(self.top_k, max(self.min_top_k, self.anchor_top_k))
            eff_draft = min(eff_anchor, max(self.min_top_k, self.draft_top_k + 1))
            return eff_anchor, eff_draft, self.min_weight_share
        eff_anchor = self.top_k
        eff_draft = min(
            eff_anchor, max(self.min_top_k, self.draft_top_k, self.top_k - 1)
        )
        return eff_anchor, eff_draft, 0.0

    def maybe_prune(
        self,
        layer_idx: int,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> None:
        if layer_idx not in self.layers or not self.should_launch():
            return
        tokens = int(topk_ids.shape[0])
        active = self._active_rows if self._active_rows is not None else self.rows
        if tokens == 0 or tokens > active.shape[0]:
            return
        row_modes = active[:tokens]
        eff_anchor, eff_draft, eff_share = self.effective_pruning_caps(tokens)
        if topk_ids.is_cuda:
            from spark_ds41.tilelang.lite_moe import prune_lite_routes

            prune_lite_routes(
                topk_ids,
                topk_weights,
                row_modes,
                anchor_top_k=eff_anchor,
                draft_top_k=eff_draft,
                min_top_k=self.min_top_k,
                min_weight_share=eff_share,
            )
            return
        ref_ids, ref_w = prune_lite_routes_reference(
            topk_ids,
            topk_weights,
            row_modes,
            anchor_top_k=eff_anchor,
            draft_top_k=eff_draft,
            min_top_k=self.min_top_k,
            min_weight_share=eff_share,
        )
        topk_ids.copy_(ref_ids)
        topk_weights.copy_(ref_w)


def build_lite_moe_pruning(
    *,
    num_layers: int,
    moe_layer_indices: Iterable[int],
    max_tokens: int,
    top_k: int = 6,
    lite_cfg: LiteFeatureConfig | None = None,
    vllm_config=None,
) -> LiteMoEPruning | None:
    """Return ``LiteMoEPruning`` when the lite model is served, on multi-layer target models."""
    if num_layers <= 1:
        return None
    cfg = get_lite_config(vllm_config) if lite_cfg is None else lite_cfg
    if not cfg.enabled:
        return None
    moe_cfg = cfg.moe
    if (
        moe_cfg.anchor_top_k >= top_k
        and moe_cfg.draft_top_k >= top_k
        and moe_cfg.min_weight_share <= 0.0
    ):
        return None
    lo = int(moe_cfg.preserve_first_layers)
    hi = int(num_layers) - int(moe_cfg.preserve_last_layers)
    covered = sorted(idx for idx in moe_layer_indices if lo <= int(idx) < hi)
    if not covered:
        return None
    return LiteMoEPruning(
        layers=covered,
        max_tokens=max_tokens,
        top_k=top_k,
        anchor_top_k=moe_cfg.anchor_top_k,
        draft_top_k=moe_cfg.draft_top_k,
        min_top_k=moe_cfg.min_top_k,
        min_weight_share=moe_cfg.min_weight_share,
        adaptive_batch_pruning=moe_cfg.adaptive_batch_pruning,
    )


__all__ = [
    "SPECIAL_TOKEN_FLOOR",
    "LiteMoEPruning",
    "build_lite_moe_pruning",
    "prune_lite_routes_reference",
]
