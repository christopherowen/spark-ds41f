# SPDX-License-Identifier: Apache-2.0
"""Decode MoE tail-expert pruning state and pure-PyTorch reference for ``turbo``.

When ``turbo.moe`` is enabled, intermediate MoE layers attach a ``TurboMoEPruning``
module to ``DeepseekV4Model`` (with non-persistent ``rows`` buffer so checkpoint
loading is unaffected and CUDA-graph Case 1 captures the GPU buffer address).
Case 0 CUDA graphs (pure stock batches) capture with ``capture_enabled = False``,
recording zero pruning launches and zero overhead on stock requests.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn

from spark_ds41.turbo import TurboFeatureConfig, get_turbo_config

SPECIAL_TOKEN_FLOOR = 128800


def prune_turbo_routes_reference(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    row_modes: torch.Tensor,
    *,
    anchor_top_k: int = 4,
    draft_top_k: int = 3,
    min_top_k: int = 2,
    min_weight_share: float = 0.08,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation matching ``tilelang.turbo_moe.prune_turbo_routes``."""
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


class TurboMoEPruning(nn.Module):
    """Per-model decode MoE tail-expert pruning state for ``turbo`` requests."""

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
                f"step has {num_tokens} tokens, above turbo_moe buffer {self.rows.shape[0]}"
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
        from spark_ds41.tilelang import prepare, turbo_moe as tl_turbo_moe

        top_k = self.top_k
        prepare.declare(
            lambda: [
                prepare.call(tl_turbo_moe.prune_turbo_routes_kernel, top_k),
                prepare.call(tl_turbo_moe.mark_turbo_rows_kernel, "int32", "int32"),
                prepare.call(tl_turbo_moe.mark_turbo_rows_kernel, "int32", "int64"),
                prepare.call(tl_turbo_moe.mark_turbo_rows_kernel, "int64", "int32"),
                prepare.call(tl_turbo_moe.mark_turbo_rows_kernel, "int64", "int64"),
            ]
        )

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
        if topk_ids.is_cuda:
            from spark_ds41.tilelang.turbo_moe import prune_turbo_routes

            prune_turbo_routes(
                topk_ids,
                topk_weights,
                row_modes,
                anchor_top_k=self.anchor_top_k,
                draft_top_k=self.draft_top_k,
                min_top_k=self.min_top_k,
                min_weight_share=self.min_weight_share,
            )
            return
        ref_ids, ref_w = prune_turbo_routes_reference(
            topk_ids,
            topk_weights,
            row_modes,
            anchor_top_k=self.anchor_top_k,
            draft_top_k=self.draft_top_k,
            min_top_k=self.min_top_k,
            min_weight_share=self.min_weight_share,
        )
        topk_ids.copy_(ref_ids)
        topk_weights.copy_(ref_w)


def build_turbo_moe_pruning(
    *,
    num_layers: int,
    moe_layer_indices: Iterable[int],
    max_tokens: int,
    top_k: int = 6,
    turbo_cfg: TurboFeatureConfig | None = None,
    vllm_config=None,
) -> TurboMoEPruning | None:
    """Return ``TurboMoEPruning`` when ``turbo.moe`` is active on multi-layer target models."""
    if num_layers <= 1:
        return None
    cfg = get_turbo_config(vllm_config) if turbo_cfg is None else turbo_cfg
    if not cfg.enabled or not cfg.moe.enabled:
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
    return TurboMoEPruning(
        layers=covered,
        max_tokens=max_tokens,
        top_k=top_k,
        anchor_top_k=moe_cfg.anchor_top_k,
        draft_top_k=moe_cfg.draft_top_k,
        min_top_k=moe_cfg.min_top_k,
        min_weight_share=moe_cfg.min_weight_share,
    )


__all__ = [
    "SPECIAL_TOKEN_FLOOR",
    "TurboMoEPruning",
    "build_turbo_moe_pruning",
    "prune_turbo_routes_reference",
]
