# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deterministic per-layer water-filling shard placement for uneven TP shapes.

When a DeepSeek-V4.1 shape has non-divisible output attention groups
(``o_groups = 8`` on TP3, TP5, TP6, TP7) or non-divisible MoE intermediate
blocks (``moe_intermediate_size = 2304`` on TP5, TP7, TP8), static left-packed
sharding assigns the heaviest shards to rank 0 on all 43 target + draft layers
and leaves trailing ranks partially or completely empty. Because vLLM sizes
cluster KV cache capacity from ``min_r(free_memory)`` and sustained throughput
is bounded by peak-node temperature, stacking every full shard onto rank 0
(which already hosts ``APIServer`` and ``EngineCore``) wastes up to 1.02 GiB of
usable KV cache per node and creates a 4-7 C peak-node thermal hotspot.

Both sublayers reduce across TP via summation (``all_reduce`` /
``reduce_scatter``), so permuting which physical TP rank owns logical shard
``s in [0, tp_size)`` on layer ``layer_id`` adds zero collectives and preserves
exact per-shard arithmetic while equalizing per-rank weight memory and thermal
duty across the cluster. Even-TP sublayers (TP1, TP2, TP4, plus MoE on TP3/TP6
and attention on TP8) automatically resolve to the identity permutation.
"""

from __future__ import annotations

import functools
from typing import Any


def is_balanced_placement_enabled() -> bool:
    return True


def last_shard_is_empty(original: int, padded_per_shard: int, tp_size: int) -> bool:
    """Whether padding ``original`` columns to ``tp_size`` equal shards leaves the last
    shard with padding only. Every rank can answer it alone, whichever shard it holds."""
    return (tp_size - 1) * padded_per_shard >= original


def _assign_layer(
    tp_size: int,
    shard_costs: tuple[float, ...],
    total_load: list[float],
    sub_load: list[float],
) -> tuple[int, ...]:
    """Map each physical rank ``r`` to a unique logical shard ``s`` on one layer.

    Equal-cost shards preserve strictly increasing physical-rank order so
    nonzero shards retain monotonic rank ordering wherever ``0``-shards shift.
    """
    if tp_size <= 1 or len(set(shard_costs)) <= 1:
        return tuple(range(tp_size))

    by_cost: dict[float, list[int]] = {}
    for logical_shard, cost in enumerate(shard_costs):
        by_cost.setdefault(cost, []).append(logical_shard)

    remaining_ranks = list(range(tp_size))
    phys_to_logical = [0] * tp_size
    for cost in sorted(by_cost.keys(), reverse=True):
        logical_shards = by_cost[cost]
        k = len(logical_shards)
        chosen = sorted(
            remaining_ranks,
            key=lambda r: (total_load[r] + 0.5 * sub_load[r], sub_load[r], -r),
        )[:k]
        chosen.sort()
        for phys_rank, logical_shard in zip(chosen, logical_shards):
            phys_to_logical[phys_rank] = logical_shard
            total_load[phys_rank] += cost
            sub_load[phys_rank] += cost
            remaining_ranks.remove(phys_rank)
    return tuple(phys_to_logical)


@functools.lru_cache(maxsize=64)
def compute_cluster_shard_plan(
    tp_size: int,
    num_target_layers: int,
    num_draft_layers: int,
    orig_o_groups: int,
    orig_moe_intermediate: int,
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
    """Return ``(attn_perms, moe_perms)`` for ``num_target_layers + num_draft_layers``.

    Each entry ``perms[layer_id]`` is a tuple of length ``tp_size`` mapping
    ``physical_tp_rank -> logical_shard_rank``. DSpark draft layers share one
    common attention permutation so active draft ranks retain the fused 3-layer
    context-KV projection and 3-layer KV cache writer.
    """
    total_layers = max(0, int(num_target_layers)) + max(0, int(num_draft_layers))
    identity = tuple(range(max(1, tp_size)))
    if tp_size <= 1 or total_layers == 0:
        return (identity,) * total_layers, (identity,) * total_layers

    pad_groups = ((orig_o_groups + tp_size - 1) // tp_size) * tp_size
    groups_per_rank = pad_groups // tp_size
    attn_groups = tuple(
        max(0, min(orig_o_groups - s * groups_per_rank, groups_per_rank))
        for s in range(tp_size)
    )

    moe_quantum = tp_size * 64
    pad_moe = ((orig_moe_intermediate + moe_quantum - 1) // moe_quantum) * moe_quantum
    moe_per_rank = pad_moe // tp_size
    moe_cols = tuple(
        max(0, min(orig_moe_intermediate - s * moe_per_rank, moe_per_rank))
        for s in range(tp_size)
    )

    has_empty_attn_rank = 0 in attn_groups
    has_uneven_moe = len(set(moe_cols)) > 1
    if not has_empty_attn_rank and not has_uneven_moe:
        return (identity,) * total_layers, (identity,) * total_layers

    # Approximate MiB weight + thermal cost per logical shard, with a modest
    # initial offset on physical rank 0 for its fixed APIServer / EngineCore load.
    total_load = [20.0 if r == 0 else 0.0 for r in range(tp_size)]
    attn_load = [4.0 if r == 0 else 0.0 for r in range(tp_size)]
    moe_load = [16.0 if r == 0 else 0.0 for r in range(tp_size)]

    target_attn_costs = tuple(g * 15.0 for g in attn_groups)
    target_moe_costs = tuple(m * 0.2305 for m in moe_cols)
    draft_attn_costs = tuple(g * (15.0 * max(1, num_draft_layers)) for g in attn_groups)
    draft_moe_costs = tuple(m * 0.080 for m in moe_cols)

    attn_perms: list[tuple[int, ...]] = []
    moe_perms: list[tuple[int, ...]] = []
    for _ in range(num_target_layers):
        attn_perms.append(
            _assign_layer(tp_size, target_attn_costs, total_load, attn_load)
        )
        moe_perms.append(
            _assign_layer(tp_size, target_moe_costs, total_load, moe_load)
        )

    if num_draft_layers > 0:
        draft_ap = _assign_layer(tp_size, draft_attn_costs, total_load, attn_load)
        for _ in range(num_draft_layers):
            attn_perms.append(draft_ap)
            moe_perms.append(
                _assign_layer(tp_size, draft_moe_costs, total_load, moe_load)
            )

    return tuple(attn_perms), tuple(moe_perms)


def full_head_groups_supported(rank_groups: tuple[int, ...], *, uneven: bool) -> bool:
    """Whether ranks holding ``rank_groups`` output groups can each prefill all heads.

    Every rank must hold at least one group. An even split always qualifies. With
    ``uneven``, so does one whose last rank alone holds fewer (3, 3, 2 on three
    nodes): it is asked for per shape, because the full weights cost each node about
    2 GiB. A rank without heads (five to seven nodes) is not supported.
    """
    if len(rank_groups) < 2 or min(rank_groups) <= 0:
        return False
    if len(set(rank_groups)) == 1:
        return True
    return uneven and len(set(rank_groups[:-1])) == 1 and rank_groups[-1] < rank_groups[0]


def _extract_geometry(hf_config: Any) -> tuple[int, int, int, int]:
    num_target = int(getattr(hf_config, "num_hidden_layers", 40) or 40)
    num_draft = int(
        getattr(hf_config, "n_mtp_layers", None)
        or getattr(hf_config, "num_nextn_predict_layers", None)
        or 3
    )
    orig_groups = int(
        getattr(
            hf_config,
            "original_o_groups",
            getattr(hf_config, "o_groups", 8),
        )
        or 8
    )
    orig_moe = int(
        getattr(
            hf_config,
            "original_moe_intermediate_size",
            getattr(hf_config, "moe_intermediate_size", 2304),
        )
        or 2304
    )
    return num_target, num_draft, orig_groups, orig_moe


def attention_layer_permutation(
    hf_config: Any,
    layer_id: int,
    tp_size: int,
    *,
    balanced: bool | None = None,
) -> tuple[int, ...]:
    enabled = is_balanced_placement_enabled() if balanced is None else bool(balanced)
    if tp_size <= 1 or not enabled:
        return tuple(range(max(1, tp_size)))
    num_target, num_draft, orig_groups, orig_moe = _extract_geometry(hf_config)
    attn_perms, _ = compute_cluster_shard_plan(
        tp_size, num_target, num_draft, orig_groups, orig_moe
    )
    if 0 <= layer_id < len(attn_perms):
        return attn_perms[layer_id]
    return tuple(range(tp_size))


def moe_layer_permutation(
    hf_config: Any,
    layer_id: int,
    tp_size: int,
    *,
    balanced: bool | None = None,
) -> tuple[int, ...]:
    enabled = is_balanced_placement_enabled() if balanced is None else bool(balanced)
    if tp_size <= 1 or not enabled:
        return tuple(range(max(1, tp_size)))
    num_target, num_draft, orig_groups, orig_moe = _extract_geometry(hf_config)
    _, moe_perms = compute_cluster_shard_plan(
        tp_size, num_target, num_draft, orig_groups, orig_moe
    )
    if 0 <= layer_id < len(moe_perms):
        return moe_perms[layer_id]
    return tuple(range(tp_size))


def resolve_attention_shard_rank(
    hf_config: Any, layer_id: int, tp_size: int, physical_tp_rank: int
) -> int:
    perm = attention_layer_permutation(hf_config, layer_id, tp_size)
    if 0 <= physical_tp_rank < len(perm):
        return perm[physical_tp_rank]
    return physical_tp_rank


def resolve_moe_shard_rank(
    hf_config: Any, layer_id: int, tp_size: int, physical_tp_rank: int
) -> int:
    perm = moe_layer_permutation(hf_config, layer_id, tp_size)
    if 0 <= physical_tp_rank < len(perm):
        return perm[physical_tp_rank]
    return physical_tp_rank


__all__ = [
    "attention_layer_permutation",
    "compute_cluster_shard_plan",
    "is_balanced_placement_enabled",
    "moe_layer_permutation",
    "resolve_attention_shard_rank",
    "resolve_moe_shard_rank",
]
