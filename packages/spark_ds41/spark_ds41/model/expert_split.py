# SPDX-License-Identifier: Apache-2.0
"""An even split of the routed experts where the node count leaves half a block over.

The expert kernels take a rank's intermediate width in steps of 64 columns. On eight
nodes 2,304 columns are 4.5 steps a rank, so the stock layout pads every rank to 320:
seven ranks hold 320 columns of every expert and one holds 64, and each layer waits for
the widest rank. Here every rank holds its even 288.

Storage stays 320 columns wide: 288 columns of weights and 32 of zeros. The one-bit
decode kernels leave those zeros in memory (``half_slab``). Every other kernel computes
them and gives the right sum, at the cost of a stock rank with 320 columns.

The sum over the ranks is the same sum of the same 2,304 products, cut in other places,
so its last bits differ from the stock layout's, as they do between node counts. Every
kernel of a rank reads one storage, so a row still has one result at every batch size.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any

# The expert kernels' step in a rank's intermediate width.
BLOCK_COLUMNS = 64
# Columns that share one weight scale, and the zeros of the last block.
SCALE_COLUMNS = 32
# Two packed E2M1 weights a byte.
WEIGHTS_PER_BYTE = 2
# The down projection's kernels take 128-column tiles, then a tail of one block.
MIN_STORED_COLUMNS = 2 * 128 + BLOCK_COLUMNS


@dataclass(frozen=True)
class ExpertSplit:
    """One rank's even part of every expert's ``total`` columns."""

    total: int
    tp_size: int
    rank: int

    @property
    def columns(self) -> int:
        return self.total // self.tp_size

    @property
    def stored(self) -> int:
        """Columns in storage: the part and its zeros."""
        return self.columns + SCALE_COLUMNS

    @property
    def start(self) -> int:
        return self.rank * self.columns


def expert_split(total: int, tp_size: int, rank: int) -> ExpertSplit | None:
    """This rank's split, or None where the stock layout is even already or an even part
    does not end in the middle of a block."""
    if tp_size < 2 or total % tp_size:
        return None
    split = ExpertSplit(int(total), int(tp_size), int(rank))
    if split.columns % BLOCK_COLUMNS != BLOCK_COLUMNS - SCALE_COLUMNS:
        return None
    # ``half_slab`` halves the block after the last whole 128-column tile.
    if split.stored < MIN_STORED_COLUMNS or split.stored % 128 != BLOCK_COLUMNS:
        return None
    return split


def layer_split(
    vllm_config: Any, total: int, tp_size: int, rank: int
) -> ExpertSplit | None:
    """The split of a target layer under construction, or None for the stock layout.

    Expert slots keep the stock layout, which their packs hold. The model gives a layer
    its slots only after it has built all layers, so this asks the configuration."""
    from spark_ds41.cluster_features import get_expert_offload_config

    if get_expert_offload_config(vllm_config).enabled:
        return None
    return expert_split(total, tp_size, rank)


def _scaled(columns: int, size: int, total: int) -> int:
    """``columns`` of ``total`` in the units of a dimension of ``size`` entries: a
    column, a packed byte or a scale block."""
    entries, rest = divmod(columns * size, total)
    if rest:
        raise ValueError(
            f"{columns} of {total} columns do not end on an entry of {size}"
        )
    return entries


def _load_part(
    routed: Any,
    split: ExpertSplit,
    *,
    shard_dim: int,
    expert_data: Any,
    shard_id: str,
    loaded_weight: Any,
    tp_rank: int,
    is_scale: bool = False,
) -> None:
    """``RoutedExperts._load_model_weight_or_group_weight_scale`` for a split layer: cuts
    this rank's part, then loads it whole."""
    del is_scale
    size = int(loaded_weight.shape[shard_dim])
    part = loaded_weight.narrow(
        shard_dim,
        _scaled(split.start, size, split.total),
        _scaled(split.columns, size, split.total),
    )
    if shard_id == "w2":
        routed._load_w2(
            shard_dim=shard_dim,
            loaded_weight=part,
            expert_data=expert_data,
            tp_rank=tp_rank,
            load_full=True,
        )
    elif shard_id in ("w1", "w3"):
        routed._load_w13(
            shard_id=shard_id,
            shard_dim=shard_dim,
            loaded_weight=part,
            expert_data=expert_data,
            tp_rank=tp_rank,
            load_full=True,
        )
    else:
        raise ValueError(f"unexpected expert shard {shard_id!r}")


def attach(routed: Any, split: ExpertSplit) -> None:
    """Make ``routed`` (vLLM's ``RoutedExperts``) load ``split``'s part."""
    object.__setattr__(routed, "_expert_split", split)
    object.__setattr__(
        routed,
        "_load_model_weight_or_group_weight_scale",
        functools.partial(_load_part, routed, split),
    )


def fill_tails(
    split: ExpertSplit, w13: Any, w13_scale: Any, w2: Any, w2_scale: Any
) -> None:
    """Zero the columns after the part, in place.

    ``w13`` is ``[E, 2 * stored, H / 2]`` packed bytes, gate rows first, with a scale a
    row and 32 columns; ``w2`` is ``[E, H, stored / 2]`` with a scale a row and 32
    columns. Any scale gives zero. A gate or up row of zeros takes one scale throughout
    and a down row its neighbour's, which the coded scales store without exceptions.
    """
    columns, stored = split.columns, split.stored
    for half in (0, stored):
        w13[:, half + columns : half + stored] = 0
        w13_scale[:, half + columns : half + stored] = w13_scale[
            :, half + columns - SCALE_COLUMNS : half + columns, :1
        ]
    w2[:, :, columns // WEIGHTS_PER_BYTE :] = 0
    last = columns // SCALE_COLUMNS
    w2_scale[:, :, last] = w2_scale[:, :, last - 1]


__all__ = ["ExpertSplit", "attach", "expert_split", "fill_tails", "layer_split"]
