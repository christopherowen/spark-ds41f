# SPDX-License-Identifier: Apache-2.0
"""The last row of each remembered prompt, for a repeat that runs no model pass.

A prompt that is cached to its very last token needs the model for nothing but that
token's row. The sampler reads two things of it, the hidden state the LM head takes and
the attention-sink detector's residual column, and the next step reads a third: the
compressor pairs rows, so an odd prompt's first new token pairs with the prompt's last
row, which the request's state ring holds.

Each worker keeps the three for the prompts the scheduler names, in the slot it names
(``model/saved_ends.py``). Slots are written and read by launches on the step's own
stream, so a slot handed to another prompt is only overwritten after every earlier
step has read it. A slot takes tens of KB.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from spark_ds41.expert_slots.cache import alloc_device_aligned

if TYPE_CHECKING:
    from spark_ds41.model.compressor import CompressorStateCache

# A request can leave two ends, one for its prompt and one for its answer.
MAX_ENDS = 2048


@dataclass(slots=True)
class PromptRow:
    """Which slot keeps the last row of a request's prompt. ``ring_blocks`` are the
    request's state ring blocks, one a ring KV group, for an odd prompt only."""

    request_id: str
    slot: int
    position: int
    ring_blocks: tuple[int, ...]


class PromptRows:
    def __init__(
        self,
        hidden: torch.Tensor,
        columns: torch.Tensor | None,
        rings: Sequence[Sequence[CompressorStateCache]],
    ):
        """``hidden`` and ``columns``: a step's rows, for their shape. ``rings``: the
        state rings of each ring KV group, in group order."""
        self.rings = rings

        def lasting(rows: torch.Tensor, width: int) -> torch.Tensor:
            # In memory of its own. In a block of PyTorch's it would hold all of that.
            return alloc_device_aligned((MAX_ENDS, width), rows.dtype, device=rows.device)

        self.hidden = lasting(hidden, hidden.shape[1])
        self.columns = None if columns is None else lasting(columns, columns.shape[1])
        self.pairs = [
            [lasting(cache.kv_cache, _state_width(cache)) for cache in group] for group in rings
        ]

    def _ring_rows(self, row: PromptRow):
        """The ring's own state of ``row`` and the kept one, for every ring layer."""
        for block, group, kept in zip(row.ring_blocks, self.rings, self.pairs):
            for cache, pairs in zip(group, kept):
                width = pairs.shape[1]
                first = row.position % cache.block_size * width
                yield cache.kv_cache[block, first : first + width], pairs[row.slot]

    def keep(
        self,
        row: PromptRow,
        hidden: torch.Tensor,
        columns: torch.Tensor | None,
        index: int,
    ) -> None:
        """Keep row ``index`` of a step that ran the model."""
        self.hidden[row.slot].copy_(hidden[index])
        if self.columns is not None:
            assert columns is not None
            self.columns[row.slot].copy_(columns[index])
        for state, pair in self._ring_rows(row):
            pair.copy_(state)

    def restore(self, row: PromptRow) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Give the request the pair row its next step reads, and return the hidden
        state and the sink columns of the prompt's last row."""
        for state, pair in self._ring_rows(row):
            state.copy_(pair)
        return (
            self.hidden[row.slot],
            None if self.columns is None else self.columns[row.slot],
        )


def _state_width(cache: CompressorStateCache) -> int:
    """Values a ring keeps of one position: the compressor's value, then its gate."""
    from spark_ds41.tilelang.compress import STATE

    assert cache.kv_cache.shape[1] >= cache.block_size * STATE
    return STATE
