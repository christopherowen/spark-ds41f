# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""How many tokens DSpark drafts in a step: its trained block, or a longer one for text
it keeps predicting in full.

The scheduler chooses. It has every request's accepted drafts already, and each rank reads
the choice from the step it is handed, so the ranks cannot differ and need not agree on
anything between themselves. A step at the trained block is laid out, verified and sampled
as if no longer block were configured.
"""

from __future__ import annotations

from collections.abc import Iterable

# The block the drafter was trained on. Longer ones are read off the same pass.
TRAINED_BLOCK = 5
# A longer block is two more queries per request in the draft pass and two more rows
# in the target's; up to two requests (<= 16 target rows) stay within the first decode
# tile, whereas four spill past 16/24-row tiers without returning more tokens per step.
MAX_LONG_REQUESTS = 2
# Steps in a row that must accept the whole trained block before the block gets longer.
FULL_STEPS = 2


def short_block(most: int) -> int:
    """The drafts a request gets unless its text earns more, of at most ``most``."""
    return min(most, TRAINED_BLOCK)


def decode_rows(requests: int, most: int) -> int:
    """The rows of the largest decode batch of ``requests`` requests: all of them at the
    trained block, or as many as may draft longer. ``scripts/recipe.py`` sizes the
    captured graphs and the step budget by the same rule."""
    return max(
        requests * (1 + short_block(most)),
        min(requests, MAX_LONG_REQUESTS) * (1 + most),
    )


class DraftDepth:
    """Each request's record of fully accepted steps, and the depth they earn."""

    def __init__(self, most: int) -> None:
        self.most = most
        self.short = short_block(most)
        # Steps in a row whose whole trained block was accepted.
        self._full: dict[str, int] = {}
        # The drafts each request's next step has to verify.
        self._offered: dict[str, int] = {}

    def observe(self, request_id: str, accepted: int) -> None:
        """Take in the drafts a step accepted, of at least one offered."""
        if accepted >= self.short:
            self._full[request_id] = self._full.get(request_id, 0) + 1
        else:
            self._full.pop(request_id, None)

    def choose(self, request_ids: Iterable[str]) -> int:
        """The depth the drafter runs at in a step of ``request_ids``.

        One block serves the batch, so one request that earns the longer block brings the
        others along; the verification budget then drops the drafts not worth a row.
        """
        ids = list(request_ids)
        full = self._full
        depth = (
            self.most
            if len(ids) <= MAX_LONG_REQUESTS
            and any(full.get(request_id, 0) >= FULL_STEPS for request_id in ids)
            else self.short
        )
        for request_id in ids:
            self._offered[request_id] = depth
        return depth

    def offered(self, request_id: str) -> int:
        """The drafts the drafter last proposed for the request."""
        return self._offered.get(request_id, self.short)

    def shorten(self, request_id: str) -> None:
        """The request's next step verifies only the trained part of its block."""
        self._offered[request_id] = self.short

    def forget(self, request_id: str) -> None:
        self._full.pop(request_id, None)
        self._offered.pop(request_id, None)
