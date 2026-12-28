# SPDX-License-Identifier: Apache-2.0
"""Names the experts of copied text before the step that copies it.

A copy draft continues at a known place of the request's own text (``CopyDrafter``). The
rows there have run before, so their routes tell, for every layer, which experts the
copied rows will most likely use. ``GlobalExpertSlotPool.read_copied_ahead`` reads those
that are missing while the GPU works on the layers before, and keeps those that are there.

Routes are kept by position in the request: a prompt's rows for the layers that run them
(the decoder's layers run the last rows of a prompt only), and the rows of answers while
one request runs alone, the only time their positions are certain. A name decides what is
read early, never a result.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence

import numpy as np
import torch

TEXT_ROWS = 32768  # the latest rows of a request that are kept: 0.4 MB a layer
TEXTS = 8  # requests, the latest used


class _Text:
    """One request's routes: ``routes[layer][position % TEXT_ROWS]``."""

    def __init__(self, layers: int):
        self.routes: list[np.ndarray | None] = [None] * layers
        self.at: list[np.ndarray | None] = [None] * layers  # the position each row is of

    def put(self, layer: int, first: int, ids: np.ndarray) -> None:
        if len(ids) > TEXT_ROWS:
            first, ids = first + len(ids) - TEXT_ROWS, ids[-TEXT_ROWS:]
        if self.routes[layer] is None:
            self.routes[layer] = np.empty((TEXT_ROWS, ids.shape[1]), dtype=np.int16)
            self.at[layer] = np.full(TEXT_ROWS, -1, dtype=np.int32)
        where = np.arange(first, first + len(ids))
        self.routes[layer][where % TEXT_ROWS] = ids
        self.at[layer][where % TEXT_ROWS] = where

    def get(self, layer: int, first: int, count: int) -> np.ndarray:
        """The experts of ``count`` rows from ``first``, as far as they are known."""
        if self.routes[layer] is None:
            return np.empty(0, dtype=np.int16)
        where = np.arange(max(first, 0), first + count)
        ids = self.routes[layer][where % TEXT_ROWS][self.at[layer][where % TEXT_ROWS] == where]
        return ids[ids >= 0]


class CopiedText:
    def __init__(self, layers: int):
        self.layers = layers
        self._texts: OrderedDict[str, _Text] = OrderedDict()
        # The step's requests: id, rows, the first row's position (None: not known), prompt.
        self._requests: list[tuple[str, int, int | None, bool]] = []
        # After a step, in pinned memory: the batch's slots, every slot's length, and the
        # batch's copies (source, drafts, drafts after that).
        self._notes: tuple[torch.Tensor, ...] = ()
        self._noted = 0
        self._slot_of: Mapping[str, int] = {}
        self._copies: list[tuple[_Text, int, int]] = []  # text, first row's source, rows
        self._named: dict[tuple[int, int], np.ndarray] = {}

    def note_sources(
        self,
        slots: torch.Tensor,
        lengths: torch.Tensor,
        chosen: torch.Tensor,
        slot_of: Mapping[str, int],
    ) -> None:
        """After a step's proposals: where the next step's copies come from. Queued on the
        model's stream, so it is there once the next step's first routes are."""
        if not self._notes:
            most = len(lengths)
            self._notes = tuple(
                torch.zeros((most, *t.shape[1:]), dtype=t.dtype, pin_memory=t.is_cuda)
                for t in (slots, lengths, chosen)
            )
        for note, tensor in zip(self._notes, (slots, lengths, chosen)):
            note[: len(tensor)].copy_(tensor, non_blocking=True)
        self._noted, self._slot_of = len(slots), slot_of

    def begin_step(
        self, req_ids: Sequence[str], rows: np.ndarray, starts: np.ndarray, prompt: np.ndarray
    ) -> None:
        """``starts``: the first position of each request that is still in its prompt."""
        self._requests = [
            (r, int(n), int(s) if p else None, bool(p))
            for r, n, s, p in zip(req_ids, rows, starts, prompt)
        ]
        self._copies = []

    def find_copies(self, longer_than: int) -> bool:
        """Once the step's first routes are here: whether a request copies in more than
        ``longer_than`` rows from text whose routes are known."""
        n, self._noted = self._noted, 0
        self._copies = []
        self._named = {}
        if n == 0:
            return False
        slots, lengths, chosen = (t.numpy() for t in self._notes)
        copies = {int(slot): chosen[i] for i, slot in enumerate(slots[:n])}
        for i, (req_id, rows, _, prompt) in enumerate(self._requests):
            slot = self._slot_of.get(req_id, -1)
            if prompt or slot not in copies:
                continue
            # The first row is the last token of the answer so far.
            self._requests[i] = (req_id, rows, int(lengths[slot]) - 1, False)
            source, drafts = int(copies[slot][0]), int(copies[slot][1])
            text = self._texts.get(req_id)
            if text is not None and drafts > 0 and source > 0 and rows > longer_than:
                self._copies.append((text, source - 1, rows))
        return bool(self._copies)

    def keep(self, layer: int, ids: np.ndarray) -> None:
        """Keep the routes ``ids`` ([rows, top-k]) of the step's rows whose positions are
        certain. The CPU knows how the rows of several answers are divided only roughly."""
        alone = len(self._requests) == 1
        if not alone and (
            not all(prompt for *_, prompt in self._requests)
            or len(ids) != sum(rows for _, rows, _, _ in self._requests)
        ):
            return
        first = 0
        for req_id, rows, start, prompt in self._requests:
            mine = ids[first : first + rows]
            first += rows
            if start is None:
                continue
            text = self._texts.pop(req_id, None) or _Text(self.layers)
            self._texts[req_id] = text  # the latest used last
            if len(self._texts) > TEXTS:
                self._texts.popitem(last=False)
            # A layer that runs fewer of a prompt's rows runs the last ones.
            text.put(layer, start + rows - len(mine) if prompt else start, mine)

    def named(self, layer: int, steps_ahead: int) -> np.ndarray:
        """The experts of the rows that this step copies (0), or that the step after it
        copies if all of this one's are accepted (1)."""
        key = (layer, steps_ahead)
        if key not in self._named:
            ids = [t.get(layer, at + steps_ahead * n, n) for t, at, n in self._copies]
            self._named[key] = (
                np.unique(np.concatenate(ids)) if ids else np.empty(0, dtype=np.int16)
            )
        return self._named[key]
