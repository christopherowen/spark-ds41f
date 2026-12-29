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
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import torch

TEXT_ROWS = 32768  # the latest rows of a request that are kept: 0.4 MB a layer
TEXTS = 8  # requests, the latest used
# How often an expert is used again that 1, 2, ... rows of a step name: a first guess,
# worth so many names, then learned layer by layer. Fewer than half are not worth a read.
RIGHT = np.array([0.6, 0.75, 0.85, 0.9, 0.95, 0.97])
RIGHT_WORTH = 4.0
RIGHT_DECAY = 0.98  # a step
RIGHT_LEAST = 0.5
# Experts without a slot are named wrongly far more often than those in one: what they had
# been needed for lately would have kept them. So their chance is learned from them alone,
# beginning at half of the above.
RIGHT_AWAY = RIGHT / 2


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
        while len(ids):  # twice where the rows go round the end
            row = first % TEXT_ROWS
            n = min(len(ids), TEXT_ROWS - row)
            self.routes[layer][row : row + n] = ids[:n]
            self.at[layer][row : row + n] = np.arange(first, first + n)
            first, ids = first + n, ids[n:]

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
        self._named: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        # Of all names, and of those that had no slot: [layer, rows that name it].
        self._asked, self._away_asked = np.full((2, layers, len(RIGHT)), RIGHT_WORTH)
        self._right, self._away_right = RIGHT * self._asked, RIGHT_AWAY * self._asked
        # This step's names, by layer: which had no slot when it began or got one ahead of it.
        self._away: dict[int, np.ndarray] = {}
        self._ahead: set[tuple[int, int]] = set()  # layer, expert: read for this step in the last
        self._next_ahead: set[tuple[int, int]] = set()  # and in this one for the next
        # What is worth a read, nearest first: layers from this step's first on, and of each the
        # experts with their chances, likeliest first.
        self.wanted: list[tuple[int, list[tuple[int, float]]]] = []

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
        self._away = {}
        self._ahead, self._next_ahead = self._next_ahead, set()
        self.wanted = []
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
            text = self._texts.get(req_id)
            if text is None:
                text = self._texts[req_id] = _Text(self.layers)
                if len(self._texts) > TEXTS:
                    self._texts.popitem(last=False)
            elif layer == 0:
                self._texts.move_to_end(req_id)  # the latest used last
            # A layer that runs fewer of a prompt's rows runs the last ones.
            text.put(layer, start + rows - len(mine) if prompt else start, mine)

    def _names(self, layer: int, steps_ahead: int) -> tuple[np.ndarray, np.ndarray]:
        """The experts that the source's rows used, and by how many rows (less one)."""
        key = (layer, steps_ahead)
        if key not in self._named:
            ids = [t.get(layer, at + steps_ahead * n, n) for t, at, n in self._copies]
            names, rows = np.unique(
                np.concatenate(ids) if ids else np.empty(0, dtype=np.int16), return_counts=True
            )
            self._named[key] = names, np.minimum(rows, len(RIGHT)) - 1
        return self._named[key]

    def named(self, layer: int, steps_ahead: int) -> tuple[np.ndarray, np.ndarray]:
        """The experts of the rows that this step copies (0), or that the step after it
        copies if all of this one's are accepted (1): those that are right often enough,
        the surest first, and how often each is right."""
        names, rows = self._names(layer, steps_ahead)
        right = (self._right[layer] / self._asked[layer])[rows]
        order = np.argsort(-right, kind="stable")
        order = order[right[order] >= RIGHT_LEAST]
        return names[order], right[order]

    def want(self, layer: int, steps_ahead: int, slots: np.ndarray, least: float) -> None:
        """Note the layer's names that have no slot and are right with a chance of ``least``."""
        names, rows = self._names(layer, steps_ahead)
        away = slots[names] < 0
        if away.any():
            chance = (self._away_right[layer] / self._away_asked[layer])[rows[away]]
            order = np.argsort(-chance, kind="stable")
            order = order[chance[order] >= least]
            if order.size:
                found = zip(names[away][order].tolist(), chance[order].tolist())
                self.wanted.append((steps_ahead * self.layers + layer, list(found)))
        if steps_ahead == 0:
            if self._ahead:
                away |= np.array([(layer, e) in self._ahead for e in names.tolist()], dtype=bool)
            self._away[layer] = away

    def read_for_next_step(self, layer: int, experts: Iterable[int]) -> None:
        """These get a slot now. In the next step they count as names that had none."""
        self._next_ahead.update((layer, e) for e in experts)

    def learn(self, layer: int, ids: np.ndarray) -> None:
        """Count how many of the layer's names the step's routes ``ids`` used."""
        names, rows = self._names(layer, 0)
        if names.size:
            at = np.zeros(int(names[-1]) + 1, dtype=bool)  # names are in order
            ids = np.asarray(ids).ravel()
            at[ids[ids < len(at)]] = True
            used = at[names]
            self._count(self._asked, self._right, layer, rows, used)
            away = self._away.get(layer)
            if away is not None and away.any():
                self._count(self._away_asked, self._away_right, layer, rows[away], used[away])

    @staticmethod
    def _count(asked, right, layer: int, rows: np.ndarray, used: np.ndarray) -> None:
        for counts, of in ((asked, rows), (right, rows[used])):
            counts[layer] = counts[layer] * RIGHT_DECAY + np.bincount(of, minlength=len(RIGHT))
