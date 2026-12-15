# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Server-side runaway generation guard for the Spark scheduler.

Stops a single looping request with ``finish_reason="length"``
(``RequestStatus.FINISHED_LENGTH_CAPPED``) before it can pin a decode slot for
tens of minutes or wedge the API server.

Two independent detectors run per request with strictly bounded O(1) memory
and per-token work:

1. **Sustained full-length copy-draft lock-in:** when ``copy_drafts`` accepts
   100% of the full verification lookahead for
   ``RUNAWAY_COPY_DRAFT_MAX_CONSECUTIVE_STEPS`` consecutive verification steps
   without a single rejection.
2. **Repeated identical n-grams inside tool arguments:** once a request enters
   a DSML tool block (genuine ``｜DSML｜`` token) or structured-output tool
   generation, when any identical ``RUNAWAY_TOOL_NGRAM_SIZE``-token n-gram
   recurs ``RUNAWAY_TOOL_NGRAM_MAX_REPEATS`` non-overlapping times within the
   rolling ``RUNAWAY_TOOL_NGRAM_WINDOW_TOKENS`` window.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Collection, Sequence

# Maximum consecutive verification steps a single request may sustain 100%
# full-length copy-draft acceptance (every scheduled copy draft accepted at the
# full copy-draft lookahead width with zero rejections) before the scheduler
# terminates the request with finish_reason="length".
#
# At copy_drafts.max_drafts=30, 100 consecutive steps equals 3,100 identically
# copied tokens without a single token of divergence. During the 2026-12-14
# live incident, runaway loops remained pinned at 30/30 acceptance (Mean
# acceptance length 31.00) for 900s (~360k tokens) and 1,253s.
RUNAWAY_COPY_DRAFT_MAX_CONSECUTIVE_STEPS: int = 100

# Token n-gram length checked for repeated identical sequences inside tool
# arguments. Sixteen tokens (~50-70 characters) avoids colliding with ordinary
# JSON or code punctuation while catching repeating tool-argument loops even
# when the cycle period exceeds vLLM's contiguous repetition_detection window.
RUNAWAY_TOOL_NGRAM_SIZE: int = 16

# Maximum non-overlapping occurrences of any single identical N-gram allowed
# inside a request's tool arguments within the rolling window before the
# scheduler terminates the request with finish_reason="length". Requiring
# non-overlapping occurrences means at least 64 * 16 = 1,024 tokens of the
# identical repeated sequence are needed to trip, avoiding false positives on
# short divider lines or indentation while stopping runaway tool loops in
# seconds rather than minutes.
RUNAWAY_TOOL_NGRAM_MAX_REPEATS: int = 64

# Rolling window (in tool-argument tokens) retained per active tool-calling
# request for n-gram frequency tracking so memory stays strictly bounded.
RUNAWAY_TOOL_NGRAM_WINDOW_TOKENS: int = 8192

# DeepSeek V4.1 genuine DSML atom token ID ("｜DSML｜") marking entry into a
# DSML tool-call block when the scheduler operates on token IDs without a
# tokenizer.
DEEPSEEK_V41_DSML_ATOM_TOKEN_ID: int = 128825

DEFAULT_TOOL_MARKER_TOKEN_IDS: frozenset[int] = frozenset(
    {DEEPSEEK_V41_DSML_ATOM_TOKEN_ID}
)


class _RequestRunawayState:
    __slots__ = (
        "full_copy_streak",
        "in_tool_args",
        "tool_token_pos",
        "tail",
        "ring",
        "counts",
        "last_pos",
        "tripped_reason",
    )

    def __init__(self, ngram_size: int) -> None:
        self.full_copy_streak: int = 0
        self.in_tool_args: bool = False
        self.tool_token_pos: int = 0
        self.tail: deque[int] = deque(maxlen=ngram_size)
        self.ring: deque[tuple[int, tuple[int, ...]]] = deque()
        self.counts: dict[tuple[int, ...], int] = {}
        self.last_pos: dict[tuple[int, ...], int] = {}
        self.tripped_reason: str | None = None


class RunawayGuard:
    """Per-request runaway copy-draft and tool-argument repetition guard."""

    def __init__(
        self,
        *,
        max_consecutive_copy_steps: int = RUNAWAY_COPY_DRAFT_MAX_CONSECUTIVE_STEPS,
        tool_ngram_size: int = RUNAWAY_TOOL_NGRAM_SIZE,
        max_tool_ngram_repeats: int = RUNAWAY_TOOL_NGRAM_MAX_REPEATS,
        tool_ngram_window: int = RUNAWAY_TOOL_NGRAM_WINDOW_TOKENS,
        tool_marker_token_ids: Collection[int] = DEFAULT_TOOL_MARKER_TOKEN_IDS,
    ) -> None:
        if max_consecutive_copy_steps <= 0:
            raise ValueError("max_consecutive_copy_steps must be positive")
        if tool_ngram_size <= 0:
            raise ValueError("tool_ngram_size must be positive")
        if max_tool_ngram_repeats < 2:
            raise ValueError("max_tool_ngram_repeats must be at least 2")
        if tool_ngram_window < tool_ngram_size * max_tool_ngram_repeats:
            raise ValueError(
                "tool_ngram_window must cover at least "
                "tool_ngram_size * max_tool_ngram_repeats tokens"
            )
        self.max_consecutive_copy_steps = max_consecutive_copy_steps
        self.tool_ngram_size = tool_ngram_size
        self.max_tool_ngram_repeats = max_tool_ngram_repeats
        self.tool_ngram_window = tool_ngram_window
        self.tool_marker_token_ids: frozenset[int] = frozenset(tool_marker_token_ids)
        self._states: dict[str, _RequestRunawayState] = {}

    def _state_for(self, request_id: str) -> _RequestRunawayState:
        state = self._states.get(request_id)
        if state is None:
            state = _RequestRunawayState(self.tool_ngram_size)
            self._states[request_id] = state
        return state

    def observe_copy_draft_step(
        self,
        request_id: str,
        *,
        num_drafter_tokens: int,
        num_accepted_tokens: int,
        full_copy_width: int,
    ) -> str | None:
        """Record one decode verification step for copy-draft lock-in detection.

        Returns the trip reason string when the request exceeds
        ``max_consecutive_copy_steps`` consecutive steps of full-length
        copy-draft acceptance, or ``None`` otherwise.
        """
        state = self._states.get(request_id)
        if state is not None and state.tripped_reason is not None:
            return state.tripped_reason
        if full_copy_width <= 0:
            return None
        is_full_copy = (
            num_drafter_tokens >= full_copy_width
            and num_accepted_tokens == num_drafter_tokens
        )
        if not is_full_copy:
            if state is not None:
                state.full_copy_streak = 0
            return None
        if state is None:
            state = self._state_for(request_id)
        state.full_copy_streak += 1
        if state.full_copy_streak >= self.max_consecutive_copy_steps:
            state.tripped_reason = "copy_draft_lock_in"
        return state.tripped_reason

    def observe_output_tokens(
        self,
        request_id: str,
        new_token_ids: Sequence[int],
        *,
        in_structured_tool_output: bool = False,
    ) -> str | None:
        """Observe newly committed output tokens for tool-argument n-gram loops.

        Returns the trip reason string if either the copy-draft guard or the
        tool-argument n-gram guard has tripped for ``request_id``.
        """
        state = self._states.get(request_id)
        if state is not None and state.tripped_reason is not None:
            return state.tripped_reason
        if not new_token_ids:
            return None

        # Fast path: stay allocation-free until the request actually enters a
        # tool block (genuine DSML marker or structured output) or already has
        # state tracked.
        if state is None:
            if not in_structured_tool_output and not any(
                tok in self.tool_marker_token_ids for tok in new_token_ids
            ):
                return None
            state = self._state_for(request_id)

        if in_structured_tool_output:
            state.in_tool_args = True

        ngram_size = self.tool_ngram_size
        max_repeats = self.max_tool_ngram_repeats
        window = self.tool_ngram_window
        markers = self.tool_marker_token_ids
        tail = state.tail
        ring = state.ring
        counts = state.counts
        last_pos = state.last_pos

        for tok in new_token_ids:
            if not state.in_tool_args:
                if tok in markers:
                    state.in_tool_args = True
                continue

            state.tool_token_pos += 1
            pos = state.tool_token_pos

            while ring and pos - ring[0][0] >= window:
                _, old_gram = ring.popleft()
                remaining = counts[old_gram] - 1
                if remaining <= 0:
                    del counts[old_gram]
                    last_pos.pop(old_gram, None)
                else:
                    counts[old_gram] = remaining

            tail.append(tok)
            if len(tail) < ngram_size:
                continue

            gram = tuple(tail)
            prev = last_pos.get(gram)
            if prev is None or pos - prev >= ngram_size:
                last_pos[gram] = pos
                ring.append((pos, gram))
                new_count = counts.get(gram, 0) + 1
                counts[gram] = new_count
                if new_count >= max_repeats:
                    state.tripped_reason = "tool_arg_ngram_repetition"
                    return state.tripped_reason

        return state.tripped_reason

    def tripped_reason(self, request_id: str) -> str | None:
        state = self._states.get(request_id)
        return state.tripped_reason if state is not None else None

    def copy_streak(self, request_id: str) -> int:
        state = self._states.get(request_id)
        return state.full_copy_streak if state is not None else 0

    def forget(self, request_id: str) -> None:
        self._states.pop(request_id, None)
