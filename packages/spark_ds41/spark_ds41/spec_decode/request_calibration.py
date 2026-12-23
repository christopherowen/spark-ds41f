# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""How far each request's drafts do better or worse than their confidences say.

The acceptance estimator is fitted over all traffic, so its confidences are right on
average and wrong text by text: on one code prompt, rows given under 27% were accepted
half the time. This keeps one log-odds shift a request, learned from how many drafts the
target accepted against how many the confidences promised.

Every input is the scheduler's or the TP-wide confidence snapshot, so every rank and
pipeline stage computes the same shifts.
"""

import numpy as np

# The shift starts at 0 with this much weight, in units of what a step's drafts tell.
PRIOR_WEIGHT = 6.0
# Weight a step's evidence keeps from one step to the next: about the last 50 steps.
RETENTION = 0.98
# The shift applied is the estimate less this many of its standard errors, so that text the
# confidences already fit is left alone.
DEADBAND = 1.0
MAX_SHIFT = 2.5


class RequestCalibration:
    def __init__(self, max_num_reqs: int) -> None:
        # The log-odds shift of each slot's next proposal, and of the one before it.
        self.shift = np.zeros(max_num_reqs)
        self._previous_shift = np.zeros(max_num_reqs)
        self._evidence = np.zeros(max_num_reqs)
        self._weight = np.zeros(max_num_reqs)
        # The survival below which the slot's last step verified no draft.
        self.floor = np.zeros(max_num_reqs)
        # The slot's last step: its computed and scheduled tokens, and for how many steps
        # before it the drafter's drafts were scheduled in the same number (-1: not then).
        self._computed = np.zeros(max_num_reqs, dtype=np.int64)
        self._scheduled = np.zeros(max_num_reqs, dtype=np.int64)
        self._steady = np.full(max_num_reqs, -1, dtype=np.int64)
        # Of the step before that: the accepted drafts its confidences promised, how fast
        # that number grows with the shift, and the shift they already had.
        self._promised = np.zeros((3, max_num_reqs))

    def reset(self, slot: int) -> None:
        for state in (
            self.shift,
            self._previous_shift,
            self._evidence,
            self._weight,
            self.floor,
        ):
            state[slot] = 0.0
        self._steady[slot] = -1
        self._promised[:, slot] = 0.0

    def observe(
        self,
        slots: np.ndarray,
        computed: np.ndarray,
        scheduled: np.ndarray,
        drafting: np.ndarray,
        confidences: np.ndarray,
    ) -> None:
        """Take in a step's view of its requests, before the step is budgeted.

        ``computed`` and ``scheduled`` are the scheduler's token counts; ``drafting``
        marks the requests that decode one token and the drafter's own drafts;
        ``confidences`` are those of the last step's drafts, which were verified while
        their survival was at least ``floor``.
        """
        # The scheduler counts a step's drafts as accepted until its output is back. When
        # two steps scheduled the same number, the growth between them is one step's
        # tokens, however late the outputs are.
        accepted = computed - self._computed[slots] - 1
        graded = (
            (self._steady[slots] >= 1)
            & (accepted >= 0)
            & (accepted < self._scheduled[slots])
        )
        expected, slope, used = self._promised[:, slots]
        weight = RETENTION * self._weight[slots] + graded * slope
        evidence = RETENTION * self._evidence[slots] + graded * (
            accepted - expected + used * slope
        )
        self._weight[slots], self._evidence[slots] = weight, evidence
        precision = PRIOR_WEIGHT + weight
        estimate = evidence / precision
        size = np.maximum(np.abs(estimate) - DEADBAND / np.sqrt(precision), 0.0)

        survival = np.cumprod(confidences, axis=1, dtype=np.float64)
        live = survival * (survival >= self.floor[slots, None])
        self._promised[0, slots] = live.sum(axis=1)
        self._promised[1, slots] = (live * np.cumsum(1.0 - confidences, axis=1)).sum(axis=1)
        self._promised[2, slots] = self._previous_shift[slots]
        self._previous_shift[slots] = self.shift[slots]
        self.shift[slots] = np.copysign(np.minimum(size, MAX_SHIFT), estimate)
        same = scheduled == self._scheduled[slots]
        self._steady[slots] = np.where(
            drafting, np.where(same, self._steady[slots] + 1, 0), -1
        )
        self._computed[slots] = computed
        self._scheduled[slots] = scheduled
