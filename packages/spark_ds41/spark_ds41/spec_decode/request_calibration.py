# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""How far each request's drafts do better or worse than their confidences say.

The acceptance estimator is fitted over all traffic, so its confidences are right on
average and wrong text by text: on one code prompt, rows given under 27% were accepted
half the time. This keeps one log-odds shift a request, learned from how many drafts the
target accepted against how many the confidences promised.

Every input is the scheduler's or the TP-wide confidence snapshot, so every rank
computes the same shifts.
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
        # The log-odds shift of each slot's next proposal, and the survival below which
        # its last step verified no draft.
        self.shift = np.zeros(max_num_reqs)
        self.floor = np.zeros(max_num_reqs)
        # A column a slot, in the order ``observe`` unpacks.
        self._state = np.zeros((9, max_num_reqs))
        self._state[8] = -1.0

    def reset(self, slot: int) -> None:
        self.shift[slot] = self.floor[slot] = 0.0
        self._state[:8, slot] = 0.0
        self._state[8, slot] = -1.0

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
        (
            evidence,
            weight,
            # Of the step before the last: the accepted drafts its confidences promised,
            # how fast that number grows with the shift, and the shift they already had.
            expected,
            slope,
            used,
            # The shift of the last step's drafts.
            previous_shift,
            # The last step's token counts, and for how many steps before it the
            # drafter's drafts were scheduled in the same number (-1: not then).
            last_computed,
            last_scheduled,
            steady,
        ) = self._state[:, slots]
        # The scheduler counts a step's drafts as accepted until its output is back. When
        # two steps scheduled the same number, the growth between them is one step's
        # tokens, however late the outputs are.
        accepted = computed - last_computed - 1.0
        graded = (steady >= 1.0) & (accepted >= 0.0) & (accepted < last_scheduled)
        told = graded * slope
        weight = RETENTION * weight + told
        evidence = RETENTION * evidence + graded * (accepted - expected) + told * used
        precision = PRIOR_WEIGHT + weight
        estimate = evidence / precision
        size = np.abs(estimate) - DEADBAND / np.sqrt(precision)

        live = confidences.cumprod(axis=1, dtype=np.float64)
        last_drafts = np.where(
            steady >= 0.0, np.maximum(last_scheduled - 1.0, 0.0), confidences.shape[1]
        )
        live *= (live >= self.floor[slots, None]) & (
            np.arange(confidences.shape[1])[None, :] < last_drafts[:, None]
        )
        shift = self.shift[slots]
        self._state[:, slots] = (
            evidence,
            weight,
            live.sum(axis=1),
            (live * (1.0 - confidences).cumsum(axis=1)).sum(axis=1),
            previous_shift,
            shift,
            computed,
            scheduled,
            np.where(drafting, (scheduled == last_scheduled) * (steady + 1.0), -1.0),
        )
        self.shift[slots] = np.copysign(size.clip(0.0, MAX_SHIFT), estimate)
