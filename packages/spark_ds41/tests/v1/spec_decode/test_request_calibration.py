# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest

from spark_ds41.spec_decode.request_calibration import MAX_SHIFT, RequestCalibration

DRAFTS = 5
SCHEDULED = 1 + DRAFTS


def odds(p):
    return np.log(p / (1.0 - p))


def shifted(p, shift):
    return 1.0 / (1.0 + np.exp(-(odds(p) + shift)))


def serve(calibration, true_shift, *, steps, seed=0, start=1000, floor=0.0):
    """One request's steps, its outputs one step late as with asynchronous scheduling:
    drafts are accepted at the confidences' log-odds plus ``true_shift``."""
    rng = np.random.default_rng(seed)
    slots = np.array([0])
    computed = [start, start]
    verified = np.full((1, DRAFTS), 0.6)
    shifts = []
    for _ in range(steps):
        calibration.observe(
            slots,
            np.array([computed[-2] + SCHEDULED]),
            np.array([SCHEDULED]),
            np.array([True]),
            verified,
        )
        calibration.floor[slots] = floor
        shifts.append(float(calibration.shift[0]))
        raw = rng.uniform(0.35, 0.85, DRAFTS)
        # The drafts this step verifies were proposed under the shift before this one.
        used = shifts[-2] if len(shifts) > 1 else 0.0
        verified = shifted(raw, used)[None]
        live = np.cumprod(verified[0]) >= floor
        accepted = np.cumprod(rng.random(DRAFTS) < shifted(raw, true_shift)) * live
        computed.append(computed[-1] + 1 + int(accepted.sum()))
    return np.array(shifts)


@pytest.mark.parametrize("true_shift", [-1.0, 1.0])
def test_learns_how_far_a_requests_drafts_beat_their_confidences(true_shift):
    late = np.mean(
        [
            serve(RequestCalibration(2), true_shift, steps=300, seed=seed)[-100:].mean()
            for seed in range(8)
        ]
    )
    # The deadband keeps the shift a little short of the truth.
    assert 0.6 < late / true_shift < 1.05


def test_leaves_text_the_confidences_fit_almost_alone():
    shifts = [serve(RequestCalibration(2), 0.0, steps=300, seed=s) for s in range(8)]
    assert np.abs(shifts).mean() < 0.15


def test_grades_the_drafts_that_were_verified():
    """Drafts below the step's floor were never verified: their rejection says nothing."""
    shifts = [
        serve(RequestCalibration(2), 0.0, steps=300, seed=s, floor=0.3) for s in range(8)
    ]
    assert np.abs(shifts).mean() < 0.15


def test_a_joining_request_starts_over():
    calibration, fresh = RequestCalibration(2), RequestCalibration(2)
    serve(calibration, 1.0, steps=60)
    assert calibration.shift[0] > 0.0
    calibration.reset(0)
    assert calibration.shift[0] == 0.0
    np.testing.assert_array_equal(
        serve(calibration, -0.5, steps=40, seed=3), serve(fresh, -0.5, steps=40, seed=3)
    )


def test_only_steps_that_scheduled_alike_are_graded():
    """The growth in computed tokens is one step's only between equal schedules, and
    a prefill or a copied draft in between says nothing about the drafter."""
    calibration = RequestCalibration(1)
    slots, confident = np.array([0]), np.full((1, DRAFTS), 0.95)

    def step(computed, scheduled, drafting=True):
        calibration.observe(
            slots,
            np.array([computed]),
            np.array([scheduled]),
            np.array([drafting]),
            confident,
        )
        return float(calibration._state[1, 0])  # the weight of its evidence

    assert step(100, 6) == 0.0
    assert step(106, 6) == 0.0
    assert step(107, 6) > 0.0
    # Another width: the growth up to here was still between two equal steps.
    graded = step(112, 8)
    # From there on, through a copy and the first steps after it, the weight only fades.
    for computed, scheduled, drafting in (
        (120, 17, False),
        (137, 6, True),
        (143, 6, True),
    ):
        weight = step(computed, scheduled, drafting)
        assert weight < graded
        graded = weight
    assert step(144, 6) > graded


def test_the_shift_is_bounded():
    calibration = RequestCalibration(1)
    for step in range(400):
        # Every draft accepted, whatever little the confidences promise.
        calibration.observe(
            np.array([0]),
            np.array([1000 + 6 * step]),
            np.array([6]),
            np.array([True]),
            np.full((1, DRAFTS), 0.3),
        )
    assert calibration.shift[0] == MAX_SHIFT


def test_requests_do_not_affect_each_other():
    slots = np.array([2, 0])
    together, alone = RequestCalibration(3), RequestCalibration(3)
    for step in range(50):
        computed = np.array([1000 + 5 * step, 1000 + 2 * step])
        confidences = np.full((2, DRAFTS), 0.6)
        together.observe(
            slots, computed, np.array([6, 6]), np.array([True, True]), confidences
        )
        alone.observe(
            slots[:1], computed[:1], np.array([6]), np.array([True]), confidences[:1]
        )
    assert together.shift[2] == alone.shift[2] > 0.0
    assert together.shift[0] < 0.0
    assert together.shift[1] == 0.0


def test_unscheduled_tail_columns_do_not_inflate_expected_drafts():
    """With num_draft_steps=7 and 5-draft steps (scheduled=6), initial 1.0 or prior
    tail columns 5..6 must not be counted as promised drafts."""
    cal5, cal7 = RequestCalibration(1), RequestCalibration(1)
    slots = np.array([0])
    # Prefill step followed by 5-draft decode steps whose first stale ring slots still
    # hold 1.0 across all 7 columns from apply_staged_writes.
    cal5.observe(slots, np.array([0]), np.array([144]), np.array([False]), np.ones((1, 5)))
    cal7.observe(slots, np.array([0]), np.array([144]), np.array([False]), np.ones((1, 7)))
    for step_i, (comp, row5, row7) in enumerate(
        [
            (144, np.ones((1, 5)), np.ones((1, 7))),
            (150, np.ones((1, 5)), np.ones((1, 7))),
            (154, np.full((1, 5), 0.7), np.array([[0.7, 0.7, 0.7, 0.7, 0.7, 0.0, 0.0]])),
            (158, np.full((1, 5), 0.7), np.array([[0.7, 0.7, 0.7, 0.7, 0.7, 0.0, 0.0]])),
        ]
    ):
        cal5.observe(slots, np.array([comp]), np.array([6]), np.array([True]), row5)
        cal7.observe(slots, np.array([comp]), np.array([6]), np.array([True]), row7)
        assert cal5.shift[0] == cal7.shift[0], step_i
    np.testing.assert_allclose(cal5._state, cal7._state)
