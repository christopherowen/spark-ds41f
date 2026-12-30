# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``predict`` writes one probability into two index spaces at once.

Adaptive verification reads the estimate in this step's batch order, while the
next step's refit reads it in persistent request-state slots. A mix-up between
the two is silent -- every value stays a plausible probability, it just belongs
to another request -- so it is asserted here rather than left to acceptance
metrics to hint at.
"""

import pytest
import torch

from spark_ds41.sampling.sink import SinkOutcome
from spark_ds41.spec_decode.acceptance_estimator import (
    OnlineAcceptanceEstimator,
)

if not torch.cuda.is_available():
    pytest.skip("CUDA required for acceptance estimator tests", allow_module_level=True)

MAX_NUM_REQS = 16
NUM_STEPS = 4
VOCAB_SIZE = 2048


def _make_estimator(device: torch.device) -> OnlineAcceptanceEstimator:
    estimator = OnlineAcceptanceEstimator(MAX_NUM_REQS, NUM_STEPS, device)
    # Distinct per-position intercepts, so reading the wrong one shows up.
    estimator.slope.fill_(0.7)
    estimator.intercepts[:] = torch.tensor([1.5, 1.0, 0.5, 0.0], device=device)
    return estimator


def _expected_probs(
    estimator: OnlineAcceptanceEstimator,
    logits: torch.Tensor,
    steps: torch.Tensor,
    temperature: torch.Tensor,
) -> torch.Tensor:
    """logit(q_max) by a different route than the kernel takes.

    The kernel shifts by the max and drops the unit term; here the argmax is
    masked out and the complement is reduced with logsumexp, so agreement is
    evidence about the value rather than about a shared formula.
    """
    temp = torch.where(temperature > 0, temperature, torch.ones_like(temperature))
    scaled = logits.double() / temp[:, None].double()
    top = scaled.max(dim=-1)
    rest = scaled.scatter(1, top.indices[:, None], float("-inf"))
    feature = (top.values - torch.logsumexp(rest, dim=-1)).clamp(-40.0, 40.0)
    weight, bias = estimator.slope, estimator.intercepts
    return torch.sigmoid(weight.double() * feature + bias[steps].double()).float()


@pytest.mark.parametrize("tokens_per_req", [1, NUM_STEPS])
def test_predict_agrees_across_slot_and_batch_order(tokens_per_req: int):
    """One row per request (per-step drafting) and a whole block at once.

    Which one it is is inferred from whether the draft step is per-row, so the
    two cases differ only in how ``draft_step`` is shaped.
    """
    device = torch.device("cuda")
    torch.manual_seed(0)
    estimator = _make_estimator(device)
    num_reqs = 5

    # Batch position i holds a shuffled persistent slot, as a served batch would.
    slots = torch.randperm(MAX_NUM_REQS, device=device)[:num_reqs].to(torch.int32)
    if tokens_per_req == 1:
        idx_mapping = slots
        draft_step = torch.tensor(2, device=device, dtype=torch.int32)
        steps = draft_step.expand(num_reqs)
    else:
        idx_mapping = slots.repeat_interleave(NUM_STEPS)
        draft_step = torch.arange(NUM_STEPS, device=device, dtype=torch.int32).repeat(
            num_reqs
        )
        steps = draft_step
    batch_rows = torch.arange(num_reqs, device=device).repeat_interleave(tokens_per_req)
    logits = torch.randn(idx_mapping.shape[0], VOCAB_SIZE, device=device) * 4.0

    confidence_probs = torch.zeros(MAX_NUM_REQS, NUM_STEPS, device=device)
    temperature = torch.rand(MAX_NUM_REQS, device=device) + 0.5
    estimator.predict(logits, idx_mapping, draft_step, confidence_probs, temperature)

    expected = _expected_probs(
        estimator, logits, steps.long(), temperature[idx_mapping.long()]
    )
    torch.testing.assert_close(
        estimator.predictions[idx_mapping.long(), steps.long()],
        expected,
        atol=2e-3,
        rtol=2e-3,
    )
    torch.testing.assert_close(
        confidence_probs[batch_rows, steps.long()], expected, atol=2e-3, rtol=2e-3
    )


def test_predict_skips_cudagraph_padded_rows():
    """Padded rows carry slot -1 and must not land on a live request."""
    device = torch.device("cuda")
    torch.manual_seed(0)
    estimator = _make_estimator(device)
    num_reqs, num_padded = 3, 6

    slots = torch.tensor([7, 2, 11], device=device, dtype=torch.int32)
    idx_mapping = torch.cat(
        [slots, torch.full((num_padded,), -1, device=device, dtype=torch.int32)]
    )
    draft_step = torch.tensor(1, device=device, dtype=torch.int32)
    logits = torch.randn(num_reqs + num_padded, VOCAB_SIZE, device=device) * 4.0

    confidence_probs = torch.zeros(MAX_NUM_REQS, NUM_STEPS, device=device)
    temperature = torch.rand(MAX_NUM_REQS, device=device) + 0.5
    estimator.predict(logits, idx_mapping, draft_step, confidence_probs, temperature)

    live = (slots.long(), torch.full((num_reqs,), 1, device=device))
    expected = _expected_probs(
        estimator, logits[:num_reqs], live[1], temperature[slots.long()]
    )
    torch.testing.assert_close(
        estimator.predictions[live], expected, atol=2e-3, rtol=2e-3
    )
    # Nothing outside the live (request, position) cells was touched.
    untouched = torch.ones(MAX_NUM_REQS, NUM_STEPS, dtype=torch.bool, device=device)
    untouched[live] = False
    assert not estimator.predictions[untouched].any()
    assert not confidence_probs[num_reqs:].any()


# A refit takes one undamped Newton step, so it needs a realistic number of
# observations per round to be well conditioned -- a handful of requests can
# send the step far past the optimum. This is the batch a served step sees.
REFIT_NUM_REQS = 512


def _drive_round(estimator, features, num_accepted, slots):
    """Feed one step's graded drafts through predict's buffers into `step`."""
    estimator.features[slots.long()] = features
    estimator.predictions[slots.long()] = torch.sigmoid(
        estimator.slope * features + estimator.intercepts
    )
    estimator.step(
        slots,
        (num_accepted + 1).to(torch.int32),
        (features.shape[1] - num_accepted).to(torch.int32),
    )


def test_refit_recovers_a_shared_slope_and_per_position_intercepts():
    """The fit must find the logistic that generated the observations.

    One slope is shared across draft positions and each keeps its own intercept,
    so the arrowhead solve is only correct if it recovers both from data whose
    positions differ in level but not in slope.
    """
    device = torch.device("cuda")
    torch.manual_seed(0)
    true_slope = 0.6
    true_bias = torch.tensor([1.4, 0.9, 0.4, -0.1], device=device)

    estimator = OnlineAcceptanceEstimator(REFIT_NUM_REQS, NUM_STEPS, device)
    estimator.REFIT_INTERVAL = 5
    slots = torch.arange(REFIT_NUM_REQS, device=device, dtype=torch.int32)
    for _ in range(60):
        features = torch.rand(REFIT_NUM_REQS, NUM_STEPS, device=device) * 8.0
        accepted = torch.rand_like(features) < torch.sigmoid(
            true_slope * features + true_bias
        )
        # Verification stops at the first rejection, so a position's label is
        # conditional on every shallower one having been accepted.
        num_accepted = (~accepted).float().argmax(dim=1)
        num_accepted[accepted.all(dim=1)] = NUM_STEPS
        _drive_round(estimator, features, num_accepted, slots)

    slope, bias = estimator.slope, estimator.intercepts
    torch.testing.assert_close(
        slope[0], torch.tensor(true_slope, device=device), atol=0.1, rtol=0
    )
    torch.testing.assert_close(bias, true_bias, atol=0.3, rtol=0)


def test_refit_survives_a_position_with_no_observations():
    """A draft position nobody reached must not stall the shared slope.

    Its statistics stay zero while the others accumulate, which is the degenerate
    case the arrowhead denominator has to tolerate.
    """
    device = torch.device("cuda")
    torch.manual_seed(0)
    estimator = OnlineAcceptanceEstimator(REFIT_NUM_REQS, NUM_STEPS, device)
    estimator.REFIT_INTERVAL = 5
    slots = torch.arange(REFIT_NUM_REQS, device=device, dtype=torch.int32)
    before_slope = estimator.slope.clone()
    before_intercepts = estimator.intercepts.clone()

    # Every request is rejected at position 1, so positions 2+ are never graded.
    num_accepted = torch.ones(REFIT_NUM_REQS, device=device)
    for _ in range(20):
        features = torch.rand(REFIT_NUM_REQS, NUM_STEPS, device=device) * 8.0
        _drive_round(estimator, features, num_accepted, slots)

    assert estimator.slope.isfinite().all()
    assert estimator.intercepts.isfinite().all()
    assert not torch.equal(estimator.slope, before_slope), "slope never moved"
    # Positions 2 and 3 were never observed, so their intercepts must be untouched.
    torch.testing.assert_close(
        estimator.intercepts[2:], before_intercepts[2:], rtol=0, atol=0
    )


def test_step_damping_scales_with_the_evidence():
    """A round moves a coefficient in proportion to the samples behind it.

    The Newton step itself barely changes with how much data a round carries --
    curvature and score both scale with it -- so scaling a round's statistics
    isolates the damping factor n / (n + DAMPING_OBSERVATIONS). The slope/
    intercept coupling is zeroed so the two parameters can be checked apart.
    """
    device = torch.device("cuda")
    damping = OnlineAcceptanceEstimator.DAMPING_OBSERVATIONS
    per_position_n = 20.0

    def refit_with(scale):
        estimator = OnlineAcceptanceEstimator(MAX_NUM_REQS, NUM_STEPS, device)
        estimator.info[:, 1] = 0.0  # sum(w*margin): no slope/intercept coupling
        estimator.info[:, 2] = 1.0 * scale  # sum(w)
        estimator.grad[:, 1] = 0.5 * scale  # sum(y - p)
        # The slope's information and score are accumulated as per-position
        # partials that the refit sums, so spread each total over the positions.
        estimator.info[:, 0] = 30.0 * scale / NUM_STEPS  # sum(w*margin^2)
        estimator.grad[:, 0] = 2.0 * scale / NUM_STEPS  # sum((y - p)*margin)
        estimator.counts[:] = per_position_n * scale
        estimator._steps_since_refit = estimator.REFIT_INTERVAL - 1
        before_slope = estimator.slope.clone()
        before_intercepts = estimator.intercepts.clone()
        empty = torch.zeros(0, dtype=torch.int32, device=device)
        estimator.step(empty, empty, empty)
        return (
            (estimator.slope - before_slope)[0].item(),
            (estimator.intercepts - before_intercepts)[0].item(),
        )

    for scale in (1.0, 10.0, 100.0):
        total_n = per_position_n * scale * NUM_STEPS
        slope_delta, bias_delta = refit_with(scale)
        assert slope_delta == pytest.approx(
            (2.0 / 30.0) * total_n / (total_n + damping), rel=1e-3
        )
        assert bias_delta == pytest.approx(
            0.5 * (per_position_n * scale) / (per_position_n * scale + damping),
            rel=1e-3,
        )

    # A round with no observations at all must leave the coefficients alone.
    assert refit_with(0.0) == (0.0, 0.0)


def test_feature_ignores_which_token_was_drawn():
    """The score must depend on the draft distribution, not on the draw.

    This is what keeps rejection sampling lossless: if the score read the drawn
    token, trimming a draft would condition on the token being trimmed and tilt
    the emitted distribution toward the drafter's confident modes. ``predict``
    takes no token argument, and this pins that -- two rows with identical
    logits must score identically no matter what was sampled from them.
    """
    device = torch.device("cuda")
    torch.manual_seed(0)
    estimator = _make_estimator(device)

    row = torch.randn(VOCAB_SIZE, device=device) * 4.0
    logits = row.expand(2, VOCAB_SIZE).contiguous()
    idx_mapping = torch.tensor([0, 1], device=device, dtype=torch.int32)
    draft_step = torch.tensor(0, device=device, dtype=torch.int32)
    temperature = torch.ones(MAX_NUM_REQS, device=device)
    confidence_probs = torch.zeros(MAX_NUM_REQS, NUM_STEPS, device=device)

    estimator.predict(logits, idx_mapping, draft_step, confidence_probs, temperature)
    assert estimator.features[0, 0] == estimator.features[1, 0]

    # And the value is the top token's log-odds, not the top-2 margin.
    scaled = row.double()
    top = scaled.max(dim=-1)
    rest = scaled.scatter(0, top.indices[None], float("-inf"))
    torch.testing.assert_close(
        estimator.features[0, 0].double(),
        (top.values - torch.logsumexp(rest, dim=-1)).clamp(-40.0, 40.0),
        atol=2e-3,
        rtol=2e-3,
    )


def test_refit_stays_bounded_after_a_confidently_wrong_draft():
    """One confidently wrong draft must not end drafting.

    A draft predicted near certain carries almost no IRLS weight, so dividing
    its residual by that weight plus the small ridge moved the position-0
    intercept by about -20 in one refit. Every later prediction then rounded
    to ~1e-8, adaptive verification admitted no drafts, and no graded drafts
    arrived to move it back.
    """
    device = torch.device("cuda")
    estimator = OnlineAcceptanceEstimator(MAX_NUM_REQS, NUM_STEPS, device)
    estimator.REFIT_INTERVAL = 1
    before = estimator.intercepts.clone()
    slots = torch.zeros(1, dtype=torch.int32, device=device)
    features = torch.full((1, NUM_STEPS), 30.0, device=device)
    _drive_round(estimator, features, torch.zeros(1, device=device), slots)

    typical = torch.sigmoid(estimator.slope * 3.0 + estimator.intercepts[0])
    assert typical.item() > 0.05
    step = (estimator.intercepts - before).abs().max().item()
    assert step <= estimator.MAX_STEP + 1e-6



def test_for_confidence_head_starts_as_identity_on_probabilities():
    """Cold start for a trained confidence head must preserve its raw probabilities."""
    device = torch.device("cuda")
    estimator = OnlineAcceptanceEstimator.for_confidence_head(
        MAX_NUM_REQS, NUM_STEPS, device
    )
    raw = torch.tensor(
        [
            [0.78, 0.72, 0.71, 0.73],
            [0.92, 0.85, 0.64, 0.41],
            [0.15, 0.08, 0.05, 0.02],
        ],
        device=device,
        dtype=torch.float32,
    )
    probs = raw.clone()
    slots = torch.tensor([3, 1, 7], device=device, dtype=torch.int32)
    idx_mapping = slots.repeat_interleave(NUM_STEPS)
    estimator.calibrate_confidence_probs(probs, idx_mapping)

    torch.testing.assert_close(probs, raw, atol=1e-5, rtol=1e-5)
    expected_features = torch.log(raw / (1.0 - raw))
    torch.testing.assert_close(
        estimator.features[slots.long()], expected_features, atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(
        estimator.predictions[slots.long()], raw, atol=1e-5, rtol=1e-5
    )


@pytest.mark.parametrize("per_token_idx", [False, True])
def test_calibrate_confidence_probs_agrees_across_slot_and_batch_order(
    per_token_idx: bool,
):
    """Calibrated confidence-head probabilities land in both batch and slot order."""
    device = torch.device("cuda")
    torch.manual_seed(17)
    estimator = OnlineAcceptanceEstimator.for_confidence_head(
        MAX_NUM_REQS, NUM_STEPS, device
    )
    estimator.slope.fill_(0.92)
    estimator.intercepts[:] = torch.tensor(
        [-0.42, -0.64, -1.25, -0.99], device=device
    )

    num_reqs = 5
    slots = torch.randperm(MAX_NUM_REQS, device=device)[:num_reqs].to(torch.int32)
    idx_mapping = slots.repeat_interleave(NUM_STEPS) if per_token_idx else slots

    raw = torch.rand(num_reqs, NUM_STEPS, device=device) * 0.85 + 0.08
    probs = raw.clone()
    estimator.calibrate_confidence_probs(probs, idx_mapping)

    expected_f = torch.log(raw.double() / (1.0 - raw.double()))
    expected_p = torch.sigmoid(
        estimator.slope.double() * expected_f
        + estimator.intercepts.double()[None, :]
    ).float()

    torch.testing.assert_close(probs, expected_p, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        estimator.predictions[slots.long()], expected_p, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        estimator.features[slots.long()], expected_f.float(), atol=1e-4, rtol=1e-4
    )


def test_calibrate_confidence_probs_skips_cudagraph_padded_rows():
    """Padded rows carry slot -1 and must not overwrite any live slot's features."""
    device = torch.device("cuda")
    estimator = OnlineAcceptanceEstimator.for_confidence_head(
        MAX_NUM_REQS, NUM_STEPS, device
    )
    estimator.features.fill_(-77.0)
    estimator.predictions.fill_(-77.0)

    idx_mapping = torch.tensor(
        [2, 2, 2, 2, -1, -1, -1, -1], device=device, dtype=torch.int32
    )
    probs = torch.full((2, NUM_STEPS), 0.75, device=device)
    estimator.calibrate_confidence_probs(probs, idx_mapping)

    untouched = [i for i in range(MAX_NUM_REQS) if i != 2]
    assert (estimator.features[untouched] == -77.0).all()
    assert (estimator.predictions[untouched] == -77.0).all()
    assert (estimator.features[2] != -77.0).all()


def test_step_ignores_negative_idx_mapping_and_dead_row_cut():
    """Copy-drafted/padded slots (-1) and dead rows past dead_row_cut must not be graded."""
    device = torch.device("cuda")
    estimator = OnlineAcceptanceEstimator.for_confidence_head(
        MAX_NUM_REQS, NUM_STEPS, device
    )
    estimator.features[0] = torch.tensor([1.0, 1.0, 1.0, 1.0], device=device)
    estimator.predictions[0] = torch.tensor([0.7, 0.7, 0.7, 0.7], device=device)

    # Slot -1 (e.g. copy-drafted request) must not touch slot 0's accumulators.
    estimator.step(
        torch.tensor([-1], dtype=torch.int32, device=device),
        torch.tensor([4], dtype=torch.int32, device=device),
        torch.tensor([1], dtype=torch.int32, device=device),
    )
    assert float(estimator.counts.sum().item()) == 0.0

    # Slot 0 with num_sampled=2 (1 accepted draft), num_rejected=3, but dead_row_cut=1:
    # only position 0 was live and accepted; position 1 was dead and must not be graded.
    estimator.step(
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([2], dtype=torch.int32, device=device),
        torch.tensor([3], dtype=torch.int32, device=device),
        dead_row_cut=torch.tensor([1], dtype=torch.int32, device=device),
    )
    torch.testing.assert_close(
        estimator.counts,
        torch.tensor([1.0, 0.0, 0.0, 0.0], device=device),
    )


@pytest.mark.parametrize("device_name", ["cuda", "cpu"])
def test_step_fuses_dead_row_cut_and_copy_int_state(device_name: str):
    """Fused dead_row_cut and copy_int_state in step() matches unfused reference."""
    device = torch.device(device_name)
    torch.manual_seed(99)
    est_fused = OnlineAcceptanceEstimator.for_confidence_head(
        MAX_NUM_REQS, NUM_STEPS, device
    )
    est_ref = OnlineAcceptanceEstimator.for_confidence_head(
        MAX_NUM_REQS, NUM_STEPS, device
    )
    feats = torch.randn(MAX_NUM_REQS, NUM_STEPS, device=device)
    preds = torch.rand(MAX_NUM_REQS, NUM_STEPS, device=device) * 0.8 + 0.1
    est_fused.features.copy_(feats)
    est_fused.predictions.copy_(preds)
    est_ref.features.copy_(feats)
    est_ref.predictions.copy_(preds)

    idx_mapping = torch.tensor([0, 2, 5, -1, 7], dtype=torch.int32, device=device)
    num_sampled = torch.tensor([3, 2, 4, 1, 1], dtype=torch.int32, device=device)
    num_rejected = torch.tensor([2, 3, 1, 0, 4], dtype=torch.int32, device=device)
    dead_row_cut = torch.tensor([2, 2, 4, 0, 2], dtype=torch.int32, device=device)
    copy_int_state = torch.zeros((MAX_NUM_REQS, 2), dtype=torch.int32, device=device)
    # Mark slot 2 as having a pending CopyDrafter proposal (> 0 in column 1).
    copy_int_state[2, 1] = 8
    sink_events = torch.zeros((5, 6), dtype=torch.int32, device=device)
    # Mark batch request 4 (slot 7) as SinkOutcome.REJECTED: its rejected count must
    # be treated as 0 without launching separate eq/masked_fill kernels.
    sink_events[4, 0] = int(SinkOutcome.REJECTED)

    est_fused.step(
        idx_mapping,
        num_sampled,
        num_rejected,
        dead_row_cut=dead_row_cut,
        copy_int_state=copy_int_state,
        sink_events=sink_events,
    )

    sink_masked_rejected = num_rejected.masked_fill(
        sink_events[:, 0] == int(SinkOutcome.REJECTED), 0
    )
    live_rejected = (dead_row_cut - (num_sampled - 1).clamp_min(0)).clamp_min(0)
    ref_rejected = torch.minimum(sink_masked_rejected, live_rejected)
    safe_idx = idx_mapping.clamp_min(0)
    ref_idx = torch.where(
        (idx_mapping >= 0) & (copy_int_state[safe_idx, 1] > 0),
        -1,
        idx_mapping,
    )
    est_ref.step(ref_idx, num_sampled, ref_rejected)

    torch.testing.assert_close(est_fused.counts, est_ref.counts)
    torch.testing.assert_close(est_fused.info, est_ref.info)
    torch.testing.assert_close(est_fused.grad, est_ref.grad)


def test_confidence_head_online_irls_reduces_survival_mae():
    """Online IRLS calibration of an overconfident confidence head recovers true survival."""
    device = torch.device("cuda")
    torch.manual_seed(42)
    estimator = OnlineAcceptanceEstimator.for_confidence_head(
        MAX_NUM_REQS, NUM_STEPS, device
    )
    estimator.REFIT_INTERVAL = 10

    raw_row = torch.tensor([0.78, 0.72, 0.71, 0.71], device=device)
    true_cond = torch.tensor([0.677, 0.556, 0.396, 0.460], device=device)
    true_survival = torch.cumprod(true_cond, dim=0)
    raw_survival = torch.cumprod(raw_row, dim=0)

    num_reqs = 8
    slots = torch.arange(num_reqs, device=device, dtype=torch.int32)
    idx_mapping = slots.repeat_interleave(NUM_STEPS)

    for _ in range(200):
        probs = raw_row.unsqueeze(0).expand(num_reqs, NUM_STEPS).clone()
        estimator.calibrate_confidence_probs(probs, idx_mapping)
        draws = torch.rand(num_reqs, NUM_STEPS, device=device) < true_cond
        all_ok = draws.all(dim=1)
        first_fail = (~draws).int().argmax(dim=1)
        accepted = torch.where(
            all_ok, torch.full_like(first_fail, NUM_STEPS), first_fail
        )
        num_sampled = (accepted + 1).to(torch.int32)
        num_rejected = (NUM_STEPS - accepted).to(torch.int32)
        estimator.step(slots, num_sampled, num_rejected)

    test_probs = raw_row.unsqueeze(0).clone()
    estimator.calibrate_confidence_probs(test_probs, slots[:1])
    calibrated_survival = torch.cumprod(test_probs[0], dim=0)

    raw_mae = (raw_survival - true_survival).abs().mean().item()
    cal_mae = (calibrated_survival - true_survival).abs().mean().item()
    assert raw_mae > 0.15
    assert cal_mae < 0.03
    assert calibrated_survival[3].item() < 0.11


def test_warm_start_irls_fisher_retention_damps_alternating_domain_swings():
    """Alternating code and prose rounds must keep intercepts bounded without
    erasing curvature, while stationary shifts still converge."""
    device = torch.device("cuda")
    torch.manual_seed(7)
    est = OnlineAcceptanceEstimator.for_confidence_head(
        8, 5, device, warm_start=True
    )
    est.reset_for_confidence_head(warm_start=True, with_margin=True)
    est.REFIT_INTERVAL = 25
    slots = torch.arange(8, device=device, dtype=torch.int32)
    raw_probs = torch.full((8, 5), 0.75, dtype=torch.float32, device=device)
    idx_mapping = slots.repeat_interleave(5)

    # Alternate between high-acceptance code (p_0~0.75) and prose (p_0~0.55)
    # rounds of 25 steps each; retained Fisher info damps per-round swing.
    b0_history = []
    for round_idx in range(8):
        p_target = (
            torch.tensor([0.75, 0.65, 0.58, 0.55, 0.52], device=device)
            if round_idx % 2 == 0
            else torch.tensor([0.55, 0.45, 0.40, 0.38, 0.35], device=device)
        )
        for _ in range(est.REFIT_INTERVAL):
            probs = raw_probs.clone()
            est.calibrate_confidence_probs(probs, idx_mapping)
            draws = torch.rand(8, 5, device=device) < p_target
            all_ok = draws.all(dim=1)
            first_fail = (~draws).int().argmax(dim=1)
            accepted = torch.where(all_ok, torch.full_like(first_fail, 5), first_fail)
            num_sampled = (accepted + 1).to(torch.int32)
            num_rejected = (5 - accepted).to(torch.int32)
            est.step(slots, num_sampled, num_rejected)
        b0_history.append(float(est.intercepts[0].item()))

    max_swing = max(abs(b - a) for a, b in zip(b0_history, b0_history[1:]))
    assert max_swing < 0.25, f"intercept swung by {max_swing:.3f}: {b0_history}"

    # Under a sustained stationary regime, Fisher retention still adapts smoothly.
    est_stat = OnlineAcceptanceEstimator.for_confidence_head(
        8, 5, device, warm_start=True
    )
    est_stat.reset_for_confidence_head(warm_start=True, with_margin=True)
    est_stat.REFIT_INTERVAL = 25
    target_high = torch.tensor([0.85, 0.80, 0.75, 0.72, 0.70], device=device)
    b0_start = float(est_stat.intercepts[0].item())
    for _ in range(12 * est_stat.REFIT_INTERVAL):
        probs = raw_probs.clone()
        est_stat.calibrate_confidence_probs(probs, idx_mapping)
        draws = torch.rand(8, 5, device=device) < target_high
        all_ok = draws.all(dim=1)
        first_fail = (~draws).int().argmax(dim=1)
        accepted = torch.where(all_ok, torch.full_like(first_fail, 5), first_fail)
        est_stat.step(
            slots,
            (accepted + 1).to(torch.int32),
            (5 - accepted).to(torch.int32),
        )
    assert float(est_stat.intercepts[0].item()) > b0_start + 0.35


@pytest.mark.parametrize("device_name", ["cuda", "cpu"])
def test_extended_draft_tail_does_not_skew_trained_block_slope_or_intercepts(
    device_name: str,
):
    """Selection-biased observations at extended positions 5..6 must not shift the
    trained 5-draft block's shared slope or 0..4 intercepts, while still fitting 5..6."""
    device = torch.device(device_name)
    est7 = OnlineAcceptanceEstimator.for_confidence_head(4, 7, device, warm_start=True)
    est5 = OnlineAcceptanceEstimator.for_confidence_head(4, 5, device, warm_start=True)
    est7.reset_for_confidence_head(warm_start=True, with_margin=True)
    est5.reset_for_confidence_head(warm_start=True, with_margin=True)
    est7.REFIT_INTERVAL = 10
    est5.REFIT_INTERVAL = 10

    assert (est7.info[5:, 2] == OnlineAcceptanceEstimator._WARM_PRIOR_CURVATURE).all()
    assert (est7.counts[5:] == OnlineAcceptanceEstimator._WARM_PRIOR_COUNTS).all()

    feats7 = torch.tensor(
        [[1.8, 1.4, 1.1, 0.9, 0.7, 3.5, 3.2]], dtype=torch.float32, device=device
    )
    preds7 = torch.sigmoid(est7.slope[0] * feats7 + est7.intercepts[None, :])
    b5_start = float(est7.intercepts[5].item())
    slots = torch.tensor([0], dtype=torch.int32, device=device)

    for step in range(20):
        est7.features[0].copy_(feats7[0])
        est7.predictions[0].copy_(preds7[0])
        est5.features[0].copy_(feats7[0, :5])
        est5.predictions[0].copy_(preds7[0, :5])
        if step % 2 == 0:
            # 7-draft step accepting all 7 drafts (selection-biased tail burst).
            est7.step(
                slots,
                torch.tensor([8], dtype=torch.int32, device=device),
                torch.tensor([0], dtype=torch.int32, device=device),
            )
            est5.step(
                slots,
                torch.tensor([6], dtype=torch.int32, device=device),
                torch.tensor([0], dtype=torch.int32, device=device),
            )
        else:
            # 5-draft step rejecting at draft 2.
            est7.step(
                slots,
                torch.tensor([3], dtype=torch.int32, device=device),
                torch.tensor([2], dtype=torch.int32, device=device),
            )
            est5.step(
                slots,
                torch.tensor([3], dtype=torch.int32, device=device),
                torch.tensor([2], dtype=torch.int32, device=device),
            )
        preds7 = torch.sigmoid(est7.slope[0] * feats7 + est7.intercepts[None, :])

    torch.testing.assert_close(est7.slope, est5.slope, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        est7.intercepts[:5], est5.intercepts, atol=1e-6, rtol=1e-6
    )
    assert float(est7.intercepts[5].item()) > b5_start


@pytest.mark.parametrize("head,margin", [(False, False), (True, False), (True, True)])
def test_dspark_forgets_synthetic_grades_in_place(head, margin):
    from spark_ds41.spec_decode.dspark import DSparkSpeculator

    def initial():
        est = OnlineAcceptanceEstimator(8, 7, torch.device("cuda"))
        if head:
            est.reset_for_confidence_head(warm_start=True, with_margin=margin)
        return est

    spec = object.__new__(DSparkSpeculator)
    spec.use_confidence_head = head
    spec._confidence_margin = margin
    model = spec.acceptance_estimator = initial()
    wanted = initial()
    names = ("_param_buf", "slope", "intercepts", "features", "predictions",
             "counts", "info", "grad")
    ptrs = {k: getattr(model, k).data_ptr() for k in names}
    model.features.fill_(0.25)
    model.predictions.fill_(0.75)
    slots = torch.arange(8, device="cuda", dtype=torch.int32)
    sampled = torch.full((8,), 2, device="cuda", dtype=torch.int32)
    rejected = torch.full_like(sampled, 1)
    # Exercise both a partial window and a completed fit. The same object
    # supplies tensors to CUDA graphs captured between the warmup passes.
    for n in (16, model.REFIT_INTERVAL + 1):
        for _ in range(n):
            model.step(slots, sampled, rejected)
        assert not torch.equal(model.counts, wanted.counts)
        spec.reset_state()
        assert spec.acceptance_estimator is model
        assert model._steps_since_refit == model._refits == 0
        assert model.is_calibrated == wanted.is_calibrated
        for key in names:
            actual = getattr(model, key)
            assert actual.data_ptr() == ptrs[key]
            torch.testing.assert_close(actual, getattr(wanted, key), rtol=0, atol=0)
        model.features.fill_(0.25)
        model.predictions.fill_(0.75)

    # Disabled estimators and a second cleanup must also be safe.
    spec.acceptance_estimator = None
    spec.reset_state()
