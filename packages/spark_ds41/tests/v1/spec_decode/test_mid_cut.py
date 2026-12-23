# SPDX-License-Identifier: Apache-2.0
"""The mid-model draft cut's kernels against a torch reference: the staged drafts, the
probe's score of each, and the rows and cut they leave. A disarmed step changes nothing."""

import math

import pytest
import torch

from vllm.platforms import current_platform

if not (
    current_platform.is_cuda() and current_platform.is_device_capability_family(120)
):
    pytest.skip("TileLang kernels target SM120/SM121", allow_module_level=True)

pytest.importorskip("tilelang")

from spark_ds41.spec_decode.mid_cut import MAX_DRAFTS, MAX_ROWS, OFF  # noqa: E402
from spark_ds41.tilelang import mid_cut as kernels  # noqa: E402

DEVICE = torch.device("cuda")
HIDDEN, COLS, VOCAB = 5120, 64, 4096


def _probe(seed: int) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device=DEVICE).manual_seed(seed)

    def normal(*shape, scale=1.0):
        return torch.randn(shape, generator=gen, device=DEVICE) * scale

    return {
        "projection": normal(COLS, HIDDEN, scale=HIDDEN**-0.5).to(torch.bfloat16),
        "offset": normal(COLS, scale=0.1),
        "table": normal(VOCAB, COLS, scale=0.2).to(torch.bfloat16),
        "bias": normal(MAX_DRAFTS, scale=0.5),
    }


def _step(seed: int, rows: int):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    state = (torch.randn((rows, HIDDEN), generator=gen, device=DEVICE) * 7.0).to(torch.bfloat16)
    ids = torch.randint(0, VOCAB, (rows,), generator=gen, device=DEVICE, dtype=torch.int32)
    confidence = torch.rand((5,), generator=gen, device=DEVICE)
    return state, ids, confidence


def _run(probe, state, ids, confidence, cut: int, drafts: int, log_tau: float, gain=0.7):
    stage = torch.full((1 + MAX_DRAFTS,), OFF, device=DEVICE)
    live = torch.full((1,), -1, dtype=torch.int32, device=DEVICE)
    log_accept = torch.zeros((MAX_DRAFTS,), device=DEVICE)
    padding = torch.zeros((MAX_ROWS,), dtype=torch.bool, device=DEVICE)
    padding[min(cut, drafts) + 1 :] = True  # the step's own cut, and the graph's spare rows
    kernels.stage(
        confidence, torch.tensor([cut], dtype=torch.int32, device=DEVICE), probe["bias"],
        stage, live, drafts, gain, log_tau,
    )  # fmt: skip
    kernels.score(
        state, ids, probe["projection"], probe["offset"], probe["table"], stage, live, log_accept
    )
    kernels.apply(padding[: state.shape[0]], stage, live, log_accept)
    return int(live), padding, log_accept


def _reference(probe, state, ids, confidence, kept: int, gain=0.7) -> list[float]:
    p = confidence.double().clamp(1e-6, 1 - 1e-6)
    x = state[:kept].double()
    x = x / x.pow(2).mean(1, keepdim=True).sqrt()
    q = x @ probe["projection"].double().T - probe["offset"].double()
    entry = probe["table"].double()[ids[1 : kept + 1].long()]
    z = (q[:, :-1] * entry[:, :-1]).sum(1) + q[:, -1] + entry[:, -1]
    z = z + gain * torch.logit(p[:kept]) + probe["bias"].double()[:kept]
    return torch.nn.functional.logsigmoid(z).tolist()


@pytest.mark.parametrize("rows", range(2, MAX_ROWS + 1))
@pytest.mark.parametrize("tau", [0.05, 0.3, 0.8])
def test_the_cut_is_the_probe_s_survival(rows: int, tau: float):
    probe = _probe(rows)
    for seed in range(8):
        state, ids, confidence = _step(100 * rows + seed, rows)
        drafts = min(rows - 1, 5)
        cut = 1 + seed % (drafts + 1)  # past the drafts too: a request the step never cut
        kept = min(cut, drafts)
        live, padding, log_accept = _run(
            probe, state, ids, confidence, cut, drafts, math.log(tau)
        )
        want = _reference(probe, state, ids, confidence, kept)
        assert log_accept[:kept].tolist() == pytest.approx(want, abs=2e-3)
        survival, expected = 0.0, kept
        for j, value in enumerate(log_accept[:kept].tolist()):
            survival += value
            if survival < math.log(tau):
                expected = j
                break
        assert live == expected
        assert padding.tolist() == [row > expected for row in range(MAX_ROWS)]


def test_a_disarmed_step_is_left_alone():
    probe = _probe(1)
    state, ids, confidence = _step(1, 6)
    live, padding, log_accept = _run(probe, state, ids, confidence, 3, 5, OFF)
    assert live == 3
    assert padding.tolist() == [row > 3 for row in range(MAX_ROWS)]
    assert not log_accept.any()


def test_a_state_that_is_not_finite_drops_nothing():
    probe = _probe(2)
    state, ids, confidence = _step(2, 6)
    state[0, 0] = float("nan")
    live, padding, _ = _run(probe, state, ids, confidence, 5, 5, math.log(0.3))
    assert live == 5 and not padding[:6].any()


def test_the_same_step_gives_the_same_bits():
    probe = _probe(3)
    state, ids, confidence = _step(3, 6)
    runs = [_run(probe, state, ids, confidence, 5, 5, math.log(0.05))[2] for _ in range(20)]
    assert all(torch.equal(runs[0], other) for other in runs[1:])


def test_declared_calls_are_the_launched_ones():
    declared = {(id(function), args) for function, args, _ in kernels.calls(HIDDEN, COLS, MAX_DRAFTS)}
    assert declared == {
        (id(kernels.mid_cut_stage_kernel), (MAX_DRAFTS,)),
        (id(kernels.mid_cut_score_kernel), (HIDDEN, COLS, MAX_DRAFTS)),
        (id(kernels.mid_cut_apply_kernel), (MAX_DRAFTS,)),
    }
