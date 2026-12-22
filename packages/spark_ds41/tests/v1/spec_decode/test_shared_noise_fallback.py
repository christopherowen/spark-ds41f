# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The full-vocabulary verifier with drafts picked by the target's own keyed noise.

A step with a grammar, logprobs or one request's top_p verifies from gathered logits.
Its drafts can carry the noise the redraw uses, so the accept-or-redraw test would
commit tokens off the target's distribution."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spark_ds41.sampling import rejection_sampler as rejection_sampler_module
from spark_ds41.sampling.rejection_sampler import RejectionSampler
from spark_ds41.sampling.tilelang_rejection import verify_and_resample_from_shards

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

# The drafter is flatter than the target and prefers another token.
TARGET = (0.6, 0.3, 0.08, 0.02)
DRAFTER = (0.2, 0.55, 0.1, 0.15)


def _sampler(temperature: torch.Tensor, seeds: torch.Tensor) -> SimpleNamespace:
    return SimpleNamespace(
        use_fp64_gumbel=False,
        logprobs_mode="raw_logprobs",
        needs_logits_processing=np.zeros(temperature.shape[0], dtype=bool),
        any_non_temperature_logits_processing=lambda idx: False,
        apply_sampling_params=lambda logits, *args, **kwargs: logits,
        sampling_states=SimpleNamespace(
            temperature=SimpleNamespace(gpu=temperature),
            seeds=SimpleNamespace(gpu=seeds),
        ),
    )


def _rejection_sampler(sampler, *, shared_noise: bool, steps: int) -> RejectionSampler:
    rs = RejectionSampler.__new__(RejectionSampler)
    rs.sampler = sampler
    rs.sink = None
    rs.watermark_key = None
    rs.synthetic_conditional_rates = None
    rs.use_block_verification = True
    rs.num_speculative_steps = rs.num_draft_steps = steps
    rs.shared_noise_drafts = shared_noise
    return rs


@pytest.mark.parametrize("shared_noise", [False, True])
@pytest.mark.parametrize("draft_logits", [False, True])
def test_fallback_follows_the_drafter(monkeypatch, shared_noise, draft_logits):
    """Only one-hot drafts of a drafter that shares its noise take the target's own
    draw; every other configuration keeps the accept-or-redraw test."""
    calls = []

    def verified(name):
        def run(*args, **kwargs):
            calls.append((name, kwargs.get("coupled", False)))
            return torch.zeros(2, 2, dtype=torch.int64), torch.ones(2, dtype=torch.int32)

        return run

    monkeypatch.setattr(rejection_sampler_module, "rejection_sample", verified("redraw"))
    monkeypatch.setattr(
        rejection_sampler_module, "verify_and_resample_from_shards", verified("own")
    )
    rs = _rejection_sampler(
        _sampler(torch.ones(2), torch.zeros(2, dtype=torch.int64)),
        shared_noise=shared_noise,
        steps=1,
    )
    rs._verify(
        torch.zeros(4, 8),
        torch.zeros(2, 1, 8) if draft_logits else None,
        torch.zeros(4, dtype=torch.int32),
        torch.arange(4),
        torch.tensor([0, 2, 4], dtype=torch.int32),
        torch.arange(2),
        np.arange(2),
        torch.arange(2).repeat_interleave(2),
        torch.tensor([0, 1, 0, 1], dtype=torch.int32),
    )
    expected = ("own", True) if shared_noise and not draft_logits else ("redraw", False)
    assert calls == [expected]


def _own_draw(probs, n, pos, temperature, seeds, steps):
    """argmax(log p + noise) at one row a request: a drafter's or the target's draw."""
    logits = torch.tensor(probs, device="cuda").log().expand(n, -1).contiguous()
    states = torch.arange(n, device="cuda")
    sampled, count = verify_and_resample_from_shards(
        logits,
        torch.zeros(n, dtype=torch.int32, device="cuda"),
        torch.arange(n + 1, dtype=torch.int32, device="cuda"),
        pos,
        states,
        states,
        torch.zeros(n, dtype=torch.int32, device="cuda"),
        temperature,
        seeds,
        steps,
        vocab_start=0,
        vocab_size=len(probs),
        tp_size=1,
        coupled=True,
    )
    assert (count == 1).all()
    return sampled[:, 0].clone()


def _verify_shared_noise_drafts(shared_noise: bool, n: int):
    """One draft a request, picked by the drafter with the target's noise."""
    steps = 1
    temperature = torch.ones(n, device="cuda")
    seeds = torch.arange(n, dtype=torch.int64, device="cuda") * 7919 + 13
    pos = torch.arange(2 * n, dtype=torch.int64, device="cuda") % 61
    first = pos[::2].contiguous()
    own = _own_draw(TARGET, n, first, temperature, seeds, steps)
    draft = _own_draw(DRAFTER, n, first, temperature, seeds, steps)
    drafts = torch.zeros(2 * n, dtype=torch.int32, device="cuda")
    drafts[1::2] = draft.int()
    states = torch.arange(n, device="cuda")
    rs = _rejection_sampler(
        _sampler(temperature, seeds), shared_noise=shared_noise, steps=steps
    )
    _, sampled, count = rs._verify(
        torch.tensor(TARGET, device="cuda").log().expand(2 * n, -1).contiguous(),
        None,
        drafts,
        pos,
        torch.arange(n + 1, dtype=torch.int32, device="cuda") * 2,
        states,
        np.arange(n),
        states.repeat_interleave(2),
        torch.arange(2, dtype=torch.int32, device="cuda").repeat(n),
    )
    return sampled[:, 0], count, own, draft


@_CUDA
def test_fallback_commits_the_targets_own_draw():
    """The committed token is the target's own keyed draw whatever was drafted, and
    a draft counts as accepted exactly when it is that draw."""
    token, count, own, draft = _verify_shared_noise_drafts(True, 4096)
    assert (draft != own).any() and (draft == own).any()
    assert torch.equal(token, own)
    assert torch.equal(count, 1 + (draft == own).int())


@_CUDA
@pytest.mark.parametrize("shared_noise", [True, False])
def test_redrawing_with_the_drafts_noise_leaves_the_distribution(shared_noise):
    """Over 200,000 requests the shared-noise rule matches the target within 0.005
    total variation. The control is the rule it replaces, which is off by more than
    0.02 on the same drafts."""
    n = 200_000
    token, _, _, _ = _verify_shared_noise_drafts(shared_noise, n)
    observed = torch.bincount(token, minlength=len(TARGET)).double().cpu() / n
    distance = (observed - torch.tensor(TARGET, dtype=torch.float64)).abs().sum() / 2
    assert distance < 0.005 if shared_noise else distance > 0.02
