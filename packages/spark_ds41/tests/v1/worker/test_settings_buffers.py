# SPDX-License-Identifier: Apache-2.0
"""The settings that kernels read from host memory, with two steps in flight."""

import pytest
import torch

from vllm import SamplingParams

from spark_ds41.sampling.states import SamplingStates

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

REQS, STEPS = 8, 24
NAMES = ("temperature", "draft_temperature", "top_k", "top_p", "min_p", "seeds")


def params(step: int, slot: int) -> SamplingParams:
    n = 1 + step * REQS + slot
    return SamplingParams(temperature=n / 200, top_k=n, top_p=1 - n / 400, min_p=n / 1000, seed=n)


@pytest.mark.parametrize("scale", [1.0, 0.5], ids=["one-temperature", "draft-temperature"])
def test_a_late_drafter_reads_the_settings_of_its_own_step(scale):
    """A step is prepared when the tokens of the step two before it have left. That one's
    drafter runs after them and may still be waiting for the GPU. Here it always is, and in
    every step requests join and take the places of others."""
    states = SamplingStates(REQS, 1024, draft_temperature_scale=scale)
    busy = torch.randn(4096, 4096, device="cuda")
    tokens_left, wanted, read = [], [], []
    for slot in range(REQS):
        states.add_request(slot, params(0, slot))
    for step in range(STEPS):
        if step >= 2:
            tokens_left[step - 2].synchronize()  # what the engine waits for, and no more
        for slot in (step % REQS, (3 * step + 1) % REQS):
            states.add_request(slot, params(step, slot))
        states.apply_staged_writes()
        wanted.append({name: getattr(states, name).cpu.clone() for name in NAMES})
        tokens_left.append(torch.cuda.Event())
        tokens_left[-1].record()
        for _ in range(6):
            busy @ busy
        read.append({name: getattr(states, name).gpu.clone() for name in NAMES})  # the drafter
    for step in range(STEPS):
        for name in NAMES:
            got = read[step][name].cpu()
            assert torch.equal(got, wanted[step][name]), (step, name, got, wanted[step][name])
