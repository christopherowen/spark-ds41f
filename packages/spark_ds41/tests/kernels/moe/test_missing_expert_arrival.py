# SPDX-License-Identifier: Apache-2.0
"""The kernels of missing experts read each half of an expert's weights only after its wait."""
from __future__ import annotations

import pytest
import torch

from spark_ds41.tilelang import linear
from spark_ds41.tilelang.moe import MoeExpertsV41Plan

from .test_expert_pool_fast_decode import _make_random_weights

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
SLOTS, TOPK, ROWS = 12, 4, 6


@pytest.fixture(scope="module", params=[(256, 128), (5120, 2304)], ids=["small", "tp1"])
def layer(request):
    hidden, intermediate = request.param
    plan = MoeExpertsV41Plan(
        24, TOPK, hidden, intermediate, swiglu_limit=7.0, out_dtype=torch.bfloat16,
        num_slots=SLOTS, narrow_codes=False, slot_map=True,
    )
    plan.declare_kernels()
    weights = plan.prepare_weights(*_make_random_weights(SLOTS, hidden, intermediate, seed=11))
    x = linear.cast_mxfp8(torch.randn(ROWS, hidden, dtype=torch.bfloat16, device="cuda"))
    return plan, weights, x


def _parts(role):
    return [part for part in role if part is not None and part.numel() > 0]


def _routes(generator):
    """Rows of four different experts out of twelve that have a slot; the last two rows are dead."""
    ids = torch.stack([torch.randperm(SLOTS, generator=generator)[:TOPK] for _ in range(ROWS)])
    ids[4:] = -1
    slots = torch.full((24,), -1, dtype=torch.int32)
    slots[:SLOTS] = torch.randperm(SLOTS, generator=generator).to(torch.int32)
    return ids.cuda(), slots.cuda()


@pytest.mark.parametrize("late", ["w13", "w2", "both"])
def test_kernels_read_each_half_only_after_its_wait(layer, late):
    """The slots hold other weights until the wait: whatever a kernel launched before it had read
    of them would show in the output."""
    plan, weights, x = layer
    generator = torch.Generator().manual_seed(5)
    topk_weights = torch.softmax(torch.randn(ROWS, TOPK, device="cuda"), -1)
    held = [[part.clone() for part in _parts(role)] for role in weights]

    def fill(role, wrong):
        for part, right in zip(_parts(weights[role]), held[role]):
            part.copy_(right.roll(1, 0) if wrong else right)

    def outputs(ids, slots, **waits):
        _, layout, y = plan.run_routed(x, ids, topk_weights, weights, expert_to_slot=slots, **waits)
        places = layout["route_pos"][:4].reshape(-1).long()
        return y[places].clone()

    for _ in range(8):
        ids, slots = _routes(generator)
        want = outputs(ids, slots)
        asked = []
        for role, name in enumerate(("w13", "w2")):
            if late in (name, "both"):
                fill(role, wrong=True)
        torch.cuda.synchronize()

        def arrive(role, name):
            asked.append(name)
            if late in (name, "both"):
                fill(role, wrong=False)

        got = outputs(
            ids, slots, wait_w13=lambda: arrive(0, "w13"), wait_w2=lambda: arrive(1, "w2")
        )
        assert asked == ["w13", "w2"]
        assert torch.equal(got, want)
