# SPDX-License-Identifier: Apache-2.0
"""The kernels of missing experts read the second half of an expert's weights only after its wait.

The first half (w1 and w3) has arrived when ``run_routed`` is called. The second (w2) may still be
on its way: ``wait_w2`` is called after the kernels that need only the first half are launched.
"""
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


def _moved(part):
    """The same bytes at other places. ``roll`` has no kernel for uint16."""
    signed = {torch.uint16: torch.int16, torch.uint32: torch.int32}.get(part.dtype)
    return part.roll(1, 0) if signed is None else part.view(signed).roll(1, 0).view(part.dtype)


def _routes(generator):
    """Rows of four different experts out of twelve that have a slot; the last two rows are dead."""
    ids = torch.stack([torch.randperm(SLOTS, generator=generator)[:TOPK] for _ in range(ROWS)])
    ids[4:] = -1
    slots = torch.full((24,), -1, dtype=torch.int32)
    slots[:SLOTS] = torch.randperm(SLOTS, generator=generator).to(torch.int32)
    return ids.cuda(), slots.cuda()


def test_no_kernel_reads_the_second_half_before_its_wait(layer):
    """The slots hold another second half until the wait: whatever a kernel launched before it had
    read of that would show in the output."""
    plan, weights, x = layer
    generator = torch.Generator().manual_seed(5)
    topk_weights = torch.softmax(torch.randn(ROWS, TOPK, device="cuda"), -1)
    held = [part.clone() for part in _parts(weights[1])]

    def fill(wrong):
        for part, right in zip(_parts(weights[1]), held, strict=True):
            part.copy_(_moved(right) if wrong else right)

    def outputs(ids, slots, **waits):
        _, layout, y = plan.run_routed(x, ids, topk_weights, weights, expert_to_slot=slots, **waits)
        places = layout["route_pos"][:4].reshape(-1).long()
        return y[places].clone()

    for _ in range(8):
        ids, slots = _routes(generator)
        want = outputs(ids, slots)
        fill(wrong=True)
        torch.cuda.synchronize()
        assert not torch.equal(outputs(ids, slots), want)  # the other half does show
        waits = []

        def arrive():
            waits.append(1)
            fill(wrong=False)

        got = outputs(ids, slots, wait_w2=arrive)
        assert waits == [1]
        assert torch.equal(got, want)
