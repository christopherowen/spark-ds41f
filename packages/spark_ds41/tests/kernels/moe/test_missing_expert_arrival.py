# SPDX-License-Identifier: Apache-2.0
"""The kernels of missing experts read each half of an expert's weights only after its wait."""
from __future__ import annotations

import ctypes
import os
import threading
import time

import pytest
import torch

from spark_ds41.expert_slots.cache import ExpertPackMeta, GlobalExpertSlotPool, pack_layer_experts
from spark_ds41.tilelang import linear
from spark_ds41.tilelang.moe import MoeExpertsV41Plan, workspace_bytes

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


def _of_the_next(part):
    """The same weights, each expert's in the slot of another."""
    return part.view(torch.uint8).roll(1, 0).view(part.dtype)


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
            part.copy_(_of_the_next(right) if wrong else right)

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


class _Gates:
    """Waits on the GPU of the current stream, each opened from here."""

    def __init__(self, count):
        self.words = torch.zeros(count, dtype=torch.int32, pin_memory=True)
        self.wait = ctypes.CDLL("libcuda.so.1").cuStreamWaitValue32_v2
        self.wait.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
        self.stream = torch.cuda.current_stream().cuda_stream

    def close(self, gate):
        assert self.wait(self.stream, self.words.data_ptr() + 4 * gate, 1, 0) == 0

    def open(self, gate):
        self.words[gate] = 1


def test_kernels_launched_early_read_nothing_before_it_is_there(layer):
    """All kernels are launched while the GPU still waits, first for the routes, then for W1 and
    W3, then for W2. A kernel that reads its tile list or its weights before its turn, as one
    chained to the kernel ahead may, reads those of the call before or wrong weights."""
    plan, weights, x = layer
    generator = torch.Generator().manual_seed(9)
    topk_weights = torch.softmax(torch.randn(ROWS, TOPK, device="cuda"), -1)
    held = [[part.clone() for part in _parts(role)] for role in weights]
    side = torch.cuda.Stream()
    workspace = torch.zeros(
        workspace_bytes(plan.workspace_specs(ROWS, torch.int64)), dtype=torch.uint8, device="cuda"
    )

    def outputs(ids, slots, **waits):
        _, layout, y = plan.run_routed(
            x, ids, topk_weights, weights, workspace, expert_to_slot=slots, **waits
        )
        return layout, y

    def kept(layout, y):
        return y[layout["route_pos"][:4].reshape(-1).long()].clone()

    def arrive(role):
        with torch.cuda.stream(side):
            for part, right in zip(_parts(weights[role]), held[role]):
                part.copy_(right)
        side.synchronize()

    for turn in range(8):
        before, now = _routes(generator), _routes(generator)
        want = kept(*outputs(*now))
        outputs(*before)  # leaves its own tile list and rows in the workspace
        for role in range(2):
            for part in _parts(weights[role]):
                part.copy_(_of_the_next(part))
        torch.cuda.synchronize()
        gates = _Gates(3)
        rescue = threading.Timer(15.0, lambda: gates.words.fill_(1))
        rescue.start()
        gates.close(0)
        layout, y = outputs(
            *now, wait_w13=lambda: gates.close(1), wait_w2=lambda: gates.close(2)
        )
        last = torch.cuda.current_stream().record_event()
        for gate in range(3):
            time.sleep(0.002 * (turn % 3))
            assert not last.query()
            if gate:
                arrive(gate - 1)
            gates.open(gate)
        last.synchronize()
        assert rescue.is_alive(), "the GPU waited for something that had to come after it"
        rescue.cancel()
        assert torch.equal(kept(layout, y), want)


@pytest.mark.usefixtures("slot_memory")
@pytest.mark.parametrize("half", ["w13", "w2"])
def test_a_failed_read_is_an_error_and_leaves_no_kernel_waiting(tmp_path, half):
    """The pack ends early: the layer raises, and the GPU does not wait for what never came."""
    hidden, intermediate, experts = 256, 128, 16
    plan = MoeExpertsV41Plan(
        experts, TOPK, hidden, intermediate, swiglu_limit=7.0, out_dtype=torch.bfloat16,
        num_slots=10, narrow_codes=False, slot_map=True,
    )
    plan.declare_kernels()
    meta = ExpertPackMeta.from_plan(plan)
    weights = plan.prepare_weights(*_make_random_weights(experts, hidden, intermediate, seed=3))
    path = pack_layer_experts(tmp_path / "layer.bin", meta, *weights)
    pool = GlobalExpertSlotPool(meta, total_slots=10, half_life_steps=16.0, prefill_protect_rows=8)
    try:
        view = pool.register_layer(meta=meta, pack_path=path, nowait_decode=False)
        view.preload_experts_from_disk([0, 1, 2, 3, 4])
        x = linear.cast_mxfp8(torch.randn(2, hidden, dtype=torch.bfloat16, device="cuda"))
        topk_weights = torch.full((2, TOPK), 0.25, device="cuda")
        out = torch.empty(2, hidden, dtype=torch.bfloat16, device="cuda")

        def run(*ids):
            view.run(plan, x, torch.tensor(ids, device="cuda"), topk_weights, out)

        run([0, 1, 2, 5], [3, 4, 6, 0])
        torch.cuda.synchronize()
        lost = meta.w2_role_bytes if half == "w2" else meta.w2_role_bytes + meta.w13_role_bytes
        os.truncate(path, os.path.getsize(path) - lost)
        with pytest.raises(RuntimeError, match="short"):
            run([0, 1, 2, 15], [3, 4, 14, 0])
        done = torch.cuda.current_stream().record_event()
        for _ in range(500):
            if done.query():
                break
            time.sleep(0.01)
        assert done.query(), "kernels still wait for the failed read"
    finally:
        pool.close()
