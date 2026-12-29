# SPDX-License-Identifier: Apache-2.0
"""The first experts are read beside other work, until a step needs the slots."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from spark_ds41.expert_slots import cache
from spark_ds41.expert_slots.cache import (
    ExpertPackMeta,
    GlobalExpertSlotPool,
    pack_layer_experts,
)
from spark_ds41.tilelang import linear
from spark_ds41.tilelang.moe import MoeExpertsV41Plan
from tests.kernels.moe.test_expert_pool_fast_decode import _make_random_weights

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

HIDDEN, INTERMEDIATE, TOPK, EXPERTS, SLOTS = 256, 128, 2, 12, 8


@pytest.fixture
def parts(tmp_path: Path):
    kwargs = dict(swiglu_limit=7.0, out_dtype=torch.bfloat16)
    ref_plan = MoeExpertsV41Plan(EXPERTS, TOPK, HIDDEN, INTERMEDIATE, **kwargs)
    plan = MoeExpertsV41Plan(
        EXPERTS, TOPK, HIDDEN, INTERMEDIATE, **kwargs,
        num_slots=SLOTS, narrow_codes=False, slot_map=True,
    )
    ref_plan.declare_kernels()
    plan.declare_kernels()
    meta = ExpertPackMeta.from_plan(plan)
    packs, refs = [], []
    for layer in range(2):
        weights = _make_random_weights(EXPERTS, HIDDEN, INTERMEDIATE, seed=9200 + layer)
        packs.append(tmp_path / f"fill_l{layer}.bin")
        pack_layer_experts(packs[-1], meta, *plan.prepare_weights(*weights))
        refs.append(ref_plan.prepare_weights(*weights))
    pools = []

    def pool_with(first: list[list[int]]):
        pool = GlobalExpertSlotPool(
            meta, total_slots=SLOTS, allocate_on_init=False, defer_allocation=True
        )
        pools.append(pool)
        views = [pool.register_layer(meta=meta, pack_path=pack) for pack in packs]
        for view, experts in zip(views, first):
            view._deferred_preload_experts = list(experts)
        return pool, views

    def step(views, layer: int, ids: list[list[int]]) -> None:
        rows = len(ids)
        x = linear.cast_mxfp8(torch.randn(rows, HIDDEN, dtype=torch.bfloat16, device="cuda"))
        topk_ids = torch.tensor(ids, dtype=torch.int32, device="cuda")
        topk_weights = torch.softmax(torch.randn(rows, TOPK, device="cuda"), dim=-1)
        got, want = (
            torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device="cuda") for _ in range(2)
        )
        views[layer].run(plan, x, topk_ids, topk_weights, got)
        ref_plan.run(x, topk_ids, topk_weights, refs[layer], want)
        torch.cuda.synchronize()
        assert torch.equal(got, want)

    yield pool_with, step
    for pool in pools:
        pool.close()


def owners(pool: GlobalExpertSlotPool) -> list[tuple[int, int]]:
    return list(zip(pool.slot_owner_layer.tolist(), pool.slot_owner_expert.tolist()))


def finish(pool: GlobalExpertSlotPool) -> None:
    """Let the fill read everything, then use the slots."""
    pool._first_fill.join()
    pool.pause_first_fill()


@pytest.fixture
def held(monkeypatch):
    """Reads two experts at a time. The second batch waits for ``go``, or for a pause."""
    monkeypatch.setattr(cache, "FIRST_FILL_BATCH", 2)
    read, batches, second, go = (
        GlobalExpertSlotPool._read_experts, [], threading.Event(), threading.Event()
    )

    def one_batch(self, reader, reads):
        if threading.current_thread() is not threading.main_thread():
            batches.append(reads)
            if len(batches) == 2:
                second.set()
                while not go.is_set() and not self._first_fill_stop.is_set():
                    time.sleep(0.01)
        read(self, reader, reads)

    monkeypatch.setattr(GlobalExpertSlotPool, "_read_experts", one_batch)
    return batches, second, go


def test_a_step_after_the_fill_has_the_first_experts(parts):
    pool_with, step = parts
    pool, views = pool_with([[0, 1, 2], [3, 4, 5]])
    pool.finalize_allocation()
    finish(pool)
    step(views, 0, [[0, 1], [2, 0], [1, 2]])
    step(views, 1, [[3, 4], [5, 3], [4, 5]])
    assert [v.misses for v in views] == [0, 0]
    assert [v.slots_filled_from_disk for v in views] == [3, 3]
    step(views, 0, [[0, 7], [8, 2]])  # the pool's own reader works after the fill's is gone
    assert views[0].misses == 2


def test_a_step_ends_the_fill_and_reads_its_own_experts(parts, held):
    pool_with, step = parts
    batches, second, _ = held
    pool, views = pool_with([[0, 1, 2, 3], [4, 5, 6, 7]])
    pool.finalize_allocation()
    assert second.wait(30)
    step(views, 1, [[8, 9], [4, 10]])
    assert pool._first_fill is None and len(batches) == 2
    # Each layer has its best two, and the step's experts took slots of the unread ones.
    assert views[0].resident_experts() == {0, 1}
    assert views[1].resident_experts() == {4, 5, 8, 9, 10}
    assert views[1].misses == 3
    assert len(pool._free_slots) == SLOTS - 7
    step(views, 0, [[0, 1], [2, 3]])
    assert views[0].misses == 2


def test_a_fill_that_the_start_paused_goes_on_after_it(parts, held):
    pool_with, step = parts
    _, second, go = held
    pool, views = pool_with([[0, 1, 2], [4, 5, 6]])
    pool.finalize_allocation()
    assert second.wait(30)
    step(views, 0, [[0, 8], [1, 0]])
    go.set()
    assert pool.starting
    pool.resume_first_fill()
    assert not pool.starting
    finish(pool)
    assert views[0].resident_experts() == {0, 1, 2, 8}
    assert views[1].resident_experts() == {4, 5, 6}
    misses = [v.misses for v in views]
    step(views, 0, [[0, 1], [2, 8]])
    step(views, 1, [[4, 5], [6, 4]])
    assert [v.misses for v in views] == misses


def test_the_end_of_the_start_leaves_a_running_fill_alone(parts, held):
    pool_with, _ = parts
    _, second, go = held
    pool, views = pool_with([[0, 1, 2], [4, 5, 6]])
    pool.finalize_allocation()
    assert second.wait(30)
    fill = pool._first_fill
    pool.resume_first_fill()
    assert pool._first_fill is fill and not pool.starting
    go.set()
    finish(pool)
    assert [v.resident_experts() for v in views] == [{0, 1, 2}, {4, 5, 6}]


def test_the_slots_are_those_of_reading_layer_by_layer(parts):
    pool_with, step = parts
    first = [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]  # two more than there are slots
    pool, views = pool_with(first)
    pool.finalize_allocation()
    finish(pool)

    one_by_one, its_views = pool_with([[], []])
    one_by_one.finalize_allocation()
    for view, experts in zip(its_views, first):
        view.preload_experts_from_disk(experts)
    assert owners(pool) == owners(one_by_one)
    np.testing.assert_array_equal(pool.slot_score, one_by_one.slot_score)
    for role in ("w13", "w2"):
        for mine, theirs in zip(pool._slot_writes[role], one_by_one._slot_writes[role]):
            assert torch.equal(mine, theirs)


def test_a_failed_read_stops_every_step(parts, monkeypatch):
    pool_with, step = parts
    pool, views = pool_with([[0, 1, 2], [3, 4, 5]])

    def broken(self, reader, reads):
        raise OSError("the drive is gone")

    monkeypatch.setattr(GlobalExpertSlotPool, "_read_experts", broken)
    pool.finalize_allocation()
    pool._first_fill.join()
    for _ in range(2):
        with pytest.raises(RuntimeError, match="first experts"):
            step(views, 0, [[0, 1]])
