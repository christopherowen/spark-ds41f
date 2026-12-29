# SPDX-License-Identifier: Apache-2.0
"""Experts named for the steps to come, read while nothing else waits for the drive."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spark_ds41.expert_slots import cache as slot_cache
from spark_ds41.expert_slots.cache import (
    ExpertPackMeta,
    GlobalExpertSlotPool,
    MostUsedExperts,
    pack_layer_experts,
)
from spark_ds41.tilelang import linear
from spark_ds41.tilelang.moe import MoeExpertsV41Plan

from .test_expert_pool_fast_decode import _make_random_weights

LAYERS, EXPERTS = 4, 64


def _pool(held: int = 40):
    """A pool of numpy arrays whose layers note what they are asked to read. The first
    ``held`` experts of each layer are in memory, slot = layer * held + expert."""
    pool = object.__new__(GlobalExpertSlotPool)
    pool._mod = pool._reader = pool.namer = None
    pool._n_target_views, pool.bg_inflight_map = LAYERS, {}
    pool._names, pool._named = slot_cache.collections.deque(), set()
    pool._names_step, pool.decode_steps, pool._layer_tick = -1, 0, 0
    pool._names_keep = np.zeros(LAYERS * held, dtype=np.bool_)
    pool.prompt_use = np.zeros((LAYERS, EXPERTS), dtype=np.float32)
    pool.prompt_shares = lambda layer: pool.prompt_use[layer]
    pool._names_landed, pool.names_read, pool.names_used = {}, 0, 0
    pool.pair_gain = np.ones((LAYERS, EXPERTS), dtype=np.float32)
    pool.slot_owner_layer = np.repeat(np.arange(LAYERS, dtype=np.int32), held)
    pool.slot_last_call = np.zeros(LAYERS * held, dtype=np.int64)
    pool.asked, pool.kept = [], []

    def view(layer):
        slots = np.full(EXPERTS, -1, dtype=np.int32)
        slots[:held] = layer * held + np.arange(held)

        def prefetch_async(experts, *, protected_slots, demand_nowait, **_):
            assert demand_nowait and len(experts) == 1
            pool.bg_inflight_map[layer, experts[0]] = len(pool.asked)
            pool.asked.append((layer, experts[0]))
            pool.kept.append(protected_slots)
            return 1

        scores = np.zeros(EXPERTS, dtype=np.float32)
        return SimpleNamespace(
            view_id=layer,
            expert_to_slot_np=slots,
            expert_scores=scores,
            prefetch_async=prefetch_async,
        )

    pool.views = [view(layer) for layer in range(LAYERS)]
    return pool


def _offer(pool, names):
    layers, experts, chances = zip(*names)
    pool.offer_names(
        np.array(layers, dtype=np.int32),
        np.array(experts, dtype=np.int32),
        np.array(chances, dtype=np.float32),
    )


def test_the_likeliest_names_go_first_and_only_a_few_wait():
    pool = _pool()
    _offer(pool, [(3, 50, 0.1), (2, 51, 0.4), (1, 3, 0.9), (1, 52, 0.3), (0, 53, 0.2)])
    pool.read_names(1, 10)  # expert 3 is there; layers 0 and 1 have run, or do now
    assert pool.asked == [(2, 51), (3, 50)]
    assert not pool._names

    pool = _pool()
    _offer(pool, [(3, 41 + i, 0.5 - i / 100) for i in range(20)])
    pool.read_names(1, 10)
    assert pool.asked == [(3, 41 + i) for i in range(slot_cache.NAMES_ASKED)]
    pool.read_names(2, 11)  # none has landed
    assert len(pool.asked) == slot_cache.NAMES_ASKED
    del pool.bg_inflight_map[3, 41]
    pool.read_names(2, 12)
    assert pool.asked[-1] == (3, 41 + slot_cache.NAMES_ASKED)
    assert len(pool.asked) == slot_cache.NAMES_ASKED + 1


def test_a_new_offer_replaces_the_names_not_asked_for():
    pool = _pool()
    _offer(pool, [(2, 41, 0.9), (2, 42, 0.8), (2, 43, 0.7), (2, 44, 0.6)])
    pool.read_names(0)  # when the drafter starts: more, the wait is longer
    assert len(pool.asked) == 4
    pool.bg_inflight_map.clear()
    _offer(pool, [(3, 45 + i, 0.5) for i in range(12)])
    _offer(pool, [(3, 60, 0.5)])
    pool.read_names(0, 20)
    assert pool.asked[4:] == [(3, 60)]


def test_the_slots_that_kernels_may_still_read_are_kept():
    """The layer before may still run when the next one waits for its routes, also across
    the drafter, whose own calls count too."""
    pool = _pool()
    drafters = np.flatnonzero(pool.slot_owner_layer == 3)[:5]
    pool.slot_owner_layer[drafters] = LAYERS  # a drafter's layer
    pool.slot_last_call[[7, 8]] = 30  # layer 3 ran at 30
    pool.slot_last_call[[9]] = 29
    pool._layer_tick = 30
    _offer(pool, [(2, 50, 0.5)])
    pool.read_names(0)
    assert pool._layer_tick == 30
    _offer(pool, [(2, 51, 0.5)])
    pool.slot_last_call[11] = 33  # the drafter's calls 31 to 33 used it
    pool.read_names(0, 34)
    assert pool._layer_tick == 34
    np.testing.assert_array_equal(pool.kept[0], sorted([7, 8, *drafters]))
    np.testing.assert_array_equal(pool.kept[1], sorted([7, 8, 11, *drafters]))


def test_an_expert_that_prompts_use_often_keeps_its_slot():
    pool = _pool()
    pool._layer_tick = 30
    pool.prompt_use[1, [2, 3, 45]] = [0.5, 0.1, 0.9]  # 45 is not in memory
    for names in ([(2, 50, 0.5)], [(2, 51, 0.5)]):
        _offer(pool, names)
        pool.read_names(0)
        assert pool.kept[-1].tolist() == [42]
        pool.views[1].expert_to_slot_np[2] = -1  # seen at the next step
    pool.decode_steps += 1
    _offer(pool, [(2, 52, 0.5)])
    pool.read_names(0)
    assert pool.kept[-1].tolist() == []


def test_the_namer_is_asked_once_a_step():
    pool, asked = _pool(), []

    def names(of):
        asked.append(of)
        return np.array([2]), np.array([40 + len(asked)]), np.array([0.5])

    pool.namer = SimpleNamespace(names=names)
    pool.read_names(0)
    pool.read_names(0, 10)
    assert len(asked) == 1
    for layer in range(1, LAYERS):
        pool.read_names(layer, 10 + layer)
    assert len(asked) == 1
    pool.decode_steps += 1
    pool.read_names(0, 20)  # no drafter ran: the step's first layer asks
    assert len(asked) == 2 and pool.asked == [(2, 41), (2, 42)]


def test_a_named_expert_counts_as_used_once():
    pool = _pool()
    pool._names_landed = {(1, 0): 20, (1, 1): 20, (1, 50): 20}  # used, not yet, gone
    pool.slot_last_call[[40, 41]] = 25, 20
    for _ in range(2):
        pool._count_used_names()
        assert pool.names_used == 1 and list(pool._names_landed) == [(1, 1)]


def test_named_are_the_most_used_that_are_worth_more_than_what_goes():
    pool = _pool()
    for layer, view in enumerate(pool.views):
        view.expert_scores[:] = 5.0
        view.expert_scores[40:] = 0.5
    pool.views[2].expert_scores[45] = 9.0
    pool.views[1].expert_scores[50] = 4.0
    pool.pair_gain[1, 50] = 3.0  # used together with the last step's
    pool.views[3].expert_scores[[0, 1, 2]] = [1.0, 6.0, 2.0]  # what would go: 0, then 2
    layers, experts, chances = MostUsedExperts().names(pool)
    assert list(zip(layers.tolist(), experts.tolist())) == [(1, 50), (2, 45)]
    assert (np.diff(chances) < 0).all() and 0 < chances[-1] < chances[0] < 0.5
    pool.views[3].expert_scores[2] = 9.5
    layers, _, _ = MostUsedExperts().names(pool)
    assert layers.tolist() == [1, 2]  # against 5.0 now
    for view in pool.views:
        view.expert_scores[:40] = 50.0
    assert len(MostUsedExperts().names(pool)[0]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.usefixtures("slot_memory")
def test_a_named_expert_is_there_when_its_layer_runs(tmp_path: Path):
    """What a layer computes is the same with a named expert, which costs it no miss. A name
    that nothing used has not gained in the choice of the victims."""
    hidden, intermediate, topk = 256, 128, 2
    weights = [_make_random_weights(12, hidden, intermediate, seed=7000 + i) for i in range(2)]
    plan = dict(swiglu_limit=7.0, out_dtype=torch.bfloat16)
    ref_plan = MoeExpertsV41Plan(12, topk, hidden, intermediate, **plan)
    pool_plan = MoeExpertsV41Plan(
        12, topk, hidden, intermediate, num_slots=12, narrow_codes=False, slot_map=True, **plan
    )
    ref_plan.declare_kernels()
    pool_plan.declare_kernels()
    meta = ExpertPackMeta.from_plan(pool_plan)
    packs = [
        pack_layer_experts(tmp_path / f"{i}.bin", meta, *pool_plan.prepare_weights(*w))
        for i, w in enumerate(weights)
    ]
    pool = GlobalExpertSlotPool(meta, total_slots=12, prefill_protect_rows=8, pair_eviction=True)
    try:
        views = [pool.register_layer(meta=meta, pack_path=pack) for pack in packs]
        for view in views:
            view.preload_experts_from_disk(range(6))
        pool.namer = None
        x = linear.cast_mxfp8(torch.randn(2, hidden, dtype=torch.bfloat16, device="cuda"))
        share = torch.full((2, topk), 0.5, device="cuda")

        def run(layer, routes):
            ids = torch.tensor(routes, dtype=torch.int32, device="cuda")
            got, ref = (torch.empty(2, hidden, dtype=torch.bfloat16, device="cuda") for _ in "ab")
            views[layer].run(pool_plan, x, ids, share, got)
            ref_plan.run(x, ids, share, ref_plan.prepare_weights(*weights[layer]), ref)
            torch.cuda.synchronize()
            assert torch.equal(got, ref)

        run(0, [[0, 1], [2, 3]])
        run(1, [[0, 1], [2, 3]])
        _offer(pool, [(1, 9, 0.6), (1, 10, 0.5), (0, 11, 0.4)])
        run(0, [[0, 1], [2, 3]])
        for _ in range(1000):
            if pool.names_read == 3:
                break
            pool.poll_completed_bg()
        assert pool.names_read == 3 and not pool.bg_inflight_map
        assert views[1].expert_scores[9] == views[1].expert_scores[10] == views[0].expert_scores[11]
        misses = views[1].misses
        run(1, [[9, 10], [10, 0]])
        assert views[1].misses == misses
        pool._count_used_names()
        assert pool.names_used == 2 and list(pool._names_landed) == [(0, 11)]

        # One is wanted before it has landed, one is dropped before it has.
        _offer(pool, [(1, 7, 0.6), (1, 8, 0.5)])
        pool.read_names(0)
        run(0, [[0, 1], [2, 3]])
        run(1, [[7, 0], [0, 7]])
        _offer(pool, [(1, 6, 0.6)])
        pool.read_names(0)
        pool.drop_names()
        assert not pool._names and not pool._named
        for _ in range(3):
            run(0, [[0, 1], [11, 5]])
            run(1, [[6, 1], [2, 3]])
            run(1, [[4, 5], [9, 10]])
    finally:
        pool.close()
