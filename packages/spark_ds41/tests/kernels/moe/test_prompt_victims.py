# SPDX-License-Identifier: Apache-2.0
"""What a prompt step evicts: experts that neither the layers to come nor the answer will miss."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spark_ds41.expert_slots import cache
from spark_ds41.expert_slots.cache import (
    ExpertPackMeta,
    GlobalExpertSlotPool,
    pack_layer_experts,
)
from tests.kernels.moe.test_deepseek_v41_expert_slots import _make_random_weights

LAYERS, HELD, EXPERTS = 4, 8, 32


@pytest.fixture
def pool() -> GlobalExpertSlotPool:
    """Slot ``s`` holds expert ``s % HELD`` of layer ``s // HELD``. Every row of the prompts so far
    ran the experts 0..3."""
    slots = LAYERS * HELD
    pool = GlobalExpertSlotPool(
        SimpleNamespace(num_experts=EXPERTS), total_slots=slots, device="cpu",
        allocate_on_init=False, defer_allocation=True,
    )
    pool.slot_ready_np = np.ones(slots, dtype=np.uint8)
    pool._free_slots = []
    pool._n_target_views = LAYERS
    pool.slot_owner_layer[:] = np.arange(slots) // HELD
    pool.slot_owner_expert[:] = np.arange(slots) % HELD
    pool.layer_slot_count[:LAYERS] = HELD
    pool._prompt_rate[:] = 0.0
    pool._prompt_rate[:, :4] = 1.0
    return pool


def start(pool, rows, step="a", later=LAYERS, later_rows=None, answering=False):
    rows = np.array(rows)
    later_rows = rows if later_rows is None else np.array(later_rows)
    pool.start_prompt(step, rows, later, later_rows, answering=answering)


def count(pool, layer, ids):
    pool.count_prompt_rows(layer, ids, np.bincount(ids[ids >= 0], minlength=EXPERTS))


def victims(pool, count, layer, protected=()):
    return {divmod(s, HELD) for s in pool._next_use_victims(count, protected, layer)}


def test_what_the_layers_to_come_use_stays(pool):
    """Layers 0 and 1 have run and used 0..3. The layers to come most probably will."""
    start(pool, [2000])
    for layer in (0, 1):
        count(pool, layer, np.tile([0, 1, 2, 3], (2000, 1)))
    count(pool, 2, np.tile([0, 1, 2, 3], (2000, 1)))
    unused = {(layer, e) for layer in range(LAYERS) for e in range(4, HELD)}
    assert victims(pool, 16, 2) == unused


def test_a_layer_that_has_run_gives_what_the_prompt_hardly_used(pool):
    """Of layer 0 expert 1 ran in one of 2,000 rows: it goes before 0..3 of the layer to come,
    which used to be the first to go."""
    start(pool, [2000])
    ids = np.zeros((2000, 1), dtype=np.int64)
    ids[5] = 1
    count(pool, 0, ids)
    pool.slot_probationary[:] = pool.slot_owner_expert > 3
    gone = victims(pool, 16 + 3, 1)
    assert {(0, 1), (0, 2), (0, 3)} <= gone and (0, 0) not in gone
    assert not {(layer, e) for layer in (1, 2, 3) for e in range(4)} & gone


def test_a_short_prompt_keeps_what_its_answer_will_use(pool):
    """Twenty rows: each expert they ran is likely in the answer, and a layer to come may not use
    one that a hundredth of the prompts' rows run."""
    pool._prompt_rate[:, 4:HELD] = 0.01
    start(pool, [20])
    count(pool, 0, np.arange(20).reshape(-1, 1) % HELD)
    count(pool, 1, np.arange(20).reshape(-1, 1) % 4)
    assert victims(pool, 12, 1) == {(layer, e) for layer in (1, 2, 3) for e in range(4, HELD)}


def test_the_running_layer_and_the_least_number_of_a_layer_stay(pool):
    start(pool, [100])
    count(pool, 1, np.full((100, 1), 6))
    pool.layer_min_floor[3] = HELD
    pool.slot_score[HELD * 2 + 5] = 30.0
    gone = victims(pool, 14, 1)
    assert (1, 6) not in gone and not any(layer == 3 for layer, _ in gone)


@pytest.mark.parametrize("answering", [False, True])
def test_answers_that_run_beside_the_prompt_keep_their_experts(pool, answering):
    """Expert 5 of layer 0 has 8 uses in decode, and the prompt does not use it. An expert of a
    layer to come runs in this step with a chance of 0.33."""
    pool._prompt_rate[2, 6] = 0.004
    pool.slot_score[5] = 8.0
    start(pool, [100], answering=answering)
    count(pool, 0, np.zeros((100, 1), dtype=np.int64))
    used, coming = pool._prompt_order(np.array([5, HELD * 2 + 6]), 1)
    per_use = cache.NEED_PER_USE_ANSWERING if answering else cache.NEED_PER_USE
    assert used == pytest.approx(1 - np.exp(-8 * per_use), abs=1e-6)
    assert coming == pytest.approx(1 - np.exp(-0.4), abs=1e-6)
    assert (used > coming) == answering


def test_free_then_probationary_slots_go_first_and_the_drafter_keeps_its_own(pool):
    start(pool, [100])
    pool.slot_owner_layer[[3, 9]] = [-1, LAYERS]
    pool.slot_probationary[20] = True
    assert pool._next_use_victims(1, [], 0) == [3]
    assert set(pool._next_use_victims(2, [], 0)) == {3, 20}
    assert 9 not in pool._next_use_victims(LAYERS * HELD - 1, [], 0)
    assert 3 not in pool._next_use_victims(1, [3], 0)


def test_each_request_counts_by_its_own_rows(pool):
    """A short prompt beside a long one, and the last rows of both in the later layers."""
    start(pool, [10, 1000], later=2, later_rows=[10, 128])
    ids = np.concatenate([np.full((10, 1), 5), np.full((1000, 1), 6)])
    count(pool, 0, ids)
    half = 1 - np.exp(-cache.ANSWER_ROWS_FEW_SLOTS * 0.5)
    np.testing.assert_allclose(pool._prompt_need[0, [5, 6, 7]], [half, half, 0], atol=1e-6)
    # The prompts' rate goes by the rows of the step.
    np.testing.assert_allclose(pool._prompt_rate[0, [5, 6]] * 8, [10 / 1010, 1000 / 1010], atol=1e-6)
    count(pool, 2, ids[:138])
    np.testing.assert_allclose(pool._prompt_need[2, [5, 6, 7]], [half, half, 0], atol=1e-6)
    count(pool, 3, ids[:100])  # other rows than announced
    assert pool._prompt_need[3, 5] == pytest.approx(1 - np.exp(-cache.ANSWER_ROWS_FEW_SLOTS * 0.1))


def test_the_look_ahead_is_short_only_if_the_slots_hold_less_than_half_of_the_experts(pool):
    """32 slots hold a quarter of the 128 experts of the four layers, and half of those of two."""
    assert cache.ANSWER_ROWS_FEW_SLOTS < cache.ANSWER_ROWS
    for layers, rows in ((LAYERS, cache.ANSWER_ROWS_FEW_SLOTS), (LAYERS // 2, cache.ANSWER_ROWS)):
        pool._n_target_views = layers
        start(pool, [100], step=layers)
        count(pool, 0, np.arange(100).reshape(-1, 1) // 5)
        assert pool._prompt_need[0, 5] == pytest.approx(1 - np.exp(-rows * 0.05))


def test_a_paused_step_remembers_the_layers_that_have_run(pool):
    start(pool, [2000])
    count(pool, 0, np.full((2000, 1), 5))
    need = pool._prompt_need.copy()
    pool.runs_prompt = False  # a step of running answers
    start(pool, [2000])
    assert pool.runs_prompt
    np.testing.assert_array_equal(pool._prompt_need, need)
    start(pool, [2000], step="b")
    assert not np.array_equal(pool._prompt_need, need)


def test_the_rate_follows_the_prompts(pool):
    start(pool, [50])
    for _ in range(40):
        count(pool, 0, np.tile([8, 9, -1], (50, 1)))
    np.testing.assert_allclose(pool._prompt_rate[0, [0, 8, 9]], [0, 1, 1], atol=0.01)


def test_the_model_names_the_rows_of_a_prompt_step(monkeypatch):
    from spark_ds41.model.model_state import DeepseekV41ModelState

    calls = []
    pool = SimpleNamespace(
        pause_first_fill=lambda: None, memory_slots=0, copied=None,
        set_step_requests=lambda *a: None, watch_prompt_cache=lambda rows, prompt: None,
        start_prompt=lambda *a, answering: calls.append((*a, answering)),
    )
    monkeypatch.setattr(GlobalExpertSlotPool, "_active_pool", pool)
    state = object.__new__(DeepseekV41ModelState)
    state.__dict__["_live_requests"] = {"a", "b"}
    state.__dict__["ced_models"] = (SimpleNamespace(ced_decoder_start=20),)
    monkeypatch.setattr(
        DeepseekV41ModelState, "_ced_rows", lambda self, batch: ([False] * 2, [0] * 2, [128, 128])
    )
    batch = SimpleNamespace(
        num_reqs=2, req_ids=["a", "b"], num_scheduled_tokens=np.array([900, 3]),
        query_start_loc_np=np.array([0, 900, 903]),
        num_computed_prefill_tokens_np=np.array([0, 50]), prefill_len_np=np.array([900, 50]),
    )
    state._prepare_slot_memory(batch)
    ((step, rows, later, later_rows, answering),) = calls
    assert step == (("a", "b"), (0, 50)) and later == 20
    assert rows.tolist() == [900, 3] and later_rows.tolist() == [128, 3] and answering
    batch.num_computed_prefill_tokens_np[0] = 900
    state._prepare_slot_memory(batch)
    assert len(calls) == 1 and not pool.runs_prompt
    # Two prompts together are not answers. A third request, between two of its steps, is.
    batch.num_computed_prefill_tokens_np[:] = 0
    state._prepare_slot_memory(batch)
    state.__dict__["_live_requests"].add("c")
    state._prepare_slot_memory(batch)
    assert [call[-1] for call in calls] == [True, False, True]


@pytest.mark.parametrize("planned", [False, True], ids=["one-chunk", "long-prompt"])
@pytest.mark.parametrize("padded", [False, True], ids=["full", "padded"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_a_prompt_step_counts_its_routes_once_for_all_who_ask(
    tmp_path: Path, monkeypatch, planned: bool, padded: bool
):
    """A prompt's steps as the model runs them, through ``view.run`` with half as many slots as
    experts. One count of the routes serves the experts to read, the choice of victims and the
    next chunk, and the output has the bits of a layer that holds all its experts.

    The tests above call ``count_prompt_rows`` themselves and so do not see what ``run`` gives it.
    """
    from spark_ds41.tilelang import linear, moe

    rows, topk, hidden, inter, slots = 1024, 4, 256, 128, LAYERS * EXPERTS // 2
    # A layer of a long prompt that misses any expert starts with those it has.
    monkeypatch.setattr(cache, "SPLIT_MIN_ROWS", rows)
    monkeypatch.setattr(cache, "WAIT_FOR_EXPERTS", 0)
    ref_plan = moe.MoeExpertsV41Plan(EXPERTS, topk, hidden, inter, narrow_codes=False, slot_map=False)
    plan = moe.MoeExpertsV41Plan(
        EXPERTS, topk, hidden, inter, num_slots=slots, narrow_codes=False, slot_map=True
    )
    ref_plan.declare_kernels()
    plan.declare_kernels()
    meta = ExpertPackMeta.from_plan(plan)
    refs, packs = [], []
    for layer in range(LAYERS):
        raw = _make_random_weights(EXPERTS, hidden, inter, seed=9500 + layer)
        refs.append(ref_plan.prepare_weights(*raw))
        packs.append(
            pack_layer_experts(tmp_path / f"l{layer}.bin", meta, *plan.prepare_weights(*raw))
        )
    x = linear.cast_mxfp8(torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda"))
    weights = torch.softmax(torch.randn(rows, topk, device="cuda"), dim=-1)
    shared = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")

    running, asked = [-1], []
    prompt_order = GlobalExpertSlotPool._prompt_order

    def watched(self, cand, layer):
        asked.append((running[0], layer))
        return prompt_order(self, cand, layer)

    monkeypatch.setattr(GlobalExpertSlotPool, "_prompt_order", watched)
    rng = np.random.default_rng(12)
    likely = [rng.permutation(1.0 / np.arange(1, EXPERTS + 1)) for _ in range(LAYERS)]
    pool = GlobalExpertSlotPool(meta, total_slots=slots, prefill_protect_rows=8)
    try:
        views = [pool.register_layer(meta=meta, pack_path=pack) for pack in packs]
        pool.finalize_allocation()
        run = LAYERS - 1 if planned else LAYERS
        chunk_use = np.zeros((LAYERS, EXPERTS))
        for chunk in range(4):
            pool.start_prompt(chunk, np.array([rows]), LAYERS, np.array([rows]), answering=False)
            pool.plan_prefill("a", run if planned else 0, 8192, alone=True)
            assert (pool.prefill_layers > 0) == planned
            for layer in range(run):
                gumbel = rng.gumbel(size=(rows, EXPERTS)) + np.log(likely[layer])
                ids = np.argsort(-gumbel, axis=1)[:, :topk].astype(np.int32)
                if padded:
                    ids[-100:] = -1
                routed = torch.from_numpy(ids).cuda()
                got, want = (
                    torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda") for _ in "ab"
                )
                running[0] = layer
                views[layer].run(plan, x, routed, weights, got, shared=shared)
                ref_plan.run(x, routed, weights, refs[layer], want, shared=shared)
                torch.cuda.synchronize()
                assert torch.equal(got, want), (chunk, layer)
                uses = np.array([(ids == e).sum() for e in range(EXPERTS)])
                np.testing.assert_allclose(
                    pool._prompt_need[layer], 1 - np.exp(-cache.ANSWER_ROWS * uses / rows), atol=1e-6
                )
                chunk_use[layer] = (chunk_use[layer] + uses) / 2
                np.testing.assert_allclose(pool.prefill_use[layer], chunk_use[layer], rtol=1e-5)
        assert sum(view.misses for view in views) + pool.ahead_reads > slots  # some had to go
        # With a plan the next chunk decides who goes, without one the layer that runs.
        assert bool(asked) != planned
        assert all(ran == named for ran, named in asked)
    finally:
        pool.close()
