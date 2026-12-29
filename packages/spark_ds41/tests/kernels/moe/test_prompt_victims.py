# SPDX-License-Identifier: Apache-2.0
"""What a prompt step evicts: experts that neither the layers to come nor the answer will miss."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from spark_ds41.expert_slots import cache
from spark_ds41.expert_slots.cache import GlobalExpertSlotPool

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


def victims(pool, count, layer, protected=()):
    return {divmod(s, HELD) for s in pool._next_use_victims(count, protected, layer)}


def test_what_the_layers_to_come_use_stays(pool):
    """Layers 0 and 1 have run and used 0..3. The layers to come most probably will."""
    start(pool, [2000])
    for layer in (0, 1):
        pool.count_prompt_rows(layer, np.tile([0, 1, 2, 3], (2000, 1)))
    pool.count_prompt_rows(2, np.tile([0, 1, 2, 3], (2000, 1)))
    unused = {(layer, e) for layer in range(LAYERS) for e in range(4, HELD)}
    assert victims(pool, 16, 2) == unused


def test_a_layer_that_has_run_gives_what_the_prompt_hardly_used(pool):
    """Of layer 0 expert 1 ran in one of 2,000 rows: it goes before 0..3 of the layer to come,
    which used to be the first to go."""
    start(pool, [2000])
    ids = np.zeros((2000, 1), dtype=np.int64)
    ids[5] = 1
    pool.count_prompt_rows(0, ids)
    pool.slot_probationary[:] = pool.slot_owner_expert > 3
    gone = victims(pool, 16 + 3, 1)
    assert {(0, 1), (0, 2), (0, 3)} <= gone and (0, 0) not in gone
    assert not {(layer, e) for layer in (1, 2, 3) for e in range(4)} & gone


def test_a_short_prompt_keeps_what_its_answer_will_use(pool):
    """Twenty rows: each expert they ran is likely in the answer, and a layer to come may not use
    one that a hundredth of the prompts' rows run."""
    pool._prompt_rate[:, 4:HELD] = 0.01
    start(pool, [20])
    pool.count_prompt_rows(0, np.arange(20).reshape(-1, 1) % HELD)
    pool.count_prompt_rows(1, np.arange(20).reshape(-1, 1) % 4)
    assert victims(pool, 12, 1) == {(layer, e) for layer in (1, 2, 3) for e in range(4, HELD)}


def test_the_running_layer_and_the_least_number_of_a_layer_stay(pool):
    start(pool, [100])
    pool.count_prompt_rows(1, np.full((100, 1), 6))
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
    pool.count_prompt_rows(0, np.zeros((100, 1), dtype=np.int64))
    used, coming = pool._prompt_order(np.array([5, HELD * 2 + 6]), 1)
    per_use = cache.NEED_PER_USE_ANSWERING if answering else cache.NEED_PER_USE
    assert used == pytest.approx(1 - np.exp(-8 * per_use), abs=1e-6)
    assert coming == pytest.approx(1 - np.exp(-0.4), abs=1e-6)
    assert (used > coming) == answering


def test_the_latest_step_of_running_answers_stays(pool):
    """A prompt runs in parts with a step of the answers between them. What that step used goes
    after everything but the running layer's experts, though the answers used it only once and
    the prompt has run its layer; the step before it no longer counts."""

    def answers_step(experts):
        pool.start_answers()
        for layer in range(LAYERS):
            pool.slot_last_call[layer * HELD + np.array(experts)] = pool.step_tick()

    def prompt_layer(layer):
        pool.prompt_tick = pool.step_tick(is_prefill=True)
        pool.slot_last_call[layer * HELD + np.arange(4)] = pool.prompt_tick
        pool.count_prompt_rows(layer, np.tile([0, 1, 2, 3], (2000, 1)))

    def held():
        return {tuple(x) for x in np.argwhere(pool._answers_used).tolist()}

    answers_step([5])
    answers_step([0, 6])
    start(pool, [2000], answering=True)
    of_step = {(layer, e) for layer in range(LAYERS) for e in (0, 6)}
    assert held() == of_step
    prompt_layer(0)
    pool.count_prompt_rows(1, np.tile([0, 1, 2, 3], (2000, 1)))
    everything = {(layer, e) for layer in range(LAYERS) for e in range(HELD)}
    assert victims(pool, 32 - 8 - 3, 1) == everything - of_step - {(1, 1), (1, 2), (1, 3)}
    start(pool, [2000], answering=True)  # no step of the answers since: theirs is the same
    assert held() == of_step
    answers_step([7])
    start(pool, [2000], answering=True)
    assert held() == {(layer, 7) for layer in range(LAYERS)}
    start(pool, [2000], answering=False)
    assert not held()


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
    pool.count_prompt_rows(0, ids)
    np.testing.assert_allclose(pool._prompt_need[0, [5, 6, 7]], [1, 1, 0], atol=1e-6)
    # The prompts' rate goes by the rows of the step.
    np.testing.assert_allclose(pool._prompt_rate[0, [5, 6]] * 8, [10 / 1010, 1000 / 1010], atol=1e-6)
    pool.count_prompt_rows(2, ids[:138])
    np.testing.assert_allclose(pool._prompt_need[2, [5, 6, 7]], [1, 1, 0], atol=1e-6)
    pool.count_prompt_rows(3, ids[:100])  # other rows than announced
    assert pool._prompt_need[3, 5] == pytest.approx(1 - np.exp(-cache.ANSWER_ROWS * 0.1))


def test_a_paused_step_remembers_the_layers_that_have_run(pool):
    start(pool, [2000])
    pool.count_prompt_rows(0, np.full((2000, 1), 5))
    need = pool._prompt_need.copy()
    pool.start_answers()
    assert not pool.runs_prompt
    start(pool, [2000])
    assert pool.runs_prompt
    np.testing.assert_array_equal(pool._prompt_need, need)
    start(pool, [2000], step="b")
    assert not np.array_equal(pool._prompt_need, need)


def test_the_rate_follows_the_prompts(pool):
    start(pool, [50])
    for _ in range(40):
        pool.count_prompt_rows(0, np.tile([8, 9, -1], (50, 1)))
    np.testing.assert_allclose(pool._prompt_rate[0, [0, 8, 9]], [0, 1, 1], atol=0.01)


def test_the_model_names_the_rows_of_a_prompt_step(monkeypatch):
    from spark_ds41.model.model_state import DeepseekV41ModelState

    calls, answers = [], []
    pool = SimpleNamespace(
        pause_first_fill=lambda: None, memory_slots=0,
        set_step_requests=lambda *a: None,
        start_prompt=lambda *a, answering: calls.append((*a, answering)),
        start_answers=lambda: answers.append(1),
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
    assert len(calls) == len(answers) == 1
    # Two prompts together are not answers. A third request, between two of its steps, is.
    batch.num_computed_prefill_tokens_np[:] = 0
    state._prepare_slot_memory(batch)
    state.__dict__["_live_requests"].add("c")
    state._prepare_slot_memory(batch)
    assert [call[-1] for call in calls] == [True, False, True]
