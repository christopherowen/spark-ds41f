# SPDX-License-Identifier: Apache-2.0
"""While no request is left, the experts that a short question likely needs are read."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spark_ds41.expert_slots import cache
from spark_ds41.expert_slots.cache import GlobalExpertSlotPool
from tests.kernels.moe.test_expert_first_fill import SLOTS, parts  # noqa: F401 - a fixture

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

PROMPT = [[0, 1], [2, 0], [1, 2]]  # what every prompt here uses, in both layers
ANSWER = [[5, 6], [7, 8], [9, 10], [11, 5]]  # pushes that out of the eight slots


@pytest.fixture
def chat(parts):  # noqa: F811
    """A pool after some prompts and an answer."""
    pool_with, step = parts
    pool, views = pool_with([[], []])
    pool.finalize_allocation()
    pool.reads_in_idle_times = True

    def run(layer: int, ids, *, prompt: bool = False) -> None:
        pool.begin_step()
        pool.counts_prompt = prompt
        step(views, layer, ids)

    def prompts(count: int) -> None:
        for _ in range(count):
            run(0, PROMPT, prompt=True)
            run(1, PROMPT, prompt=True)

    def answer() -> None:
        for _ in range(3):
            run(0, ANSWER)
            run(1, ANSWER)
        assert not views[0].resident_experts() & {0, 1, 2}

    return pool, views, run, prompts, answer


def tables(pool: GlobalExpertSlotPool) -> dict[str, list]:
    """Who has which slot, from all sides."""
    return {
        "layer": pool.slot_owner_layer.tolist(),
        "expert": pool.slot_owner_expert.tolist(),
        "count": pool.layer_slot_count[:2].tolist(),
        "slot of": [view.expert_to_slot_np.tolist() for view in pool.views],
        "free": sorted(pool._free_slots),
        "score": pool.slot_score.tolist(),
        "last call": pool.slot_last_call.tolist(),
    }


def check(pool: GlobalExpertSlotPool) -> None:
    """The tables agree with each other, and no slot is lost."""
    t = tables(pool)
    held = {
        slot: (layer, expert)
        for slot, (layer, expert) in enumerate(zip(t["layer"], t["expert"]))
        if layer >= 0
    }
    assert held == {
        slot: (layer, expert)
        for layer, slots in enumerate(t["slot of"])
        for expert, slot in enumerate(slots)
        if slot >= 0
    }
    assert t["count"] == [sum(layer == v for layer, _ in held.values()) for v in range(2)]
    assert sorted([*held, *t["free"]]) == list(range(SLOTS))


def missing(views) -> int:
    """How many of the prompts' experts have no slot. The last answer may leave one or two."""
    count = sum(len({0, 1, 2} - view.resident_experts()) for view in views)
    assert count >= 3
    return count


def wait_for(condition, seconds: float = 20.0) -> None:
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.01)


def test_an_idle_engine_reads_what_a_question_needs(chat):
    pool, views, run, prompts, answer = chat
    prompts(6)
    answer()
    wanted = missing(views)
    pool.read_while_idle()
    pool._first_fill.join(20)
    assert {0, 1, 2} <= views[0].resident_experts() & views[1].resident_experts()
    misses = [v.misses for v in views]
    run(0, PROMPT, prompt=True)
    run(1, PROMPT, prompt=True)
    assert [v.misses for v in views] == misses
    assert pool.idle_reads == wanted, (pool.idle_reads, wanted)
    check(pool)


def test_it_reads_once_in_each_idle_time(chat):
    pool, views, run, prompts, answer = chat
    prompts(6)
    answer()
    wanted = missing(views)
    pool.read_while_idle()
    first = pool._first_fill
    first.join(20)
    pool.read_while_idle()  # another step that ran nothing
    assert pool._first_fill is first
    answer()
    wanted += missing(views)
    pool.read_while_idle()
    assert pool._first_fill is not first
    pool._first_fill.join(20)
    pool.begin_step()
    assert pool.idle_reads == wanted, (pool.idle_reads, wanted)


def test_a_step_ends_the_reads_and_gives_the_other_slots_back(chat, monkeypatch):
    pool, views, run, prompts, answer = chat
    prompts(6)
    answer()
    before = tables(pool)
    monkeypatch.setattr(cache, "IDLE_BATCH", 1)
    read, second = GlobalExpertSlotPool._read_experts, threading.Event()
    slots = []

    def slow(self, reader, reads):
        if threading.current_thread() is not threading.main_thread():
            slots.extend(slot for _, _, slot in reads)
            if len(slots) == 2:
                second.set()
                self._first_fill_stop.wait(20)
        read(self, reader, reads)

    monkeypatch.setattr(GlobalExpertSlotPool, "_read_experts", slow)
    pool.read_while_idle()
    assert second.wait(20)
    pool.begin_step()
    assert pool._first_fill is None and not pool._idle_filling
    assert pool.idle_reads == 2 == len(slots)
    check(pool)
    after = tables(pool)
    for name in ("layer", "expert", "score", "last call"):
        kept = [slot for slot in range(SLOTS) if slot not in slots]
        assert [after[name][s] for s in kept] == [before[name][s] for s in kept]
    run(1, [[3, 4], [0, 9]])  # what it computes is right whatever had been read
    run(0, ANSWER)
    run(0, PROMPT, prompt=True)
    check(pool)


def test_a_step_before_the_first_read_finds_everything_as_it_was(chat, monkeypatch):
    pool, views, run, prompts, answer = chat
    prompts(6)
    answer()
    before = tables(pool)
    opened = GlobalExpertSlotPool._open_reader

    def slow(self):
        self._first_fill_stop.wait(20)
        return opened(self)

    monkeypatch.setattr(GlobalExpertSlotPool, "_open_reader", slow)
    pool.read_while_idle()
    assert tables(pool) != before
    pool.begin_step()
    assert tables(pool) == before and pool.idle_reads == 0
    run(0, ANSWER)


def test_a_failed_read_stops_only_the_idle_reads(chat, monkeypatch):
    pool, views, run, prompts, answer = chat
    prompts(6)
    answer()
    read = GlobalExpertSlotPool._read_experts

    def broken(self, reader, reads):
        if threading.current_thread() is not threading.main_thread():
            raise OSError("the drive had a bad moment")
        read(self, reader, reads)

    monkeypatch.setattr(GlobalExpertSlotPool, "_read_experts", broken)
    pool.read_while_idle()
    pool._first_fill.join(20)
    assert pool._first_fill_error is not None
    pool.begin_step()
    check(pool)
    assert len(pool._free_slots) == cache.IDLE_BATCH  # nobody knows what is in them
    run(0, PROMPT, prompt=True)
    run(1, PROMPT, prompt=True)
    assert not pool.reads_in_idle_times and pool.idle_reads == 0
    pool.read_while_idle()
    assert pool._first_fill is None


def test_the_available_memory_is_watched_while_idle(chat, monkeypatch):
    pool, views, run, prompts, answer = chat
    monkeypatch.setattr(cache, "MEMORY_WATCH_SECONDS", 0.05)
    monkeypatch.setattr(pool, "memory_slots", 1)
    looked = []
    monkeypatch.setattr(pool, "_watch_cache", lambda: looked.append(pool._nothing_runs))
    pool.reads_in_idle_times = False  # it does not depend on the reads
    pool.read_while_idle()
    pool.watch_memory_while_idle()
    wait_for(lambda: len(looked) > 2)  # again and again, not once for each idle time
    pool.begin_step()
    count = len(looked)
    time.sleep(0.5)
    assert len(looked) == count  # never while a step runs
    pool.read_while_idle()
    wait_for(lambda: len(looked) > count)
    assert set(looked) == {True}
    pool.close()
    assert pool._memory_watch is None


def test_few_prompts_tell_nothing(chat):
    pool, views, run, prompts, answer = chat
    prompts(3)
    answer()
    assert pool._plan_idle_reads() == []
    prompts(1)
    answer()
    assert {e for _, e, _ in pool._plan_idle_reads()} == {0, 1, 2}


def test_the_chance_is_of_the_prompts_alone(chat):
    pool, views, run, prompts, answer = chat
    prompts(5)
    answer()
    want = np.zeros(12)
    # Each is in two rows of three, and in every prompt.
    want[:3] = (1 - np.exp(-cache.IDLE_NEXT_ROWS * 2 / 3) + 1) / 2
    np.testing.assert_allclose(pool.question_chances(0), want, atol=1e-4)


def test_reads_under_way_land_first(chat):
    pool, views, run, prompts, answer = chat
    prompts(6)
    answer()
    assert views[0].prefetch_async([3]) == 1
    assert pool.bg_inflight_map
    reads = pool._plan_idle_reads()
    assert not pool.bg_inflight_map and {e for _, e, _ in reads} == {0, 1, 2}


def test_an_expert_that_questions_need_keeps_its_slot(chat):
    pool, views, run, prompts, answer = chat
    prompts(6)
    run(0, ANSWER)
    kept = {(v, e) for v in range(2) for e in views[v].resident_experts() & {0, 1, 2}}
    pool._plan_idle_reads()
    assert kept <= {(v, e) for v in range(2) for e in views[v].resident_experts()}


def test_the_reads_begin_when_the_last_request_has_gone(monkeypatch):
    from spark_ds41.runner import mixin

    calls = []
    pool = SimpleNamespace(
        begin_step=lambda: calls.append("begin"), read_while_idle=lambda: calls.append("idle")
    )
    monkeypatch.setattr(GlobalExpertSlotPool, "get_active_pool", lambda: pool)

    class Runner(mixin.SparkModelRunnerMixin):
        model_state = SimpleNamespace(_live_requests={"a", "b"})

        def execute_model(self, scheduler_output):
            calls.append("model")
            self.model_state._live_requests -= set(scheduler_output.finished)

    def step(tokens, *finished):
        calls.clear()
        Runner().execute_model(
            SimpleNamespace(total_num_scheduled_tokens=tokens, finished=finished)
        )
        return list(calls)

    assert step(5) == ["begin", "model"]
    assert step(0, "a") == ["model"]  # the other one waits for something
    assert step(0, "b") == ["model", "idle"]
