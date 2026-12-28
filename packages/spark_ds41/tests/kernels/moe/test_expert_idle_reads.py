# SPDX-License-Identifier: Apache-2.0
"""While nothing runs, the experts that most prompts use are read back into the slots."""
from __future__ import annotations

import threading
import time

import pytest
import torch

from spark_ds41.expert_slots import cache
from spark_ds41.expert_slots.cache import GlobalExpertSlotPool
from tests.kernels.moe.test_expert_first_fill import SLOTS, parts  # noqa: F401 - a fixture

pytestmark = [
    pytest.mark.usefixtures("slot_memory"),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]

PROMPT = [[0, 1], [2, 0], [1, 2]]  # what every prompt here uses, in both layers
ANSWER = [[5, 6], [7, 8], [9, 10], [11, 5]]  # pushes that out of the eight slots


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(cache, "IDLE_SECONDS", 0.2)


@pytest.fixture
def chat(parts):  # noqa: F811
    """A pool after some prompts and an answer, about to be idle."""
    pool_with, step = parts
    pool, views = pool_with([[], []])
    pool.finalize_allocation()

    def run(layer: int, ids, *, prompt: bool = False) -> None:
        with pool.step():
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


def wait_for(condition, seconds: float = 20.0) -> None:
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.01)


def test_an_idle_engine_reads_what_most_prompts_use(chat, quick):
    pool, views, run, prompts, answer = chat
    prompts(6)
    answer()
    pool.read_while_idle()
    wait_for(lambda: {0, 1, 2} <= views[0].resident_experts() & views[1].resident_experts())
    misses = [v.misses for v in views]
    run(0, PROMPT, prompt=True)
    run(1, PROMPT, prompt=True)
    assert [v.misses for v in views] == misses
    assert pool.idle_reads > 0


def test_it_reads_once_in_each_idle_time(chat, quick, monkeypatch):
    pool, views, run, prompts, answer = chat
    prompts(6)
    answer()
    plans = []
    plan = GlobalExpertSlotPool._plan_idle_reads
    monkeypatch.setattr(
        GlobalExpertSlotPool, "_plan_idle_reads", lambda self: plans.append(1) or plan(self)
    )
    pool.read_while_idle()
    wait_for(lambda: plans)
    time.sleep(1.0)
    assert len(plans) == 1
    run(0, ANSWER)
    wait_for(lambda: len(plans) == 2)


def test_a_request_ends_the_reads(chat, quick, monkeypatch):
    pool, views, run, prompts, answer = chat
    prompts(6)
    answer()
    monkeypatch.setattr(cache, "IDLE_BATCH", 1)
    read, first = GlobalExpertSlotPool._read_experts, threading.Event()

    def slow(self, reader, reads):
        if threading.current_thread() is not threading.main_thread():
            if first.is_set():
                self._first_fill_stop.wait(20)
            first.set()
        read(self, reader, reads)

    monkeypatch.setattr(GlobalExpertSlotPool, "_read_experts", slow)
    pool.read_while_idle()
    assert first.wait(20)
    run(1, [[3, 4], [0, 9]])  # what it asks for is right whatever had been read
    assert pool._first_fill is None and not pool._idle_filling
    assert pool.idle_reads <= 2
    held = [(v, e) for v in range(2) for e in views[v].resident_experts()]
    assert len(held) + len(pool._free_slots) == SLOTS
    run(0, PROMPT, prompt=True)


def test_a_failed_read_stops_only_the_idle_reads(chat, quick, monkeypatch):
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
    wait_for(lambda: pool._first_fill_error is not None)
    run(0, PROMPT, prompt=True)
    run(1, PROMPT, prompt=True)
    assert pool._idle_stop.is_set() and pool.idle_reads == 0


def test_few_prompts_tell_nothing(chat):
    pool, views, run, prompts, answer = chat
    prompts(3)
    answer()
    assert pool._plan_idle_reads() == []
    prompts(1)
    answer()
    assert {e for _, e, _ in pool._plan_idle_reads()} == {0, 1, 2}


def test_reads_in_flight_come_first(chat, quick, monkeypatch):
    """An expert read ahead by the last step of an answer: no step follows to land it, so the
    idle time does, and only then reads its own."""
    pool, views, run, prompts, answer = chat
    prompts(6)
    answer()
    slot = int(views[1].expert_to_slot_np[5])
    assert slot >= 0
    pool._clear_owner(slot)
    pool.slot_ready_np[slot] = 0
    pool.bg_inflight_map[(1, 5)] = slot
    pool.bg_slot_to_key[slot] = (1, 5)
    assert pool._plan_idle_reads() is None
    plans = []
    plan = GlobalExpertSlotPool._plan_idle_reads
    monkeypatch.setattr(
        GlobalExpertSlotPool, "_plan_idle_reads", lambda self: plans.append(1) or plan(self)
    )
    pool.read_while_idle()
    wait_for(lambda: len(plans) >= 2)
    assert pool.bg_inflight_map and not pool._idle_filling
    pool.slot_ready_np[slot] = 1  # the read arrives
    wait_for(lambda: {0, 1, 2} <= views[0].resident_experts() & views[1].resident_experts())
    assert not pool.bg_inflight_map and not pool.bg_slot_to_key


def test_an_expert_that_prompts_use_keeps_its_slot(chat):
    pool, views, run, prompts, answer = chat
    prompts(6)
    run(0, ANSWER)
    kept = {(v, e) for v in range(2) for e in views[v].resident_experts() & {0, 1, 2}}
    pool._plan_idle_reads()
    assert kept <= {(v, e) for v in range(2) for e in views[v].resident_experts()}
