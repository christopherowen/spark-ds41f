# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Waiting prompts run in the order they would finish alone, so a short one goes
first and no long one waits forever."""

from collections import deque
from types import SimpleNamespace

import pytest

from vllm.v1.request import RequestStatus

from spark_ds41.scheduler.mixin import SparkSchedulerMixin

pytestmark = pytest.mark.cpu_test

RATE = SparkSchedulerMixin._SHORTEST_FIRST_TOKENS_PER_S


class _Queue(deque):
    """vLLM's first-come-first-served queue, as far as the reorder uses it."""

    def remove_requests(self, requests):
        gone = {id(r) for r in requests}
        kept = [r for r in self if id(r) not in gone]
        self.clear()
        self.extend(kept)

    prepend_request = deque.appendleft


class _Scheduler(SparkSchedulerMixin):
    def __init__(self, waiting, hits=None, policy="fcfs", window=0):
        self.waiting = _Queue(waiting)
        self.policy = SimpleNamespace(value=policy)
        self.cache_aware_window = window
        self.current_step = 1
        self.scheduler_config = SimpleNamespace(long_prefill_token_threshold=18432)
        self.kv_cache_manager = SimpleNamespace(
            get_num_cached_tokens=lambda r: (hits or {}).get(r.request_id, 0)
        )

    def order(self):
        self._spark_order_waiting()
        return [r.request_id for r in self.waiting]


def _req(name, tokens, arrival=0.0, computed=0, status=RequestStatus.WAITING):
    return SimpleNamespace(
        request_id=name,
        num_tokens=tokens,
        num_computed_tokens=computed,
        arrival_time=arrival,
        status=status,
    )


def test_prompts_that_arrive_together_run_shortest_first():
    waiting = [_req("a", 200_000), _req("b", 40_000), _req("c", 300), _req("d", 90_000)]
    assert _Scheduler(waiting).order() == ["c", "b", "d", "a"]


def test_length_is_what_is_left_to_prefill():
    waiting = [_req("cold", 40_000), _req("follow-up", 200_000)]
    assert _Scheduler(waiting, {"follow-up": 198_000}).order() == ["follow-up", "cold"]


def test_a_long_prompt_is_passed_only_while_it_could_be_prefilling():
    long = _req("long", 200_000)
    alone = 200_000 / RATE
    before = _req("before", 1_000, arrival=alone - 1)
    after = _req("after", 1_000, arrival=alone + 1)
    assert _Scheduler([long, before]).order() == ["before", "long"]
    assert _Scheduler([long, after]).order() == ["long", "after"]


def test_equal_prompts_keep_their_order():
    waiting = [_req(name, 50_000) for name in "abcd"]
    assert _Scheduler(waiting).order() == list("abcd")


def test_requests_that_hold_blocks_or_are_blocked_keep_their_places():
    waiting = [
        _req("a", 90_000),
        _req("resumed", 50_000, computed=20_000),
        _req("blocked", 10, status=RequestStatus.PREEMPTED),
        _req("b", 300),
    ]
    assert _Scheduler(waiting).order() == ["b", "resumed", "blocked", "a"]


def test_the_queue_past_the_window_is_untouched():
    waiting = [_req(f"r{i}", 50_000 - i) for i in range(16)] + [_req("tail", 1)]
    order = _Scheduler(waiting).order()
    assert order[:16] == [f"r{i}" for i in reversed(range(16))]
    assert order[16:] == ["tail"]


@pytest.mark.parametrize("kwargs", [{"policy": "priority"}, {"window": 8}])
def test_other_orders_are_left_alone(kwargs):
    waiting = [_req("a", 200_000), _req("b", 300)]
    assert _Scheduler(waiting, **kwargs).order() == ["a", "b"]
