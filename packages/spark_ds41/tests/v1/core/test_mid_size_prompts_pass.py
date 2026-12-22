# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A prompt much shorter than the one being prefilled goes first, also when it takes
several chunks, and the long prompt still gets its turn."""

from collections import deque
from types import SimpleNamespace

import pytest

from vllm.v1.request import RequestStatus

from spark_ds41.scheduler.mixin import SparkSchedulerMixin

pytestmark = pytest.mark.cpu_test

CHUNK = 18432
MILLION = 1_000_000


class _Scheduler(SparkSchedulerMixin):
    """Only the state the prefill order reads."""

    def __init__(self, running=(), waiting=(), prefill_yield=True, seats=32):
        self.running = list(running)
        self.waiting = deque(waiting)
        self.requests = {r.request_id: r for r in (*running, *waiting)}
        self.policy = SimpleNamespace(value="fcfs")
        self.cache_aware_window = 0
        self.current_step = 1
        self.max_num_running_reqs = seats
        self.num_waiting_for_streaming_input = 0
        self.prefill_yield = prefill_yield
        self.prefill_yield_limit_s = 10.0
        self._prefill_yield_since = {}
        self._first_decode_due = set()
        self._inflight_prefills = set()
        self._pause_state = SimpleNamespace(name="UNPAUSED")
        self._prefill_segments_cfg = SimpleNamespace(
            enabled=True, min_tokens=4096, max_interleave_steps=1
        )
        self.scheduler_config = SimpleNamespace(
            long_prefill_token_threshold=CHUNK,
            align_prefill_chunks=True,
            async_scheduling=True,
        )
        self.kv_cache_manager = SimpleNamespace(get_num_cached_tokens=lambda r: 0)

    def plan_forced(self, req, tokens):
        return self._spark_plan_prefill_segment(
            req,
            req.num_computed_tokens,
            tokens,
            is_prefill=True,
            has_other_scheduled=False,
            num_runnable_decodes=1,
            force_start=True,
            seg_mode="normal",
        )[0]

    def passed(self, req, tokens):
        """``req`` prefilled ``tokens`` more in one step."""
        req.num_computed_tokens += tokens
        req.is_prefill_chunk = req.num_computed_tokens < req.num_tokens
        self._spark_after_schedule(
            SimpleNamespace(num_scheduled_tokens={req.request_id: tokens})
        )


def _req(name, tokens, computed=0, running=False):
    return SimpleNamespace(
        request_id=name,
        num_tokens=tokens,
        num_prompt_tokens=tokens,
        num_computed_tokens=computed,
        arrival_time=0.0,
        is_prefill_chunk=running,
        num_output_tokens=0,
        num_stale_output_tokens=0,
        status=RequestStatus.RUNNING if running else RequestStatus.WAITING,
    )


def test_a_quarter_of_what_the_long_prompt_has_left_is_short():
    long = _req("long", MILLION, computed=200_000, running=True)
    scheduler = _Scheduler([long])
    assert scheduler._prefill_finishes_in_chunk(0, 200_000)
    assert not scheduler._prefill_finishes_in_chunk(0, 200_001)
    assert scheduler._prefill_finishes_in_chunk(100_000, 300_000)
    assert not scheduler._prefill_finishes_in_chunk(200_000, MILLION)


@pytest.mark.parametrize("prefill_yield,long_running", [(True, False), (False, True)])
def test_only_one_chunk_is_short_with_no_prompt_to_pass(prefill_yield, long_running):
    running = [_req("long", MILLION, running=True)] if long_running else []
    scheduler = _Scheduler(running, prefill_yield=prefill_yield)
    assert scheduler._prefill_finishes_in_chunk(0, CHUNK)
    assert not scheduler._prefill_finishes_in_chunk(0, 40_000)


def test_passing_closes_at_half_the_long_prompt_and_an_admitted_one_finishes():
    long = _req("long", 400_000, computed=18_432, running=True)
    scheduler = _Scheduler([long])
    for i in range(3):
        assert not scheduler._spark_update_passing()
        assert scheduler._prefill_finishes_in_chunk(0, 70_000), i
        passer = _req(f"p{i}", 70_000, running=True)
        scheduler.running.append(passer)
        scheduler.requests[passer.request_id] = passer
        for tokens in (CHUNK, CHUNK, CHUNK, 70_000 - 3 * CHUNK):
            assert scheduler._spark_update_passing()
            scheduler.passed(passer, tokens)
        scheduler.running.remove(passer)
    assert not scheduler._spark_update_passing()
    assert not scheduler._prefill_finishes_in_chunk(0, 70_000)
    assert scheduler._prefill_finishes_in_chunk(0, CHUNK)

    scheduler.running = [_req("next", 400_000, running=True)]
    scheduler._spark_update_passing()
    assert scheduler._prefill_finishes_in_chunk(0, 70_000)


def test_the_long_prompt_gives_way_once_in_a_row():
    long = _req("long", MILLION, computed=184_320, running=True)
    scheduler = _Scheduler([long], [_req("mid", 40_000)])
    assert scheduler.plan_forced(long, CHUNK) == "defer"
    assert not scheduler._spark_gives_way(long)
    scheduler._spark_update_passing()
    scheduler.passed(long, CHUNK)
    assert scheduler._spark_gives_way(long)


@pytest.mark.parametrize(
    "waiting,kwargs",
    [([], {}), ([_req("big", 300_000)], {}), ([_req("mid", 40_000)], {"seats": 1})],
)
def test_the_long_prompt_keeps_its_step_when_nothing_shorter_can_start(waiting, kwargs):
    long = _req("long", MILLION, running=True)
    assert not _Scheduler([long], waiting, **kwargs)._spark_gives_way(long)


def test_the_long_prompt_keeps_its_step_past_the_yield_limit():
    long = _req("long", MILLION, running=True)
    scheduler = _Scheduler([long], [_req("mid", 40_000)])
    scheduler._prefill_yield_since["long"] = float("-inf")
    assert not scheduler._spark_gives_way(long)


def test_small_deep_chunks_do_not_keep_every_forced_step():
    """Past 524,288 tokens the chunks are 2,048 tokens, below the segment length, so
    they ran whole on forced steps and no stream decoded while a prompt waited."""
    long = _req("long", MILLION, computed=600_000, running=True)
    scheduler = _Scheduler([long], [_req("short", 10_000)])
    assert scheduler.plan_forced(long, 2048) == "defer"
    assert scheduler.plan_forced(long, 2048) == "normal"
