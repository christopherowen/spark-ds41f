# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A waiting request counts as short by the tokens it still has to prefill, also
when a KV connector is configured."""

from types import SimpleNamespace

import pytest

from vllm.v1.request import RequestStatus

from spark_ds41.scheduler.mixin import SparkSchedulerMixin

pytestmark = pytest.mark.cpu_test

CHUNK = 18432


class _Scheduler(SparkSchedulerMixin):
    """Only the state the waiting-queue checks read."""

    def __init__(self, hits, waiting, connector=None, replay=(0, 0)):
        self.connector = connector
        self.probes = []
        self.waiting = waiting
        self.running = []
        self.current_step = 1
        self.max_num_running_reqs = 32
        self.prefill_yield = True
        self.prefix_replay_tokens = replay[0]
        self._pause_state = SimpleNamespace(name="UNPAUSED")
        self._prefill_segments_cfg = SimpleNamespace(min_tokens=4096)
        self.scheduler_config = SimpleNamespace(
            long_prefill_token_threshold=CHUNK, align_prefill_chunks=True
        )

        def probe(req):
            self.probes.append(req.request_id)
            return hits.get(req.request_id, 0)

        def no_lookup(req, bound=None):
            raise AssertionError("a queue check must not run the admission lookup")

        self.kv_cache_manager = SimpleNamespace(
            get_num_cached_tokens=probe,
            get_computed_blocks=no_lookup,
            coordinator=SimpleNamespace(prefix_replay_tokens=replay[1]),
        )


def _waiting(name, tokens, computed=0):
    return SimpleNamespace(
        request_id=name,
        num_tokens=tokens,
        num_computed_tokens=computed,
        status=RequestStatus.WAITING,
        num_stale_output_tokens=0,
    )


@pytest.mark.parametrize("connector", [None, object()])
def test_a_cached_follow_up_is_short(connector):
    # 100K tokens, all but the last 2,000 of them in the GPU's prefix cache.
    follow_up = _waiting("follow-up", 100_000)
    scheduler = _Scheduler({"follow-up": 98_000}, [follow_up], connector)
    assert scheduler._short_prefill_waiting(0.0)
    assert scheduler._spark_has_waiting_short_for_segments()
    assert not scheduler._spark_has_long_prefill_candidate()


@pytest.mark.parametrize("connector", [None, object()])
def test_an_uncached_prompt_stays_long(connector):
    scheduler = _Scheduler({}, [_waiting("cold", 100_000)], connector)
    assert not scheduler._short_prefill_waiting(0.0)
    assert not scheduler._spark_has_waiting_short_for_segments()
    assert scheduler._spark_has_long_prefill_candidate()


def test_a_request_is_looked_up_once_a_step():
    scheduler = _Scheduler({"a": 98_000}, [_waiting("a", 100_000)], object())
    for _ in range(3):
        scheduler._short_prefill_waiting(0.0)
        scheduler._spark_has_waiting_short_for_segments()
    assert scheduler.probes == ["a"]
    scheduler.current_step += 1
    scheduler._short_prefill_waiting(0.0)
    assert scheduler.probes == ["a", "a"]


def test_a_prompt_of_one_chunk_needs_no_lookup():
    scheduler = _Scheduler({}, [_waiting("short", 200)], object())
    assert scheduler._short_prefill_waiting(0.0)
    assert scheduler.probes == []


def test_replayed_tokens_are_still_to_prefill():
    req = _waiting("a", 100_000)
    assert _Scheduler({"a": 98_048}, [req], replay=(128, 0))._spark_waiting_computed_tokens(req) == 97_920
    # The coordinator already took its replay off the hit.
    assert _Scheduler({"a": 98_048}, [req], replay=(128, 128))._spark_waiting_computed_tokens(req) == 98_048
    # A hit inside the replayed window saves nothing.
    assert _Scheduler({"a": 100}, [req], replay=(128, 0))._spark_waiting_computed_tokens(req) == 0


def test_a_preempted_request_keeps_its_own_count():
    req = _waiting("a", 100_000, computed=99_000)
    scheduler = _Scheduler({"a": 5}, [req])
    assert scheduler._spark_waiting_computed_tokens(req) == 99_000
    assert scheduler.probes == []
