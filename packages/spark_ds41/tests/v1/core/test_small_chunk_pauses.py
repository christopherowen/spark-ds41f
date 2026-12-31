# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Beside eight decodes a chunk of at most half the usual tokens keeps every second pause."""

from types import SimpleNamespace

import pytest

from vllm.v1.request import RequestStatus

from spark_ds41.scheduler.mixin import SparkSchedulerMixin

pytestmark = pytest.mark.cpu_test

CHUNK = 18432
BUDGET = 18816
EVERY = (2, 5, 8, 11, 14, 17, 20)
SECOND = (5, 11, 17)
FOURTH = (11,)


class _Scheduler(SparkSchedulerMixin):
    """The state the choice of pauses reads, without vLLM's scheduler."""

    def __init__(self, decodes=8, ended=0, waiting=(), chunk=CHUNK, features=None):
        self.running = [
            _request(f"d{i}", 100, is_prefill_chunk=False, ended=i < ended)
            for i in range(decodes)
        ]
        self.waiting = [_request(f"w{i}", tokens) for i, tokens in enumerate(waiting)]
        self.max_num_running_reqs = 64
        self.scheduler_config = SimpleNamespace(
            long_prefill_token_threshold=chunk, max_num_batched_tokens=BUDGET
        )
        self.vllm_config = SimpleNamespace(additional_config=features or {})
        self._prefill_segments_cfg = SimpleNamespace(min_tokens=4096, boundaries=EVERY)

    def _prefill_segment_layer_info(self):
        return 40, 20

    def _needs_no_more_steps(self, request):
        return request.ended

    def pauses(self, tokens):
        """Where the last chunk of a prompt, of ``tokens`` tokens, pauses."""
        prompt = _request("long", 2 * CHUNK + tokens)
        self.running.append(prompt)
        _, pieces = self._compute_prefill_segments(prompt, 2 * CHUNK, tokens)
        self.running.remove(prompt)
        assert [i for piece in pieces for i in range(*piece)] == list(range(40))
        return tuple(start for start, _ in pieces[1:])


def _request(name, tokens, is_prefill_chunk=True, ended=False):
    return SimpleNamespace(
        request_id=name,
        num_tokens=tokens,
        num_prompt_tokens=tokens,
        num_computed_tokens=0,
        status=RequestStatus.WAITING,
        is_prefill_chunk=is_prefill_chunk,
        ended=ended,
    )


@pytest.mark.parametrize(
    "tokens, kept",
    [(4096, SECOND), (CHUNK // 2, SECOND), (CHUNK // 2 + 1, EVERY), (CHUNK, EVERY)],
)
def test_the_pauses_go_by_the_size_of_the_chunk(tokens, kept):
    assert _Scheduler().pauses(tokens) == kept


@pytest.mark.parametrize(
    "decodes, ended, kept",
    [(1, 0, EVERY), (7, 0, EVERY), (8, 0, SECOND), (64, 0, SECOND), (8, 1, EVERY)],
)
def test_beside_few_decodes_every_pause_stays(decodes, ended, kept):
    assert _Scheduler(decodes, ended).pauses(8192) == kept


def test_no_piece_has_more_tokens_to_compute_than_the_longest_of_a_usual_chunk():
    def most(tokens):
        # Past layer 20 only the prompt's last 128 tokens run.
        ends = (0, *_Scheduler().pauses(tokens), 21)
        return max(end - start for start, end in zip(ends, ends[1:])) * tokens

    for tokens in range(4096, CHUNK, 512):
        assert most(tokens) <= most(CHUNK)


@pytest.mark.parametrize(
    "waiting, small, usual",
    [
        ([BUDGET], SECOND, EVERY),
        # The backlog's rule and this one do not add up.
        ([BUDGET, BUDGET, 1], SECOND, SECOND),
        ([BUDGET] * 5, FOURTH, FOURTH),
    ],
)
def test_a_backlog_still_thins_them_out(waiting, small, usual):
    scheduler = _Scheduler(waiting=waiting)
    assert (scheduler.pauses(8192), scheduler.pauses(CHUNK)) == (small, usual)


def test_every_pause_stays_where_experts_are_read_from_the_drive():
    features = {"expert_offload": {"global_slots": 10900}}
    assert _Scheduler(features=features).pauses(8192) == EVERY


def test_every_pause_stays_without_a_usual_chunk():
    assert _Scheduler(chunk=0).pauses(8192) == EVERY
