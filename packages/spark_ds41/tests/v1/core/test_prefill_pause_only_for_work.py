# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A long prompt chunk pauses only while another request could use the pause."""

from types import SimpleNamespace

import pytest

from vllm.v1.request import RequestStatus

from spark_ds41.scheduler.mixin import SparkSchedulerMixin

pytestmark = pytest.mark.cpu_test

CHUNK = 18432
MIN_TOKENS = 4096
PIECES = ((0, 2), (2, 5), (5, 8), (8, 11), (11, 14), (14, 17), (17, 21))


class _Scheduler(SparkSchedulerMixin):
    """The state the pause decisions read, without vLLM's scheduler."""

    def __init__(self, running=(), waiting=(), hits=None, seats=32):
        self.running = list(running)
        self.waiting = list(waiting)
        self.max_num_running_reqs = seats
        self.current_step = 1
        self._pause_state = SimpleNamespace(name="UNPAUSED")
        self._prefill_segments_cfg = SimpleNamespace(min_tokens=MIN_TOKENS)
        self._inflight_prefills = set()
        self.kv_cache_manager = SimpleNamespace(
            get_num_cached_tokens=lambda r: (hits or {}).get(r.request_id, 0)
        )

    @property
    def requests(self):
        return {r.request_id: r for r in (*self.running, *self.waiting)}

    def _compute_prefill_segments(self, request, computed, new):
        return True, PIECES

    def _needs_no_more_steps(self, request):
        return request.steps_left <= 0

    def _ec_transfer_pending(self, request, computed):
        return False

    def plan(self, request):
        decodes = sum(
            not r.is_prefill_chunk and r.steps_left > 0 for r in self.running
        )
        action, _, pieces = self._spark_plan_prefill_segment(
            request,
            request.num_computed_tokens,
            CHUNK,
            is_prefill=True,
            has_other_scheduled=False,
            num_runnable_decodes=decodes,
            force_start=True,
            seg_mode=self._spark_begin_prefill_segment_step(CHUNK),
        )
        return action, pieces

    def run_chunk(self, request, between=lambda piece: None):
        """Run one chunk as the scheduler does; return its layer ranges, with
        "gap" wherever another request had a step."""
        action, pieces = self.plan(request)
        if action != "start":
            return [action]
        if request in self.waiting:
            self.waiting.remove(request)
            self.running.append(request)
        ran = [
            self._spark_start_paused_prefill(
                request, request.num_computed_tokens, CHUNK, True, pieces
            )
        ]
        while True:
            between(ran[-1])
            mode = self._spark_begin_prefill_segment_step(CHUNK)
            if mode == "interleave":
                ran.append("gap")
                self._paused_prefill.interleaved_steps += 1
                for other in list(self.running):
                    if other is not request and not other.is_prefill_chunk:
                        other.steps_left -= 1
                        if other.steps_left <= 0:
                            self.running.remove(other)
                continue
            assert mode == "resume"
            paused = self._paused_prefill
            piece, final = self._spark_next_prefill_segment(paused, request)
            paused.interleaved_steps = 0
            ran.append(piece)
            if final:
                self._paused_prefill = None
                return ran
            paused.next_segment_idx += 1


class _Request(SimpleNamespace):
    __hash__ = object.__hash__


def _prompt(name, tokens, computed=0, status=RequestStatus.WAITING):
    return _Request(
        request_id=name,
        num_tokens=tokens,
        num_computed_tokens=computed,
        num_output_placeholders=0,
        is_prefill_chunk=True,
        steps_left=100,
        status=status,
    )


def _chat(name="chat", steps=1000):
    chat = _prompt(name, 100, computed=100, status=RequestStatus.RUNNING)
    chat.is_prefill_chunk = False
    chat.steps_left = steps
    return chat


def _layers(ran):
    return [layer for piece in ran if piece != "gap" for layer in range(*piece)]


def test_a_queue_of_long_prompts_runs_without_pauses():
    first = _prompt("first", 54_400)
    books = [_prompt(f"book{i}", 54_400) for i in range(9)]
    assert _Scheduler(waiting=[first, *books]).plan(first)[0] == "normal"
    # The same when the prompt is running and has chunks left.
    first.num_computed_tokens = CHUNK
    assert _Scheduler([first], books).plan(first)[0] == "normal"


def test_another_long_prompt_part_way_through_is_no_reason_to_pause():
    long, other = _prompt("long", 54_400), _prompt("other", 54_400, computed=CHUNK)
    assert _Scheduler([long, other]).plan(long)[0] == "normal"
    # What the other has left now fits in a pause.
    other.num_computed_tokens = 54_400 - MIN_TOKENS + 1
    assert _Scheduler([long, other]).plan(long)[0] == "start"


@pytest.mark.parametrize("steps, action", [(1, "start"), (0, "normal")])
def test_a_chat_with_steps_left_gets_the_pauses(steps, action):
    long = _prompt("long", 54_400)
    assert _Scheduler([long, _chat(steps=steps)]).plan(long)[0] == action


def test_a_chunk_longer_than_max_tokens_never_pauses():
    long = _prompt("long", 54_400)
    scheduler = _Scheduler([long, _chat()])
    for max_tokens, action in ((CHUNK, "start"), (CHUNK - 1, "normal")):
        scheduler._prefill_segments_cfg.max_tokens = max_tokens
        assert scheduler.plan(long)[0] == action
        # The chunks beside decodes are at most this long, so the pauses are kept there.
        assert scheduler._deep_chunk_threshold(32_784, 0, 1) == max_tokens
        assert scheduler._deep_chunk_threshold(32_784, 0, 0) == 32_784
        assert scheduler._deep_chunk_threshold(4_104, 0, 1) == 4_104


def test_a_waiting_prompt_counts_by_what_it_has_left_to_prefill():
    long = _prompt("long", 54_400)
    follow_up = _prompt("follow-up", 60_000)
    assert _Scheduler([long], [follow_up]).plan(long)[0] == "normal"
    cached = {"follow-up": 59_000}
    assert _Scheduler([long], [follow_up], cached).plan(long)[0] == "start"
    # With no free seat it cannot join, so it cannot use a pause either.
    assert _Scheduler([long], [follow_up], cached, seats=1).plan(long)[0] == "normal"


def test_a_chat_that_keeps_running_gets_every_pause():
    long = _prompt("long", 54_400)
    ran = _Scheduler([long, _chat()]).run_chunk(long)
    assert [piece for piece in ran if piece != "gap"] == list(PIECES)
    assert ran.count("gap") == len(PIECES) - 1
    assert ran[1::2] == ["gap"] * (len(PIECES) - 1)


def test_the_rest_runs_in_one_piece_once_the_last_chat_ends():
    long = _prompt("long", 54_400)
    ran = _Scheduler([long, _chat(steps=2)]).run_chunk(long)
    assert ran == [(0, 2), "gap", (2, 5), "gap", (5, 21)]


def test_the_pauses_stay_when_a_chat_starts_as_the_last_one_ends():
    long, chat = _prompt("long", 54_400), _chat(steps=1)
    scheduler = _Scheduler([long, chat])

    def arrive(piece):
        # A second chat starts as the first ends: the pauses stay.
        if piece == (0, 2):
            scheduler.running.append(_chat("second"))

    ran = scheduler.run_chunk(long, arrive)
    assert [piece for piece in ran if piece != "gap"] == list(PIECES)


@pytest.mark.parametrize("steps", range(1, 8))
def test_every_layer_runs_once_in_order(steps):
    long = _prompt("long", 54_400)
    others = [_prompt("other", 54_400)]
    scheduler = _Scheduler([long, _chat(steps=steps)], others)
    ran = scheduler.run_chunk(long)
    assert _layers(ran) == list(range(21))
    assert ran.count("gap") == min(steps, len(PIECES) - 1)
    assert scheduler._paused_prefill is None
