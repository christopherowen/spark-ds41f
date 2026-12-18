# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Late admission with sink rejection: the deferred decision and draft zero.

Under late admission the engine core decides step N+1 when step N reaches the
admission layer, after taking the client requests that arrived meanwhile. With
sink rejection each decoding request's last sampled token is held and scheduled
as draft zero of its next step. N's output is still unprocessed when N+1 is
decided either way, so the held tokens and the placeholders behind them are the
same; what changes is which arrivals and aborts the decision sees.

These tests run the real engine-core loop (step_with_batch_queue) around the
real async scheduler and the scripted V2-runner worker of the sink tests: the
collapse case ``Say hi.``, whose `` can`` is held, flagged as draft zero and
replaced.
"""

from concurrent.futures import Future
from dataclasses import dataclass, field

import pytest

from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, DraftTokenIds
from vllm.v1.request import Request, RequestStatus

from ..core.test_sink_draft_zero import (
    CAN,
    SAY_HI,
    ScriptedGrammar,
    ScriptedGrammarBackend,
    ScriptedWorker,
    _make_request,
    _scheduler,
    _script,
    expected_reply,
)
from .test_late_admission import ReachedLayer, engine_core

pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True)
def sink_rejection_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # As in the sink tests: the test model has no entry in SINK_CHANNELS.
    monkeypatch.setenv("VLLM_SINK_DETECTOR_COLUMN", "2455")
    monkeypatch.setenv("VLLM_SINK_DETECTOR_THRESHOLD", "85000")
    monkeypatch.setenv("VLLM_SINK_REJECTION", "1")
    monkeypatch.setenv("VLLM_SINK_REJECTION_MAX_RETRIES", "3")


class ScriptedExecutor:
    """execute_model replies when the step reaches the admission layer. The
    scripted worker runs the step as it is launched (its inputs are fixed
    then), and a deferred step takes back the drafts it consumes, as the V2
    runner's take_draft_token_ids hands back the drafts of the step before."""

    def __init__(self, worker: ScriptedWorker):
        self.worker = worker
        self.log: list = []
        self.batches: list[list[str]] = []
        self.pending = None
        self.outputs: dict[int, object] = {}

    def execute_model(self, scheduler_output, non_block=False):
        if scheduler_output.total_num_scheduled_tokens == 0:
            # A step without a forward replies at once.
            future: Future = Future()
            future.set_result(EMPTY_MODEL_RUNNER_OUTPUT)
            return future
        self.batches.append(sorted(scheduler_output.num_scheduled_tokens))
        self.pending = scheduler_output
        self.outputs[id(scheduler_output)] = self.worker.execute(scheduler_output)
        return ReachedLayer(self.log, len(self.batches))

    def sample_tokens(self, grammar_output, non_block=False):
        future: Future = Future()
        future.set_result(self.outputs.pop(id(self.pending)))
        return future

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        consumed = self.worker.consumed_drafts[id(self.pending)]
        if not consumed:
            return None
        return DraftTokenIds(list(consumed), [list(d) for d in consumed.values()])


@dataclass
class EngineRun:
    emitted: dict[str, list[int]] = field(default_factory=dict)
    finished: dict[str, object] = field(default_factory=dict)
    # Per request: the index of the first batch that carried it.
    first_batch: dict[str, int] = field(default_factory=dict)
    aborted: list[str] = field(default_factory=list)
    # Steps sampled through the engine core's deferred path.
    deferred: int = 0


def drive_engine(
    scheduler,
    worker: ScriptedWorker,
    *,
    late_admission: bool,
    arrivals_at: dict[int, list] | None = None,
    check_for_draft_tokens: bool = False,
    max_calls: int = 400,
) -> EngineRun:
    """The engine process's busy loop: take the client requests that arrived,
    then one engine step. ``arrivals_at[k]`` (requests, or ``("abort", id)``)
    arrive during the k-th step call, after the loop took its queue: late
    admission takes them inside that call before it decides its step; otherwise
    the loop takes them before the next call."""
    run = EngineRun()
    arrivals_at = dict(arrivals_at or {})
    arrived: list = []

    def admit() -> None:
        for item in arrived:
            if isinstance(item, Request):
                scheduler.add_request(item)
            else:
                _, req_id = item
                scheduler.finish_requests(req_id, RequestStatus.FINISHED_ABORTED)
                run.aborted.append(req_id)
        arrived.clear()

    executor = ScriptedExecutor(worker)
    engine = engine_core(scheduler, executor, late_admission, admit)
    engine.check_for_draft_tokens = check_for_draft_tokens
    sample_deferred = engine._sample_deferred_batch

    def counted(*args) -> None:
        run.deferred += 1
        sample_deferred(*args)

    engine._sample_deferred_batch = counted
    calls = 0
    while scheduler.has_requests() or engine.batch_queue or arrivals_at or arrived:
        calls += 1
        assert calls <= max_calls
        admit()
        arrived.extend(arrivals_at.pop(calls, []))
        if not scheduler.has_requests() and not engine.batch_queue:
            continue
        outputs, _ = engine.step_with_batch_queue()
        for eco in (outputs or {}).values():
            for out in eco.outputs:
                run.emitted.setdefault(out.request_id, []).extend(out.new_token_ids)
                if out.finish_reason is not None:
                    run.finished[out.request_id] = out
        for request in scheduler.running:
            assert request.num_output_placeholders >= 0
    for index, batch in enumerate(executor.batches):
        for req_id in batch:
            run.first_batch.setdefault(req_id, index)
    return run


@pytest.mark.parametrize("num_drafts", [None, 3])
@pytest.mark.parametrize("arrival_call", [2, 3, 4])
def test_an_arrival_beside_a_held_draft_zero(num_drafts, arrival_call):
    """'b' arrives while 'a' decodes ``Say hi.`` around its sunk `` can``.
    Late admission puts 'b' in the step after the one in flight, one step
    earlier than without it; 'a''s draft zero is still rejected and replaced,
    and both replies are identical with and without late admission."""
    scripts = {"a": SAY_HI, "b": _script(31, 32, 33, 34)}

    def run(late_admission: bool) -> EngineRun:
        scheduler = _scheduler(True, num_drafts)
        scheduler.add_request(_make_request("a", max_tokens=24))
        worker = ScriptedWorker(
            scheduler, scripts, num_drafts or 0, draft_errors={("a", 1): 999}
        )
        return drive_engine(
            scheduler,
            worker,
            late_admission=late_admission,
            arrivals_at={arrival_call: [_make_request("b", max_tokens=8)]},
        )

    late, plain = run(True), run(False)
    assert late.first_batch["b"] == plain.first_batch["b"] - 1
    for result in (late, plain):
        assert result.emitted["a"] == expected_reply(SAY_HI, 24)
        assert result.emitted["b"] == expected_reply(scripts["b"], 8)
        assert CAN not in result.emitted["a"]
        assert result.finished["a"].sink_metrics.num_draft_zero_rejections == 1
        assert result.finished["b"].sink_metrics.num_flagged_rows == 0


@pytest.mark.parametrize("late_admission", [True, False])
@pytest.mark.parametrize("abort_call", [2, 3, 4, 5, 6])
def test_an_abort_while_a_token_is_held(late_admission, abort_call):
    """An abort of 'a' arrives while a step runs and 'a' holds a provisional
    token. Late admission takes it before deciding the next step: 'a' ends
    without emitting a token it never verified, `` can`` included, and its
    batch neighbour's reply is unchanged."""
    scripts = {"a": SAY_HI, "b": _script(31, 32, 33, 34)}
    scheduler = _scheduler(True, 2)
    for req_id in scripts:
        scheduler.add_request(_make_request(req_id, max_tokens=12))
    worker = ScriptedWorker(scheduler, scripts, 2, draft_errors={("a", 1): 999})
    result = drive_engine(
        scheduler,
        worker,
        late_admission=late_admission,
        arrivals_at={abort_call: [("abort", "a")]},
    )
    emitted = result.emitted.get("a", [])
    assert CAN not in emitted
    assert emitted == expected_reply(SAY_HI, len(emitted))
    assert result.emitted["b"] == expected_reply(scripts["b"], 12)
    assert not scheduler.has_requests()


@pytest.mark.parametrize("late_admission", [True, False])
def test_deferred_structured_step_back_fills_draft_zero(late_admission):
    """A structured request's step waits for its predecessor's output before
    it is sampled (the engine core's deferred path), then back-fills draft
    zero, the held token, ahead of the drafts. With late admission the next
    decision waits on that deferred step. The grammar accepts the committed
    tokens only, `` can`` never among them."""
    vocab_size = 1024
    scheduler = _scheduler(True, 2)
    grammar = ScriptedGrammar([set(c) for c in SAY_HI], vocab_size)
    scheduler.structured_output_manager.backend = ScriptedGrammarBackend(vocab_size)
    request = _make_request("a", max_tokens=10, structured=True)
    assert request.structured_output_request is not None
    request.structured_output_request.grammar = grammar
    scheduler.add_request(request)
    scripts = {"a": SAY_HI, "b": _script(31, 32, 33, 34)}
    worker = ScriptedWorker(scheduler, scripts, 2, draft_errors={("a", 1): 999})
    result = drive_engine(
        scheduler,
        worker,
        late_admission=late_admission,
        arrivals_at={3: [_make_request("b", max_tokens=8)]},
        check_for_draft_tokens=True,
    )
    assert result.deferred > 0
    assert result.emitted["a"] == expected_reply(SAY_HI, 10)
    assert grammar.accepted == result.emitted["a"]
    assert CAN not in grammar.accepted
    assert result.emitted["b"] == expected_reply(scripts["b"], 8)
    assert result.finished["a"].sink_metrics.num_draft_zero_rejections == 1


@pytest.mark.parametrize("late_admission", [True, False])
def test_structured_step_with_empty_batch_queue_samples_immediately(late_admission):
    """When a structured-output decode step with sink_rejection runs after
    batch_queue has drained empty (no prior step in flight), the engine core
    must backfill draft tokens and sample immediately rather than deferring
    and popping an empty batch_queue."""
    vocab_size = 1024
    scheduler = _scheduler(True, 2)
    grammar = ScriptedGrammar([set(c) for c in SAY_HI], vocab_size)
    scheduler.structured_output_manager.backend = ScriptedGrammarBackend(vocab_size)
    request = _make_request("a", max_tokens=10, structured=True)
    assert request.structured_output_request is not None
    request.structured_output_request.grammar = grammar
    scheduler.add_request(request)

    scripts = {"a": SAY_HI}
    worker = ScriptedWorker(scheduler, scripts, 2, draft_errors={("a", 1): 999})
    executor = ScriptedExecutor(worker)
    engine = engine_core(scheduler, executor, late_admission, lambda: None)
    engine.check_for_draft_tokens = True
    # batch_queue_size=1 drains batch_queue to empty after every step, so each
    # structured decode step with cur_num_spec_tokens > 0 enters
    # step_with_batch_queue with an empty batch_queue.
    engine.batch_queue_size = 1

    emitted: list[int] = []
    finished = None
    calls = 0
    while scheduler.has_requests() or engine.batch_queue:
        calls += 1
        assert calls <= 200
        outputs, _ = engine.step_with_batch_queue()
        for eco in (outputs or {}).values():
            for out in eco.outputs:
                emitted.extend(out.new_token_ids)
                if out.finish_reason is not None:
                    finished = out

    assert emitted == expected_reply(SAY_HI, 10)
    assert grammar.accepted == emitted
    assert CAN not in grammar.accepted
    assert finished is not None
    assert finished.sink_metrics.num_draft_zero_rejections == 1
