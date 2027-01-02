# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Server-side runaway generation guard tests (exact output loops)."""

from __future__ import annotations

from array import array
import json
import random
from types import SimpleNamespace

import pytest

from spark_ds41.scheduler.mixin import SparkSchedulerMixin
from spark_ds41.scheduler.runaway_guard import (
    DEEPSEEK_V41_DSML_ATOM_TOKEN_ID,
    RUNAWAY_COPY_DRAFT_MAX_CONSECUTIVE_STEPS,
    RUNAWAY_TEXT_LOOP_TOKENS,
    RUNAWAY_TOOL_LOOP_TOKENS,
    RunawayGuard,
    _is_exact_cycle,
    is_structured_tool_output_request,
)
from vllm.sampling_params import StructuredOutputsParams
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import FinishReason
from vllm.v1.request import RequestStatus
from vllm.v1.structured_output.request import StructuredOutputRequest

pytestmark = pytest.mark.cpu_test

# The tests below repeat a 16-token pattern; this many make a tool-call loop.
RUNAWAY_TOOL_NGRAM_SIZE = 16
RUNAWAY_TOOL_NGRAM_MAX_REPEATS = RUNAWAY_TOOL_LOOP_TOKENS // 16


class _FakeRequest:
    """Minimal request stand-in exercising SparkSchedulerMixin stop wiring."""

    def __init__(
        self,
        request_id: str,
        *,
        use_structured_output: bool = False,
        structured_output_request: StructuredOutputRequest | None = None,
        num_stale_output_tokens: int = 0,
    ) -> None:
        self.request_id = request_id
        self.status = RequestStatus.RUNNING
        self.prompt_token_ids: list[int] | None = None
        self.output_token_ids: list[int] = []
        self.structured_output_request = structured_output_request
        self.use_structured_output = (
            use_structured_output or structured_output_request is not None
        )
        self.num_stale_output_tokens = num_stale_output_tokens

    @property
    def num_output_tokens(self) -> int:
        return len(self.output_token_ids)

    def is_finished(self) -> bool:
        return RequestStatus.is_finished(self.status)

    def get_finished_reason(self) -> FinishReason | None:
        return RequestStatus.get_finished_reason(self.status)


class _HarnessScheduler(SparkSchedulerMixin):
    """Minimal scheduler subclass verifying SparkSchedulerMixin wrapper hooks."""

    def __init__(
        self,
        *,
        copy_drafts: bool = True,
        num_spec_tokens: int = 5,
        num_verification_tokens: int = 30,
        sink_rejection: bool = False,
        guard: RunawayGuard | None = None,
    ) -> None:
        self.copy_drafts = copy_drafts
        self.num_spec_tokens = num_spec_tokens
        self.num_verification_tokens = num_verification_tokens
        self.num_sampled_tokens_per_step = 1
        self.sink_rejection = sink_rejection
        self.requests: dict[str, _FakeRequest] = {}
        self.freed: list[str] = []
        self._runaway_guard = guard if guard is not None else RunawayGuard()

    def _update_request_with_output(
        self,
        request: _FakeRequest,
        new_token_ids: list[int],
        is_stale: bool = False,
        count_placeholders: bool = True,
    ) -> tuple[list[int], bool]:
        del is_stale, count_placeholders
        request.output_token_ids.extend(new_token_ids)
        return new_token_ids, False

    def update_from_output(
        self,
        scheduler_output: SimpleNamespace,
        model_runner_output: SimpleNamespace,
    ) -> dict[str, FinishReason | None]:
        req_indices = {
            req_id: i for i, req_id in enumerate(model_runner_output.req_ids)
        }
        results: dict[str, FinishReason | None] = {}
        for req_id, num_sched in scheduler_output.num_scheduled_tokens.items():
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                continue
            is_stale = request.num_stale_output_tokens > 0
            if is_stale:
                request.num_stale_output_tokens = max(
                    0, request.num_stale_output_tokens - num_sched
                )
            generated = list(model_runner_output.sampled_token_ids[req_indices[req_id]])
            new_tokens = generated[:-1] if (self.sink_rejection and generated) else generated
            _, stopped = self._update_request_with_output(
                request, new_tokens, is_stale=is_stale
            )
            finish_reason = request.get_finished_reason() if stopped else None
            results[req_id] = finish_reason
            if stopped:
                self.freed.append(req_id)
                self._spark_forget_request(req_id)
        return results


def test_named_threshold_constants_are_sensible():
    assert RUNAWAY_COPY_DRAFT_MAX_CONSECUTIVE_STEPS == 100
    assert RUNAWAY_TOOL_LOOP_TOKENS == 8192
    assert RUNAWAY_TEXT_LOOP_TOKENS == 16384
    assert DEEPSEEK_V41_DSML_ATOM_TOKEN_ID == 128825


def test_scheduler_class_carries_runaway_wrapper_hooks():
    assert getattr(Scheduler.update_from_output, "_spark_corrupt_wrapped", False)
    assert getattr(
        Scheduler._update_request_with_output, "_spark_runaway_wrapped", False
    )


def test_sustained_full_copy_draft_acceptance_trips_at_exact_threshold():
    guard = RunawayGuard()
    threshold = RUNAWAY_COPY_DRAFT_MAX_CONSECUTIVE_STEPS
    for step in range(1, threshold):
        assert (
            guard.observe_copy_draft_step(
                "req-1",
                num_drafter_tokens=30,
                num_accepted_tokens=30,
                full_copy_width=30,
            )
            is None
        )
        assert guard.copy_streak("req-1") == step
    assert (
        guard.observe_copy_draft_step(
            "req-1",
            num_drafter_tokens=30,
            num_accepted_tokens=30,
            full_copy_width=30,
        )
        == "copy_draft_lock_in"
    )
    assert guard.tripped_reason("req-1") == "copy_draft_lock_in"


def test_single_rejection_resets_copy_draft_streak():
    guard = RunawayGuard()
    threshold = RUNAWAY_COPY_DRAFT_MAX_CONSECUTIVE_STEPS
    for _ in range(threshold - 1):
        assert (
            guard.observe_copy_draft_step(
                "req-1",
                num_drafter_tokens=30,
                num_accepted_tokens=30,
                full_copy_width=30,
            )
            is None
        )
    # One rejection (29/30 accepted) resets the streak to 0.
    assert (
        guard.observe_copy_draft_step(
            "req-1",
            num_drafter_tokens=30,
            num_accepted_tokens=29,
            full_copy_width=30,
        )
        is None
    )
    assert guard.copy_streak("req-1") == 0
    for _ in range(threshold - 1):
        assert (
            guard.observe_copy_draft_step(
                "req-1",
                num_drafter_tokens=30,
                num_accepted_tokens=30,
                full_copy_width=30,
            )
            is None
        )
    assert guard.tripped_reason("req-1") is None


def test_partial_width_spec_steps_do_not_trip_copy_draft_guard():
    guard = RunawayGuard()
    for _ in range(RUNAWAY_COPY_DRAFT_MAX_CONSECUTIVE_STEPS * 2):
        assert (
            guard.observe_copy_draft_step(
                "req-1",
                num_drafter_tokens=5,
                num_accepted_tokens=5,
                full_copy_width=30,
            )
            is None
        )
    assert guard.copy_streak("req-1") == 0


def test_repeated_identical_ngrams_inside_dsml_tool_args_trip_guard():
    guard = RunawayGuard()
    # Emit DSML marker to enter tool arguments.
    assert (
        guard.observe_output_tokens("req-1", [10, 11, DEEPSEEK_V41_DSML_ATOM_TOKEN_ID])
        is None
    )
    pattern = list(range(200, 200 + RUNAWAY_TOOL_NGRAM_SIZE))
    for _ in range(RUNAWAY_TOOL_NGRAM_MAX_REPEATS - 1):
        assert guard.observe_output_tokens("req-1", pattern) is None
    assert (
        guard.observe_output_tokens("req-1", pattern) == "tool_arg_ngram_repetition"
    )


def test_repeated_longer_cycle_inside_tool_args_trips_guard():
    # A 40-token repeating block inside tool arguments (exceeding short pattern
    # sizes and with distinct tokens across the block) must still trip once the
    # same 16-gram repeats RUNAWAY_TOOL_NGRAM_MAX_REPEATS times.
    guard = RunawayGuard()
    assert (
        guard.observe_output_tokens("req-1", [DEEPSEEK_V41_DSML_ATOM_TOKEN_ID])
        is None
    )
    cycle = list(range(1000, 1040))
    tripped = None
    for _ in range(RUNAWAY_TOOL_NGRAM_MAX_REPEATS + 5):
        tripped = guard.observe_output_tokens("req-1", cycle)
        if tripped is not None:
            break
    assert tripped == "tool_arg_ngram_repetition"


def test_non_overlapping_ngram_count_avoids_short_divider_false_positive():
    guard = RunawayGuard()
    assert (
        guard.observe_output_tokens("req-1", [DEEPSEEK_V41_DSML_ATOM_TOKEN_ID])
        is None
    )
    # 128 identical '=' tokens (8 non-overlapping 16-grams, well below 64)
    # followed by 2,000 varied tokens must not trip.
    assert guard.observe_output_tokens("req-1", [42] * 128) is None
    varied = [5000 + i for i in range(2000)]
    assert guard.observe_output_tokens("req-1", varied) is None
    assert guard.tripped_reason("req-1") is None


def test_repeated_ngrams_outside_tool_args_do_not_trigger_tool_ngram_guard():
    guard = RunawayGuard()
    pattern = list(range(300, 300 + RUNAWAY_TOOL_NGRAM_SIZE))
    for _ in range(RUNAWAY_TOOL_NGRAM_MAX_REPEATS + 10):
        assert (
            guard.observe_output_tokens(
                "req-1", pattern, in_structured_tool_output=False
            )
            is None
        )
    assert guard.tripped_reason("req-1") is None


def test_scheduler_mixin_terminates_copied_loop_with_length_and_spares_peer():
    sched = _HarnessScheduler(
        copy_drafts=True,
        num_spec_tokens=5,
        num_verification_tokens=30,
        sink_rejection=True,
    )
    loop_req = _FakeRequest("loop")
    healthy_req = _FakeRequest("healthy")
    sched.requests["loop"] = loop_req
    sched.requests["healthy"] = healthy_req

    # The first check at or past the limit; checks are 512 tokens apart or more.
    last_step = 0
    size, next_check = 0, RUNAWAY_TOOL_LOOP_TOKENS
    while size < RUNAWAY_TEXT_LOOP_TOKENS or size < next_check:
        size += 31
        last_step += 1
        if size >= next_check and size < RUNAWAY_TEXT_LOOP_TOKENS:
            next_check = size + 512
    last_reasons: dict[str, FinishReason | None] = {}
    for step in range(1, last_step + 1):
        # With sink_rejection=True, 30 copy drafts + 1 draft_zero = 31 spec
        # tokens, and 30/30 acceptance returns 32 sampled tokens (31 committed +
        # 1 provisional held token).
        sched_out = SimpleNamespace(
            num_scheduled_tokens={"loop": 32, "healthy": 6},
            scheduled_spec_decode_tokens={
                "loop": [-1] * 31,
                "healthy": [-1] * 6,
            },
            sink_draft_zero_req_ids={"loop", "healthy"},
        )
        runner_out = SimpleNamespace(
            req_ids=["loop", "healthy"],
            sampled_token_ids=[
                [7] * 32,
                [100 + step, 200 + step, 300 + step],  # partial acceptance
            ],
            sink_events=None,
        )
        last_reasons = sched.update_from_output(sched_out, runner_out)
        if step < last_step:
            assert last_reasons["loop"] is None
            assert loop_req.status == RequestStatus.RUNNING

    assert last_reasons["loop"] == FinishReason.LENGTH
    assert loop_req.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert "loop" in sched.freed
    assert last_reasons["healthy"] is None
    assert healthy_req.status == RequestStatus.RUNNING
    assert "healthy" not in sched.freed


def _dsml_tool_structural_tag() -> str:
    return json.dumps(
        {
            "type": "structural_tag",
            "format": {
                "type": "sequence",
                "elements": [
                    {"type": "const_string", "value": "\n\n<｜DSML｜ calls>\n"},
                    {
                        "type": "tag",
                        "begin": '<｜DSML｜ invoke name="write">\n',
                        "content": {
                            "type": "json_schema",
                            "json_schema": True,
                            "style": "deepseek_v4_1_xml",
                        },
                        "end": "</｜DSML｜ invoke>\n",
                    },
                    {"type": "const_string", "value": "</｜DSML｜ calls>"},
                ],
            },
        }
    )


def _required_tool_json_schema() -> dict:
    return {
        "type": "array",
        "minItems": 1,
        "items": {
            "type": "object",
            "anyOf": [
                {
                    "properties": {
                        "name": {"type": "string", "enum": ["write"]},
                        "parameters": {
                            "type": "object",
                            "properties": {"content": {"type": "string"}},
                            "required": ["content"],
                        },
                    },
                    "required": ["name", "parameters"],
                }
            ],
        },
    }


def _run_repeated_pattern(
    sched: _HarnessScheduler,
    req: _FakeRequest,
    pattern: list[int],
    repeats: int,
) -> FinishReason | None:
    finish_reason = None
    for _ in range(repeats):
        sched_out = SimpleNamespace(
            num_scheduled_tokens={req.request_id: len(pattern)},
            scheduled_spec_decode_tokens={},
            sink_draft_zero_req_ids=set(),
        )
        runner_out = SimpleNamespace(
            req_ids=[req.request_id],
            sampled_token_ids=[list(pattern)],
            sink_events=None,
        )
        finish_reason = sched.update_from_output(sched_out, runner_out)[req.request_id]
        if finish_reason is not None:
            break
    return finish_reason


def test_scheduler_mixin_terminates_structured_tool_ngram_loop_with_length():
    # Forced/named DSML tool calling (structural_tag) trips the tool-argument
    # n-gram guard even without a genuine DSML atom token.
    sched = _HarnessScheduler(copy_drafts=False)
    so_req = StructuredOutputRequest(
        params=StructuredOutputsParams(structural_tag=_dsml_tool_structural_tag()),
        reasoning_ended=True,
    )
    req = _FakeRequest("tool-loop", structured_output_request=so_req)
    sched.requests["tool-loop"] = req

    pattern = list(range(400, 400 + RUNAWAY_TOOL_NGRAM_SIZE))
    finish_reason = _run_repeated_pattern(
        sched, req, pattern, RUNAWAY_TOOL_NGRAM_MAX_REPEATS + 2
    )
    assert finish_reason == FinishReason.LENGTH
    assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert "tool-loop" in sched.freed


def test_scheduler_mixin_terminates_required_tool_json_schema_loop():
    # tool_choice="required" with VLLM_ENFORCE_STRICT_TOOL_CALLING=0 uses the
    # vLLM tool-call array schema envelope and still trips the guard.
    sched = _HarnessScheduler(copy_drafts=False)
    so_req = StructuredOutputRequest(
        params=StructuredOutputsParams(json=_required_tool_json_schema()),
        reasoning_ended=True,
    )
    req = _FakeRequest("req-tool-json", structured_output_request=so_req)
    sched.requests["req-tool-json"] = req

    pattern = list(range(450, 450 + RUNAWAY_TOOL_NGRAM_SIZE))
    finish_reason = _run_repeated_pattern(
        sched, req, pattern, RUNAWAY_TOOL_NGRAM_MAX_REPEATS + 2
    )
    assert finish_reason == FinishReason.LENGTH
    assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert "req-tool-json" in sched.freed


@pytest.mark.parametrize(
    "label,params",
    [
        (
            "response_format_json_schema",
            StructuredOutputsParams(
                json={
                    "type": "object",
                    "properties": {
                        "rows": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {"label": {"type": "string"}},
                                "required": ["label"],
                            },
                        }
                    },
                    "required": ["rows"],
                }
            ),
        ),
        ("response_format_json_object", StructuredOutputsParams(json_object=True)),
        ("regex_structured_output", StructuredOutputsParams(regex=r"[a-z0-9, ]+")),
        (
            "auto_tool_or_response_format",
            StructuredOutputsParams(
                structural_tag=json.dumps(
                    {
                        "type": "structural_tag",
                        "format": {
                            "type": "or",
                            "elements": [
                                json.loads(_dsml_tool_structural_tag())["format"],
                                {"type": "json_schema", "json_schema": {"type": "object"}},
                            ],
                        },
                    }
                )
            ),
        ),
    ],
)
def test_non_tool_structured_output_does_not_trip_tool_ngram_detector(label, params):
    # Ordinary response_format JSON schemas, json_object, regex, and OrFormat
    # (tool_choice="auto" + response_format) must NOT trip the tool-argument
    # n-gram detector when generating repetitive non-tool structured output.
    sched = _HarnessScheduler(copy_drafts=False)
    so_req = StructuredOutputRequest(params=params, reasoning_ended=True)
    req = _FakeRequest(f"non-tool-{label}", structured_output_request=so_req)
    assert not is_structured_tool_output_request(req)
    sched.requests[req.request_id] = req

    pattern = list(range(600, 600 + RUNAWAY_TOOL_NGRAM_SIZE))
    finish_reason = _run_repeated_pattern(
        sched, req, pattern, RUNAWAY_TOOL_NGRAM_MAX_REPEATS + 10
    )
    assert finish_reason is None
    assert req.status == RequestStatus.RUNNING
    assert req.request_id not in sched.freed


def test_structured_tool_request_in_reasoning_phase_does_not_trip_until_reasoning_ends():
    # While reasoning_ended is False, a constrained tool-call request is still
    # inside <think> prose and must not trip the tool-argument n-gram guard.
    sched = _HarnessScheduler(copy_drafts=False)
    so_req = StructuredOutputRequest(
        params=StructuredOutputsParams(structural_tag=_dsml_tool_structural_tag()),
        reasoning_ended=False,
    )
    req = _FakeRequest("thinking-tool", structured_output_request=so_req)
    sched.requests["thinking-tool"] = req

    pattern = list(range(700, 700 + RUNAWAY_TOOL_NGRAM_SIZE))
    assert (
        _run_repeated_pattern(sched, req, pattern, RUNAWAY_TOOL_NGRAM_MAX_REPEATS + 5)
        is None
    )
    assert req.status == RequestStatus.RUNNING

    # Once reasoning finishes, tool-argument repetition is guarded.
    so_req.reasoning_ended = True
    finish_reason = _run_repeated_pattern(
        sched, req, pattern, RUNAWAY_TOOL_NGRAM_MAX_REPEATS + 2
    )
    assert finish_reason == FinishReason.LENGTH
    assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED


def test_auto_tool_or_response_format_still_trips_after_dsml_marker():
    # In tool_choice="auto" + response_format (OrFormat), plain JSON output
    # does not trip the guard, while an actual DSML tool call (signaled by
    # DEEPSEEK_V41_DSML_ATOM_TOKEN_ID) still activates n-gram loop detection.
    sched = _HarnessScheduler(copy_drafts=False)
    or_tag = json.dumps(
        {
            "type": "structural_tag",
            "format": {
                "type": "or",
                "elements": [
                    json.loads(_dsml_tool_structural_tag())["format"],
                    {"type": "json_schema", "json_schema": {"type": "object"}},
                ],
            },
        }
    )
    so_req = StructuredOutputRequest(
        params=StructuredOutputsParams(structural_tag=or_tag),
        reasoning_ended=True,
    )
    req = _FakeRequest("auto-or-dsml", structured_output_request=so_req)
    assert not is_structured_tool_output_request(req)
    sched.requests[req.request_id] = req

    pattern = list(range(650, 650 + RUNAWAY_TOOL_NGRAM_SIZE))
    # First emit DSML atom to enter a tool block, then loop.
    assert (
        _run_repeated_pattern(sched, req, [DEEPSEEK_V41_DSML_ATOM_TOKEN_ID], 1) is None
    )
    finish_reason = _run_repeated_pattern(
        sched, req, pattern, RUNAWAY_TOOL_NGRAM_MAX_REPEATS + 2
    )
    assert finish_reason == FinishReason.LENGTH
    assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED


def test_real_vllm_tool_call_constraints_classify_as_structured_tool_output():
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionNamedFunction,
        ChatCompletionNamedToolChoiceParam,
        ChatCompletionToolsParam,
        FunctionDefinition,
    )
    from vllm.tool_parsers.structural_tag_registry import get_model_structural_tag
    from vllm.tool_parsers.utils import get_json_schema_from_tools

    tools = [
        ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="calc",
                parameters={
                    "type": "object",
                    "properties": {"value": {"type": "integer"}},
                    "required": ["value"],
                },
            ),
        )
    ]
    named = ChatCompletionNamedToolChoiceParam(
        type="function", function=ChatCompletionNamedFunction(name="calc")
    )
    for tc in ("required", named):
        st = get_model_structural_tag("deepseek_v4_1", tools, tc, reasoning=False)
        assert st is not None
        req = _FakeRequest(
            f"vllm-st-{tc}",
            structured_output_request=StructuredOutputRequest(
                params=StructuredOutputsParams(
                    structural_tag=json.dumps(st.model_dump())
                ),
                reasoning_ended=True,
            ),
        )
        assert is_structured_tool_output_request(req)

    req_schema = get_json_schema_from_tools("required", tools)
    req_json = _FakeRequest(
        "vllm-req-json",
        structured_output_request=StructuredOutputRequest(
            params=StructuredOutputsParams(json=req_schema),
            reasoning_ended=True,
        ),
    )
    assert is_structured_tool_output_request(req_json)


def test_stale_outputs_after_preemption_do_not_trip_runaway_guard():
    sched = _HarnessScheduler(
        copy_drafts=True,
        num_spec_tokens=5,
        num_verification_tokens=30,
        guard=RunawayGuard(max_consecutive_copy_steps=3),
    )
    req = _FakeRequest("preempted", num_stale_output_tokens=93)
    sched.requests["preempted"] = req

    for _ in range(3):
        sched_out = SimpleNamespace(
            num_scheduled_tokens={"preempted": 31},
            scheduled_spec_decode_tokens={"preempted": [-1] * 30},
            sink_draft_zero_req_ids=set(),
        )
        runner_out = SimpleNamespace(
            req_ids=["preempted"],
            sampled_token_ids=[[9] * 31],
            sink_events=None,
        )
        res = sched.update_from_output(sched_out, runner_out)
        assert res["preempted"] is None
        assert req.status == RequestStatus.RUNNING
    assert sched._runaway_guard.copy_streak("preempted") == 0


def _full_copy(
    sched: _HarnessScheduler, req: _FakeRequest, ids: list[int]
) -> FinishReason | None:
    """Pass verified rows through both scheduler hooks, including a held token."""
    assert len(ids) % 31 == 0
    key = req.request_id
    sink = sched.sink_rejection
    for i in range(0, len(ids), 31):
        sched_out = SimpleNamespace(
            num_scheduled_tokens={key: 31 + int(sink)},
            scheduled_spec_decode_tokens={key: [-1] * (30 + int(sink))},
            sink_draft_zero_req_ids={key} if sink else set(),
        )
        runner_out = SimpleNamespace(
            req_ids=[key],
            sampled_token_ids=[ids[i : i + 31] + ([99999] if sink else [])],
            sink_events=None,
        )
        reason = sched.update_from_output(sched_out, runner_out)[key]
        if reason is not None:
            return reason
    return None


@pytest.mark.parametrize("sink", [False, True])
def test_copied_text_is_stopped_only_as_an_exact_loop(sink):
    # Was: the second copy of a prompt span is stopped at once.
    sched = _HarnessScheduler(sink_rejection=sink)
    req = _FakeRequest("file")
    sched.requests["file"] = req
    body = list(range(2000, 8200))
    req.prompt_token_ids = [44, 45] + body + [99] * 4000
    req.output_token_ids.extend([DEEPSEEK_V41_DSML_ATOM_TOKEN_ID, 100, 101])
    assert _full_copy(sched, req, body) is None
    assert _full_copy(sched, req, body) is None
    # The third copy completes the cycle; the check due may fall in the fourth.
    assert _full_copy(sched, req, body + body[:1240]) == FinishReason.LENGTH
    assert "file" not in sched._runaway_guard._states


def test_the_same_span_can_be_copied_again_after_an_edit():
    # Was: stopped, because a prompt span could be copied only once.
    sched = _HarnessScheduler()
    req = _FakeRequest("file")
    sched.requests["file"] = req
    a, b = list(range(3100)), list(range(6000, 9100))
    req.prompt_token_ids = a + [0] + b + [8] * 4000
    assert _full_copy(sched, req, a) is None
    assert _run_repeated_pattern(sched, req, [777], 1) is None
    assert _full_copy(sched, req, b) is None
    assert _run_repeated_pattern(sched, req, [888], 1) is None
    assert _full_copy(sched, req, a) is None


@pytest.mark.parametrize("case", ["missing", "wrong", "splice", "period", "self"])
def test_a_full_copy_window_without_a_loop_is_not_stopped(case):
    # Was: every one of these is stopped at 3,100 tokens.
    sched = _HarnessScheduler()
    req = _FakeRequest("bad")
    sched.requests["bad"] = req
    ids = list(range(3100))
    if case == "wrong":
        req.prompt_token_ids = ids.copy()
        req.prompt_token_ids[1025] = 99999
    elif case == "splice":
        req.prompt_token_ids = ids[:1500] + [777] + ids[1500:]
    elif case == "period":
        ids = (list(range(1111)) * 3)[:3100]
        req.prompt_token_ids = ids.copy()
    elif case == "self":
        req.output_token_ids.extend(ids)
        req.prompt_token_ids = ids.copy()
    assert _full_copy(sched, req, ids) is None


def test_rows_sharing_sixteen_tokens_are_not_a_loop():
    # Was: two rows with 16 tokens in common are stopped (issue 1525).
    sched = _HarnessScheduler(guard=RunawayGuard(tool_loop_tokens=48, text_loop_tokens=48))
    req = _FakeRequest("tool")
    sched.requests["tool"] = req
    common = list(range(16))
    ids = common + list(range(101, 126)) + common + list(range(200, 205))
    req.prompt_token_ids = ids
    _run_repeated_pattern(sched, req, [DEEPSEEK_V41_DSML_ATOM_TOKEN_ID], 1)
    assert _full_copy(sched, req, ids) is None
    assert _full_copy(sched, req, common * 62) == FinishReason.LENGTH


def _rows(count: int, *, width: int = 29) -> list[int]:
    """Rows that share every token but the two of their number, as in issue 1525."""
    head, tail = list(range(3000, 3014)), list(range(4000, 4000 + width - 16))
    out: list[int] = []
    for i in range(count):
        out += [*head, 1000 + i % 1000, 1000 + i // 1000, *tail]
    return out


def _stop_at(ids: list[int], *, tool: bool = True, step: int = 7) -> int | None:
    guard = RunawayGuard()
    request = SimpleNamespace(
        output_token_ids=[DEEPSEEK_V41_DSML_ATOM_TOKEN_ID if tool else 5]
    )
    for i in range(0, len(ids), step):
        request.output_token_ids.extend(ids[i : i + step])
        if guard.observe_output_tokens("r", ids[i : i + step], request=request):
            return i + step
    return None


@pytest.mark.parametrize("tool", [True, False])
@pytest.mark.parametrize("count,width", [(150, 29), (20000, 29), (30, 5000)])
def test_rows_that_differ_are_never_stopped(count, width, tool):
    assert _stop_at(_rows(count, width=width), tool=tool) is None


def test_the_same_text_written_twice_is_not_a_loop():
    text = _rows(500)
    assert _stop_at(text + text) is None


@pytest.mark.parametrize("step", [1, 31])
@pytest.mark.parametrize("tool", [True, False])
@pytest.mark.parametrize("period", [1, 19, 700, 9000])
def test_exact_loop_of_any_length_is_stopped_after_other_output(period, tool, step):
    limit = RUNAWAY_TOOL_LOOP_TOKENS if tool else RUNAWAY_TEXT_LOOP_TOKENS
    need = max(limit, 3 * period)
    preface = _rows(200)
    block = _rows(period // 29 + 1)[:period]
    ids = preface + block * (2 * need // period)
    at = _stop_at(ids, tool=tool, step=step)
    assert at is not None
    # The block may match the end of the rows before it, and checks are spaced out.
    assert need - period <= at - len(preface) <= need + 512 + at // 32 + step


def test_a_loop_that_counts_is_not_told_apart_from_a_numbered_list():
    # A known limit: these tokens are the ones of test_rows_that_differ.
    assert _stop_at(_rows(5000, width=20)) is None


def test_a_block_that_ends_in_its_own_repetition_is_found():
    block = list(range(3000)) + [77777] * 6000
    newest_first = array("i", reversed(block * 3)).tobytes()
    assert _is_exact_cycle(newest_first, RUNAWAY_TOOL_LOOP_TOKENS)
    assert not _is_exact_cycle(newest_first[:-4], RUNAWAY_TOOL_LOOP_TOKENS)


def test_the_cycle_search_agrees_with_trying_every_block_length():
    rnd = random.Random(1525)
    found = 0
    for _ in range(4000):
        block = [rnd.choice((0, 0, 0, 1, 65537)) for _ in range(rnd.randint(1, 14))]
        block += [rnd.randrange(2)] * rnd.randint(0, 9)
        ids = [rnd.randrange(2) for _ in range(rnd.randint(0, 6))] + block * rnd.randint(1, 5)
        ids = ids[: len(ids) - rnd.randint(0, 3)]
        last = ids[::-1]
        for span in (6, 13, 24):
            expected = len(last) >= span and any(
                max(span, 3 * p) <= len(last)
                and all(last[i] == last[i + p] for i in range(max(span, 3 * p) - p))
                for p in range(1, len(last) // 3 + 1)
            )
            found += expected
            assert _is_exact_cycle(array("i", last).tobytes(), span) == expected, (ids, span)
    assert 1000 < found < 11000


def test_the_history_survives_a_preemption():
    guard = RunawayGuard()
    pattern = list(range(100, 116))
    before = [
        DEEPSEEK_V41_DSML_ATOM_TOKEN_ID,
        *range(1000, 1000 + RUNAWAY_TOOL_LOOP_TOKENS),
        *pattern * (RUNAWAY_TOOL_NGRAM_MAX_REPEATS - 1),
    ]
    request = SimpleNamespace(output_token_ids=list(before))
    assert guard.observe_output_tokens("r", before, request=request) is None
    assert "r" in guard._states
    guard.forget("r")
    request.output_token_ids.extend(pattern)
    assert (
        guard.observe_output_tokens("r", pattern, request=request)
        == "tool_arg_ngram_repetition"
    )


def test_reads_the_output_types_vllm_uses():
    from vllm.v1.token_buffer import TokenBuffer
    from vllm.v1.utils import ConstantList

    pattern = list(range(100, 116))
    for store in ([], TokenBuffer()):
        guard = RunawayGuard()
        request = SimpleNamespace(output_token_ids=ConstantList(store))
        store.append(DEEPSEEK_V41_DSML_ATOM_TOKEN_ID)
        for turn in range(1, RUNAWAY_TOOL_NGRAM_MAX_REPEATS + 1):
            store.extend(pattern)
            reason = guard.observe_output_tokens("r", pattern, request=request)
            assert (reason is not None) == (turn == RUNAWAY_TOOL_NGRAM_MAX_REPEATS)
