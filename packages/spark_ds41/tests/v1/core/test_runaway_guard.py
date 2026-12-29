# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Server-side runaway generation guard tests (exact-cycle detection across
copy-draft streaks, DSML/structured tool arguments, and plain text)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from spark_ds41.scheduler.mixin import SparkSchedulerMixin
from spark_ds41.scheduler.runaway_guard import (
    DEEPSEEK_V41_DSML_ATOM_TOKEN_ID,
    RUNAWAY_COPY_DRAFT_MAX_CONSECUTIVE_STEPS,
    RUNAWAY_TEXT_LOOP_TOKENS,
    RUNAWAY_TOOL_LOOP_TOKENS,
    RunawayGuard,
    is_structured_tool_output_request,
)
from vllm.sampling_params import StructuredOutputsParams
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import FinishReason
from vllm.v1.request import RequestStatus
from vllm.v1.structured_output.request import StructuredOutputRequest

pytestmark = pytest.mark.cpu_test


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
    from spark_ds41.scheduler.runaway_guard import (
        RUNAWAY_CHECK_INTERVAL_TOKENS,
        RUNAWAY_COPY_DRAFT_MAX_CONSECUTIVE_STEPS,
        RUNAWAY_MIN_CYCLES,
        RUNAWAY_TEXT_LOOP_TOKENS,
        RUNAWAY_TOOL_LOOP_TOKENS,
    )
    assert RUNAWAY_COPY_DRAFT_MAX_CONSECUTIVE_STEPS == 100
    assert RUNAWAY_MIN_CYCLES == 3
    assert RUNAWAY_TOOL_LOOP_TOKENS == 8192
    assert RUNAWAY_TEXT_LOOP_TOKENS == 16384
    assert RUNAWAY_CHECK_INTERVAL_TOKENS == 512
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


def test_thousands_of_similar_tool_rows_with_distinct_ids_never_trip_guard():
    """Fixes #1525: SQL seed rows, JSON fixtures, and HTML table rows sharing
    24+ identical tokens per row but differing in row ID must never trip."""
    guard = RunawayGuard()
    req = _FakeRequest("sql-seed")
    req.output_token_ids.append(DEEPSEEK_V41_DSML_ATOM_TOKEN_ID)
    assert (
        guard.observe_output_tokens(
            "sql-seed", [DEEPSEEK_V41_DSML_ATOM_TOKEN_ID], request=req
        )
        is None
    )
    shared_prefix = list(range(500, 520))
    shared_suffix = list(range(600, 610))
    for row_id in range(1, 2001):
        row = shared_prefix + [10_000 + row_id] + shared_suffix
        req.output_token_ids.extend(row)
        assert (
            guard.observe_output_tokens("sql-seed", row, request=req) is None
        ), f"stopped prematurely at row {row_id}"


def test_exact_cycle_with_repeated_trailing_tokens_beyond_64_candidates_still_trips():
    """Cycles ending in >64 identical tokens still trip without candidate cap."""
    guard = RunawayGuard(tool_loop_tokens=600, text_loop_tokens=1200)
    assert (
        guard.observe_output_tokens("req-pad", [DEEPSEEK_V41_DSML_ATOM_TOKEN_ID])
        is None
    )
    block = [11, 22, 33] + [99] * 120
    tripped = None
    for _ in range(10):
        tripped = guard.observe_output_tokens("req-pad", block)
        if tripped is not None:
            break
    assert tripped == "tool_arg_ngram_repetition"


def test_repeated_identical_blocks_inside_dsml_tool_args_trip_guard():
    guard = RunawayGuard()
    assert (
        guard.observe_output_tokens("req-1", [10, 11, DEEPSEEK_V41_DSML_ATOM_TOKEN_ID])
        is None
    )
    pattern = list(range(200, 216))
    repeats = RUNAWAY_TOOL_LOOP_TOKENS // len(pattern)
    for _ in range(repeats - 1):
        assert guard.observe_output_tokens("req-1", pattern) is None
    tripped = None
    for _ in range(40):
        tripped = guard.observe_output_tokens("req-1", pattern)
        if tripped is not None:
            break
    assert tripped == "tool_arg_ngram_repetition"


def test_repeated_8000_token_file_inside_tool_args_trips_at_three_copies():
    guard = RunawayGuard()
    assert (
        guard.observe_output_tokens("req-file", [DEEPSEEK_V41_DSML_ATOM_TOKEN_ID])
        is None
    )
    file_tokens = list(range(10_000, 18_000))
    # Two identical copies (16,000 tokens >= 8,192, but only 2 cycles < 3) must finish!
    assert guard.observe_output_tokens("req-file", file_tokens) is None
    assert guard.observe_output_tokens("req-file", file_tokens) is None
    # Third identical copy completes 3 cycles and stops.
    assert (
        guard.observe_output_tokens("req-file", file_tokens)
        == "tool_arg_ngram_repetition"
    )


def test_plain_text_loop_without_copy_drafts_trips_at_text_threshold():
    guard = RunawayGuard()
    pattern = list(range(300, 316))
    # Below 16,384 tokens (e.g. 9,000 tokens, which would trip inside tool args),
    # plain text outside tool args must NOT trip yet.
    for _ in range(9000 // len(pattern)):
        assert (
            guard.observe_output_tokens(
                "req-text", pattern, in_structured_tool_output=False
            )
            is None
        )
    tripped = None
    for _ in range(600):
        tripped = guard.observe_output_tokens(
            "req-text", pattern, in_structured_tool_output=False
        )
        if tripped is not None:
            break
    assert tripped == "output_repetition"


def test_scheduler_mixin_terminates_copy_lock_in_with_length_and_spares_peer():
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

    last_reasons: dict[str, FinishReason | None] = {}
    for step in range(1, RUNAWAY_COPY_DRAFT_MAX_CONSECUTIVE_STEPS + 1):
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
                [100 + step, 200 + step, 300 + step],
            ],
            sink_events=None,
        )
        last_reasons = sched.update_from_output(sched_out, runner_out)
        if step < RUNAWAY_COPY_DRAFT_MAX_CONSECUTIVE_STEPS:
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


def test_scheduler_mixin_terminates_structured_tool_loop_with_length():
    sched = _HarnessScheduler(copy_drafts=False)
    so_req = StructuredOutputRequest(
        params=StructuredOutputsParams(structural_tag=_dsml_tool_structural_tag()),
        reasoning_ended=True,
    )
    req = _FakeRequest("tool-loop", structured_output_request=so_req)
    sched.requests["tool-loop"] = req

    pattern = list(range(400, 416))
    repeats = RUNAWAY_TOOL_LOOP_TOKENS // len(pattern) + 40
    finish_reason = _run_repeated_pattern(sched, req, pattern, repeats)
    assert finish_reason == FinishReason.LENGTH
    assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert "tool-loop" in sched.freed


def test_scheduler_mixin_terminates_required_tool_json_schema_loop():
    sched = _HarnessScheduler(copy_drafts=False)
    so_req = StructuredOutputRequest(
        params=StructuredOutputsParams(json=_required_tool_json_schema()),
        reasoning_ended=True,
    )
    req = _FakeRequest("req-tool-json", structured_output_request=so_req)
    sched.requests["req-tool-json"] = req

    pattern = list(range(450, 466))
    repeats = RUNAWAY_TOOL_LOOP_TOKENS // len(pattern) + 40
    finish_reason = _run_repeated_pattern(sched, req, pattern, repeats)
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
def test_non_tool_structured_output_uses_higher_text_threshold(label, params):
    sched = _HarnessScheduler(copy_drafts=False)
    so_req = StructuredOutputRequest(params=params, reasoning_ended=True)
    req = _FakeRequest(f"non-tool-{label}", structured_output_request=so_req)
    assert not is_structured_tool_output_request(req)
    sched.requests[req.request_id] = req

    pattern = list(range(600, 616))
    # 9,000 tokens exceeds tool threshold (8,192) but is well below text threshold (16,384).
    finish_reason = _run_repeated_pattern(sched, req, pattern, 9000 // len(pattern))
    assert finish_reason is None
    assert req.status == RequestStatus.RUNNING
    assert req.request_id not in sched.freed


def test_structured_tool_request_in_reasoning_phase_uses_text_threshold_until_reasoning_ends():
    sched = _HarnessScheduler(copy_drafts=False)
    so_req = StructuredOutputRequest(
        params=StructuredOutputsParams(structural_tag=_dsml_tool_structural_tag()),
        reasoning_ended=False,
    )
    req = _FakeRequest("thinking-tool", structured_output_request=so_req)
    sched.requests["thinking-tool"] = req

    pattern = list(range(700, 716))
    assert _run_repeated_pattern(sched, req, pattern, 9000 // len(pattern)) is None
    assert req.status == RequestStatus.RUNNING

    so_req.reasoning_ended = True
    finish_reason = _run_repeated_pattern(sched, req, pattern, 40)
    assert finish_reason == FinishReason.LENGTH
    assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED


def test_auto_tool_or_response_format_still_trips_at_tool_threshold_after_dsml_marker():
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

    pattern = list(range(650, 666))
    assert (
        _run_repeated_pattern(sched, req, [DEEPSEEK_V41_DSML_ATOM_TOKEN_ID], 1) is None
    )
    finish_reason = _run_repeated_pattern(
        sched, req, pattern, RUNAWAY_TOOL_LOOP_TOKENS // len(pattern) + 40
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
def test_long_file_copy_and_edited_copy_and_double_copy_finish_while_triple_copy_stops(
    sink: bool,
):
    sched = _HarnessScheduler(sink_rejection=sink)
    req = _FakeRequest("file")
    sched.requests["file"] = req
    body = list(range(2000, 5100))  # 3,100 tokens (100 full copy steps)
    req.prompt_token_ids = [44, 45] + body
    req.output_token_ids.extend([DEEPSEEK_V41_DSML_ATOM_TOKEN_ID, 100, 101])
    # First copy finishes.
    assert _full_copy(sched, req, body) is None
    # Second identical copy (file asked for twice) also finishes (< 3 cycles).
    assert _full_copy(sched, req, body) is None
    # Third identical copy completes 3 exact cycles and stops at step 300.
    assert _full_copy(sched, req, body) == FinishReason.LENGTH

    # Edited copy (one renamed token inside a 6,200-token copied file) finishes cleanly.
    edited_req = _FakeRequest("edited")
    sched.requests["edited"] = edited_req
    edited = list(range(10_000, 16_200))
    edited_req.prompt_token_ids = edited.copy()
    edited[1025] = 99999
    assert _full_copy(sched, edited_req, edited) is None
