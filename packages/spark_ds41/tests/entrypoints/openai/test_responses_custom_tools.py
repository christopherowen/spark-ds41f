# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for Responses API CustomTool and OpenResponses normalization."""

from __future__ import annotations

import pytest
from openai.types.responses import (
    CustomTool,
    FunctionTool,
    ResponseCustomToolCall,
    ResponseFunctionToolCall,
    ToolChoiceCustom,
)
from openai.types.responses.response_output_message import ResponseOutputMessage
from pydantic import ValidationError

from vllm.entrypoints.generate.base.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    FunctionCall,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.entrypoints.openai.responses.streaming_events import (
    SimpleStreamingEventProcessor,
    _StateType,
    split_delta,
)
from vllm.exceptions import VLLMValidationError


def _make_tool_call(
    index: int,
    name: str | None = None,
    arguments: str | None = None,
    call_id: str | None = None,
) -> DeltaToolCall:
    return DeltaToolCall(
        id=call_id,
        index=index,
        function=DeltaFunctionCall(name=name, arguments=arguments),
    )


def _run_processor(
    processor: SimpleStreamingEventProcessor, delta_message: DeltaMessage
) -> list:
    events = []
    for dm in split_delta(delta_message):
        target_state, tool_call = processor.resolve_target_state(dm)
        if target_state == _StateType.NONE:
            continue
        if processor.needs_transition(target_state, tool_call):
            events.extend(processor.close_current())
            events.extend(processor.open(target_state, tool_call))
        events.extend(processor.emit_delta(dm, None))
    return events


def test_custom_tool_grammar_format_rejected_and_text_accepted() -> None:
    from vllm.entrypoints.openai.responses.utils import extract_function_tool_names

    grammar = {"type": "grammar", "syntax": "lark", "definition": 'start: "pwd"'}
    grammar_req = ResponsesRequest(
        input="hi",
        tools=[{"type": "custom", "name": "emit", "format": grammar}],
    )
    assert grammar_req.tools is not None and grammar_req.tools[0].type == "custom"
    assert extract_function_tool_names(grammar_req.tools) == frozenset({"emit"})

    with pytest.raises(ValidationError):
        ResponsesRequest(
            input="hi",
            tools=[
                {
                    "type": "custom",
                    "name": "emit",
                    "format": {"type": "grammar", "syntax": "invalid", "definition": "x"},
                }
            ],
        )

    request = ResponsesRequest(
        input="hi",
        tools=[{"type": "custom", "name": "emit", "format": {"type": "text"}}],
        tool_choice={"type": "custom", "name": "emit"},
    )
    assert request.tools is not None and request.tools[0].type == "custom"
    assert extract_function_tool_names(request.tools) == frozenset({"emit"})

    with pytest.raises(VLLMValidationError):
        ResponsesRequest(
            input="hi",
            tools=[{"type": "custom", "name": "emit"}],
            tool_choice={"type": "custom", "name": "missing"},
        )


@pytest.mark.parametrize(
    "tools",
    [
        "abc",
        {"type": "custom"},
        [None],
        [{"type": "custom", "name": "x", "format": "text"}],
    ],
)
def test_malformed_tools_rejected_by_field_validation(tools) -> None:
    with pytest.raises(ValidationError):
        ResponsesRequest(input="hi", tools=tools)


def test_custom_tool_output_and_codex_compaction_replay() -> None:
    from vllm.entrypoints.openai.responses.utils import (
        build_response_output_items,
        construct_chat_messages_with_tool_call,
    )

    tools = [
        CustomTool(type="custom", name="apply_patch", format={"type": "text"}),
        FunctionTool(
            type="function", name="get_weather", parameters={}, strict=None
        ),
    ]
    custom, function = build_response_output_items(
        reasoning=None,
        content=None,
        tool_calls=[
            FunctionCall(
                id="call_1",
                name="apply_patch",
                arguments='{"input": "*** Begin Patch\\n*** End Patch"}',
            ),
            FunctionCall(
                id="call_2", name="get_weather", arguments='{"city": "Paris"}'
            ),
        ],
        tools=tools,
    )
    assert isinstance(custom, ResponseCustomToolCall)
    assert (custom.call_id, custom.input) == (
        "call_1",
        "*** Begin Patch\n*** End Patch",
    )
    assert custom.id.startswith("ctc_")
    assert isinstance(function, ResponseFunctionToolCall)
    assert function.arguments == '{"city": "Paris"}'

    # Exact #1206 Codex multi-turn custom_tool_call + custom_tool_call_output history
    req = ResponsesRequest.model_validate(
        {
            "model": "deepseek-v41",
            "tools": [{"type": "custom", "name": "apply_patch"}],
            "input": [
                {"role": "user", "content": "Patch the file"},
                {
                    "type": "reasoning",
                    "summary": [],
                    "encrypted_content": None,
                },
                {
                    "type": "custom_tool_call",
                    "call_id": "call_patch_1",
                    "name": "apply_patch",
                    "input": "*** Begin Patch\n*** End Patch",
                },
                {
                    "type": "custom_tool_call_output",
                    "call_id": "call_patch_1",
                    "output": "Success. Updated 1 file.",
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Done."}],
                },
                {"role": "user", "content": "Next step"},
            ],
        }
    )
    assert isinstance(req.input, list)
    messages = construct_chat_messages_with_tool_call(req.input)
    assert messages == [
        {"role": "user", "content": "Patch the file"},
        {
            "role": "assistant",
            "reasoning": "",
            "tool_calls": [
                {
                    "id": "call_patch_1",
                    "type": "function",
                    "function": {
                        "name": "apply_patch",
                        "arguments": '{"input": "*** Begin Patch\\n*** End Patch"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": "Success. Updated 1 file.",
            "tool_call_id": "call_patch_1",
        },
        {"role": "assistant", "content": "Done."},
        {"role": "user", "content": "Next step"},
    ]


def test_decode_custom_tool_input_and_prefix() -> None:
    from vllm.entrypoints.openai.responses.utils import (
        decode_custom_tool_input,
        decode_custom_tool_input_prefix,
    )

    assert decode_custom_tool_input('{"input": "pwd"}') == "pwd"
    assert decode_custom_tool_input('{"cmd": "pwd"}') == '{"cmd": "pwd"}'
    assert decode_custom_tool_input('{"input": 7}') == '{"input": 7}'
    assert decode_custom_tool_input("pwd") == "pwd"

    assert decode_custom_tool_input_prefix('{"inp') == ""
    assert decode_custom_tool_input_prefix('{"input": "ls \\"dir') == 'ls "dir'
    assert decode_custom_tool_input_prefix('{"input": "a\\') == "a"
    assert decode_custom_tool_input_prefix('{"input": "\\ud83d') == ""
    assert (
        decode_custom_tool_input_prefix('{"input": "\\ud83d\\ude00!"}')
        == "\U0001f600!"
    )


def test_custom_tool_streaming_events_and_function_call_invariance() -> None:
    # Custom tool streams response.custom_tool_call_input.{delta,done}
    processor = SimpleStreamingEventProcessor(
        tools=[CustomTool(type="custom", name="emit_command")]
    )
    events = _run_processor(
        processor,
        DeltaMessage(
            tool_calls=[
                _make_tool_call(0, name="emit_command", arguments='{"input": "ls ')
            ]
        ),
    )
    events += _run_processor(
        processor,
        DeltaMessage(tool_calls=[_make_tool_call(0, arguments='-la \\"x\\""}')]),
    )
    events += processor.close_current()
    assert [e.type for e in events] == [
        "response.output_item.added",
        "response.custom_tool_call_input.delta",
        "response.custom_tool_call_input.delta",
        "response.custom_tool_call_input.done",
        "response.output_item.done",
    ]
    done = events[-1].item
    assert isinstance(done, ResponseCustomToolCall)
    assert done.input == 'ls -la "x"'
    assert "".join(e.delta for e in events[1:3]) == done.input
    assert events[3].input == done.input
    assert done.id.startswith("ctc_")

    # Unrelated keys before "input" do not leak into deltas.
    p2 = SimpleStreamingEventProcessor(
        tools=[CustomTool(type="custom", name="emit_command")]
    )
    e2 = _run_processor(
        p2,
        DeltaMessage(
            tool_calls=[_make_tool_call(0, name="emit_command", arguments='{"a": "xy"')]
        ),
    )
    e2 += _run_processor(
        p2,
        DeltaMessage(tool_calls=[_make_tool_call(0, arguments=', "input": "hello"}')]),
    )
    e2 += p2.close_current()
    assert (
        "".join(
            e.delta for e in e2 if e.type == "response.custom_tool_call_input.delta"
        )
        == "hello"
    )

    # Non-extension final payload resends authoritative payload on close.
    p3 = SimpleStreamingEventProcessor(
        tools=[CustomTool(type="custom", name="emit_command")]
    )
    p3.state.current_state = _StateType.TOOL_CALL
    p3.state.tool_call_is_custom = True
    p3.state.tool_call_payload = "xy"
    p3.state.accumulated_text = '{"a": "xy", "input": "hello"}'
    e3 = p3.close_current()
    assert [
        e.delta for e in e3 if e.type == "response.custom_tool_call_input.delta"
    ] == ["hello"]
    assert e3[-1].item.input == "hello"

    # Regular function tool without deltas keeps 19f2c20ed4d6 shape (no empty arguments.done).
    p4 = SimpleStreamingEventProcessor()
    e4 = _run_processor(
        p4, DeltaMessage(tool_calls=[_make_tool_call(0, name="noop")])
    )
    e4 += p4.close_current()
    assert [e.type for e in e4] == [
        "response.output_item.added",
        "response.output_item.done",
    ]


def test_tool_schema_helpers_and_openresponses_normalization() -> None:
    from vllm.entrypoints.openai.responses.utils import (
        _construct_message_from_response_item,
    )
    from vllm.tool_parsers.structural_tag_registry import (
        _dump_tool_choice_for_xgrammar,
        _dump_tool_for_xgrammar,
    )
    from vllm.tool_parsers.utils import (
        custom_tool_parameters,
        find_tool_name,
        find_tool_properties,
        get_json_schema_from_tools,
        iter_response_function_tool_dicts,
    )

    tool = CustomTool(type="custom", name="emit_command", description="Emit")
    [tool_dict] = iter_response_function_tool_dicts([tool])
    assert {k: v for k, v in tool_dict.items() if v is not None} == {
        "type": "function",
        "name": "emit_command",
        "description": "Emit",
        "parameters": custom_tool_parameters(),
    }
    assert find_tool_name([tool], "emit_command") is True
    assert (
        find_tool_properties([tool], "emit_command")
        == custom_tool_parameters()["properties"]
    )
    assert (
        get_json_schema_from_tools(
            ToolChoiceCustom(type="custom", name="emit_command"), [tool]
        )
        == custom_tool_parameters()
    )
    dumped_tool = _dump_tool_for_xgrammar(tool)
    assert dumped_tool["type"] == "function"
    assert dumped_tool["function"]["name"] == "emit_command"
    assert _dump_tool_choice_for_xgrammar(
        ToolChoiceCustom(type="custom", name="emit_command")
    ) == {"type": "function", "function": {"name": "emit_command"}}

    # Typeless assistant message without id/status survives OpenResponses normalization.
    req = ResponsesRequest.model_validate(
        {
            "input": [
                {
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "hi"}],
                }
            ]
        }
    )
    assert isinstance(req.input, list) and len(req.input) == 1
    assert isinstance(req.input[0], ResponseOutputMessage)
    assert req.input[0].content[0].text == "hi"

    # Empty ResponseOutputMessage.content does not crash message construction.
    empty_msg = ResponseOutputMessage(
        id="msg_empty",
        content=[],
        role="assistant",
        status="completed",
        type="message",
    )
    assert _construct_message_from_response_item(empty_msg) == {
        "role": "assistant",
        "content": "",
    }
