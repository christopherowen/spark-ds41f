# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounds on silent buffering inside DeepSeek V4.1 DSML tool-call states.

An unclosed or malformed DSML tool-call stream must terminate with a structured
``GenerationError`` once silently buffered characters exceed the configured cap,
instead of swallowing hundreds of thousands of tokens while emitting zero SSE
deltas. Legitimate large ``string="true"`` tool calls that actively stream
deltas remain unbounded.
"""

from __future__ import annotations

import json

import pytest

import vllm.parser.deepseek_v41 as v41mod
from tests.parser.engine.replay_harness import (
    MockTokenizer,
    _test_request,
    collect_output,
    replay_streaming,
)
from vllm.exceptions import GenerationError
from vllm.parser.parser_manager import ParserManager
from vllm.tool_parsers.deepseekv41_engine_tool_parser import (
    DeepSeekV41EngineToolParser,
)

ATOM = "｜DSML｜"
ATOM_ID = 128825
G = "\x00"

WRITE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    }
]


def _tokenize_blocks(blocks: list[str]):
    """Build a MockTokenizer and multi-char token stream from template blocks.

    Each occurrence of ``G`` emits the genuine DSML atom token ``ATOM_ID``;
    every other block is tokenized into fixed-size ordinary chunks so tests can
    stream tens of kilobytes quickly without per-character overhead.
    """
    vocab = {ATOM: ATOM_ID, "<think>": 50, "</think>": 51}
    tokens: list[tuple[int, str]] = []
    next_id = 1000
    for block in blocks:
        parts = block.split(G)
        for idx, part in enumerate(parts):
            if idx > 0:
                tokens.append((ATOM_ID, ATOM))
            if part:
                # Split into 32-char pieces to exercise incremental streaming.
                for off in range(0, len(part), 32):
                    piece = part[off : off + 32]
                    tokens.append((next_id, piece))
                    next_id += 1
    tokenizer = MockTokenizer(vocab, tokens)
    tokenizer._special_ids = {50, 51}
    tokenizer._all_special_tokens = ["<think>", "</think>"]
    return tokenizer, tokens


def _parser_for(tokenizer, thinking: bool = False):
    cls = ParserManager.get_parser(
        tool_parser_name="deepseek_v41",
        reasoning_parser_name="deepseek_v41",
        enable_auto_tools=True,
    )
    assert cls is not None
    return cls(tokenizer, WRITE_TOOLS, chat_template_kwargs={"thinking": thinking})


def _stream_until_error(blocks: list[str], *, chunk_size: int = 1):
    """Feed streaming chunks until GenerationError is raised.

    Returns ``(exc, chars_fed_after_prefix, total_chars_fed)``.
    """
    tokenizer, tokens = _tokenize_blocks(blocks)
    parser = _parser_for(tokenizer, thinking=False)
    req = _test_request(tools=WRITE_TOOLS)
    prompt_ids = [51]
    fed_chars = 0
    for i in range(0, len(tokens), chunk_size):
        batch = tokens[i : i + chunk_size]
        delta_text = "".join(t for _, t in batch)
        delta_ids = [tid for tid, _ in batch]
        fed_chars += len(delta_text)
        try:
            parser.parse_delta(
                delta_text,
                delta_ids,
                req,
                prompt_token_ids=prompt_ids,
                finished=(i + chunk_size >= len(tokens)),
            )
        except GenerationError as exc:
            return exc, fed_chars
    pytest.fail("Expected GenerationError before stream exhausted")


def test_cap_constants_are_positive_and_ordered():
    assert v41mod.MAX_SILENT_TOOL_BUFFER_CHARS > 0
    assert v41mod.MAX_SILENT_TOOL_ARGS_CHARS >= v41mod.MAX_SILENT_TOOL_BUFFER_CHARS


def test_unclosed_tool_name_terminates_within_cap():
    cap = v41mod.MAX_SILENT_TOOL_BUFFER_CHARS
    sentinel = "SECRET_TOOL_NAME_PAYLOAD_"
    filler = sentinel * ((cap // len(sentinel)) + 20)
    prefix = f"<{G} calls>\n<{G} invoke name=\""
    exc, fed_chars = _stream_until_error([prefix, filler])
    assert "TOOL_NAME" in str(exc)
    assert sentinel not in str(exc)
    assert fed_chars <= len(prefix.replace(G, ATOM)) + cap + 64


def test_unclosed_tool_preamble_whitespace_terminates_within_cap():
    cap = v41mod.MAX_SILENT_TOOL_BUFFER_CHARS
    prefix = f"<{G} calls>"
    filler = " \n" * (cap + 128)
    exc, fed_chars = _stream_until_error([prefix, filler])
    assert "TOOL_PREAMBLE" in str(exc)
    assert fed_chars <= len(prefix.replace(G, ATOM)) + cap + 64


def test_unclosed_tool_between_whitespace_terminates_within_cap():
    cap = v41mod.MAX_SILENT_TOOL_BUFFER_CHARS
    prefix = (
        f"<{G} calls>\n<{G} invoke name=\"write\">\n"
        f"<{G} parameter name=\"path\" string=\"true\">a.txt</{G} parameter>\n"
        f"<{G} parameter name=\"content\" string=\"true\">ok</{G} parameter>\n"
        f"</{G} invoke>"
    )
    filler = "\n " * (cap + 128)
    exc, fed_chars = _stream_until_error([prefix, filler])
    assert "TOOL_BETWEEN" in str(exc)
    assert fed_chars <= len(prefix.replace(G, ATOM)) + cap + 64


def test_unclosed_param_head_terminates_within_cap():
    cap = v41mod.MAX_SILENT_TOOL_BUFFER_CHARS
    sentinel = "UNCLOSED_PARAM_HEAD_LOOP_"
    filler = sentinel * ((cap // len(sentinel)) + 20)
    prefix = f"<{G} calls>\n<{G} invoke name=\"write\">\n<{G} parameter name=\"content\""
    exc, fed_chars = _stream_until_error([prefix, filler])
    assert "PARAM_HEAD" in str(exc)
    assert sentinel not in str(exc)
    assert fed_chars <= len(prefix.replace(G, ATOM)) + cap + 128


def test_repeated_unclosed_param_start_does_not_reset_param_head_cap():
    cap = v41mod.MAX_SILENT_TOOL_BUFFER_CHARS
    prefix = f"<{G} calls>\n<{G} invoke name=\"write\">\n"
    repeated_head = f"<{G} parameter name=\"content\" "
    blocks = [prefix] + [repeated_head] * ((cap // len(repeated_head)) + 40)
    exc, fed_chars = _stream_until_error(blocks)
    assert "PARAM_HEAD" in str(exc)
    assert fed_chars <= len(prefix.replace(G, ATOM)) + cap + 128


def test_unclosed_headless_parameter_stream_terminates_within_cap():
    cap = v41mod.MAX_SILENT_TOOL_BUFFER_CHARS
    sentinel = "HEADLESS_RUNAWAY_CHUNK_"
    filler = sentinel * ((cap // len(sentinel)) + 20)
    prefix = f"<{G} parameter name=\"path\" string=\"true\">"
    exc, fed_chars = _stream_until_error([prefix, filler])
    assert "headless_parameter" in str(exc)
    assert sentinel not in str(exc)
    assert fed_chars <= len(prefix.replace(G, ATOM)) + cap + 128


def test_held_closer_whitespace_overflow_terminates_within_cap():
    cap = v41mod.MAX_SILENT_TOOL_BUFFER_CHARS
    spaces = " " * (cap + 1)
    tail_text = "after-long-whitespace"
    expected_content = f"partial</{ATOM} invoke>{spaces}{tail_text}"
    blocks = [
        f"<{G} calls>\n<{G} invoke name=\"write\">\n"
        f"<{G} parameter name=\"path\" string=\"true\">a.txt</{G} parameter>\n"
        f"<{G} parameter name=\"content\" string=\"true\">partial"
        f"</{G} invoke>",
        spaces,
        tail_text,
        f"</{G} parameter>\n</{G} invoke>\n</{G} calls>",
    ]
    tok, tokens = _tokenize_blocks(blocks)
    parser = _parser_for(tok, thinking=False)
    req = _test_request(tools=WRITE_TOOLS)
    deltas = []
    emitted_during_spaces = False
    seen_chars = 0
    spaces_end = len(blocks[0].replace(G, ATOM)) + len(spaces)
    for idx, (tid, piece) in enumerate(tokens):
        seen_chars += len(piece)
        d = parser.parse_delta(
            piece,
            [tid],
            req,
            prompt_token_ids=[51],
            finished=(idx == len(tokens) - 1),
        )
        if d is not None:
            deltas.append(d)
            if (
                seen_chars <= spaces_end
                and d.tool_calls
                and d.tool_calls[0].function
                and d.tool_calls[0].function.arguments
                and "invoke>" in d.tool_calls[0].function.arguments
            ):
                emitted_during_spaces = True
    assert emitted_during_spaces
    out = collect_output(deltas)
    assert len(out.tool_calls) == 1
    assert json.loads(out.tool_calls[0]["arguments"]) == {
        "path": "a.txt",
        "content": expected_content,
    }


def test_unclosed_bare_parameter_in_tool_args_terminates_within_cap():
    # A bare parameter (no string="true") holds back streaming deltas while
    # waiting for a closing delimiter; an unclosed loop must fail within the
    # silent TOOL_ARGS cap rather than buffering indefinitely.
    cap = v41mod.MAX_SILENT_TOOL_ARGS_CHARS
    sentinel = "BARE_PARAM_LOOP_TEXT_"
    filler = sentinel * ((cap // len(sentinel)) + 20)
    prefix = (
        f"<{G} calls>\n<{G} invoke name=\"write\">\n"
        f"<{G} parameter name=\"content\">"
    )
    exc, fed_chars = _stream_until_error([prefix, filler])
    assert "TOOL_ARGS" in str(exc)
    assert sentinel not in str(exc)
    assert fed_chars <= len(prefix.replace(G, ATOM)) + cap + 128


def test_engine_tool_parser_streaming_adapter_also_enforces_cap():
    cap = v41mod.MAX_SILENT_TOOL_BUFFER_CHARS
    prefix = f"<{G} calls>\n<{G} invoke name=\""
    filler = "x" * (cap + 512)
    tokenizer, tokens = _tokenize_blocks([prefix, filler])
    req = _test_request(tools=WRITE_TOOLS)
    tp = DeepSeekV41EngineToolParser(
        tokenizer, req.tools, chat_template_kwargs={"thinking": False}
    )
    prev_text = ""
    prev_ids: list[int] = []
    fed = 0
    with pytest.raises(GenerationError, match="TOOL_NAME"):
        for tid, piece in tokens:
            cur_ids = prev_ids + [tid]
            cur_text = prev_text + piece
            fed += len(piece)
            tp.extract_tool_calls_streaming(
                prev_text, cur_text, piece, prev_ids, cur_ids, [tid], req
            )
            prev_text, prev_ids = cur_text, cur_ids
    assert fed <= len(prefix.replace(G, ATOM)) + cap + 64


def test_large_streaming_string_tool_call_above_cap_still_succeeds():
    # Legitimate large string="true" tool arguments stream SSE deltas on every
    # chunk and must not be tripped by the silent-buffering caps.
    large_body = "line of legitimate file content\n" * 1200  # ~38.4 KiB
    assert len(large_body) > 2 * v41mod.MAX_SILENT_TOOL_ARGS_CHARS
    blocks = [
        f"<{G} calls>\n<{G} invoke name=\"write\">\n"
        f"<{G} parameter name=\"path\" string=\"true\">big.txt</{G} parameter>\n"
        f"<{G} parameter name=\"content\" string=\"true\">",
        large_body,
        f"</{G} parameter>\n</{G} invoke>\n</{G} calls>",
    ]
    tokenizer, tokens = _tokenize_blocks(blocks)
    output = collect_output(
        replay_streaming(
            _parser_for(tokenizer, thinking=False),
            tokens,
            chunk_size=1,
            finished_on_last=True,
            tools=WRITE_TOOLS,
            prompt_token_ids=[51],
        )
    )
    assert len(output.tool_calls) == 1
    assert output.tool_calls[0]["name"] == "write"
    assert json.loads(output.tool_calls[0]["arguments"]) == {
        "path": "big.txt",
        "content": large_body,
    }


def test_bounded_headless_recovery_within_cap_still_succeeds():
    blocks = [
        f"<{G} parameter name=\"path\" string=\"true\">notes.md</{G} parameter>\n"
        f"<{G} parameter name=\"content\" string=\"true\">hello world</{G} parameter>\n"
        f"</{G} invoke>\n</{G} calls>"
    ]
    tokenizer, tokens = _tokenize_blocks(blocks)
    output = collect_output(
        replay_streaming(
            _parser_for(tokenizer, thinking=False),
            tokens,
            chunk_size=1,
            finished_on_last=True,
            tools=WRITE_TOOLS,
            prompt_token_ids=[51],
        )
    )
    assert len(output.tool_calls) == 1
    assert output.tool_calls[0]["name"] == "write"
    assert json.loads(output.tool_calls[0]["arguments"]) == {
        "path": "notes.md",
        "content": "hello world",
    }
def test_large_streaming_json_object_tool_call_above_cap_succeeds():
    # With incremental JSON object/array streaming active, a >32 KiB
    # string="false" JSON object emits SSE deltas as it is written and must not
    # trip MAX_SILENT_TOOL_ARGS_CHARS.
    large_body = "line of legitimate structured payload text\n" * 900  # ~38.7 KiB
    assert len(large_body) > 2 * v41mod.MAX_SILENT_TOOL_ARGS_CHARS
    payload = {"doc": {"title": "report", "body": large_body}}
    raw_json = json.dumps(payload["doc"], ensure_ascii=False)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "write",
                "parameters": {
                    "type": "object",
                    "properties": {"doc": {"type": "object"}},
                    "required": ["doc"],
                },
            },
        }
    ]
    blocks = [
        f"<{G} calls>\n<{G} invoke name=\"write\">\n"
        f"<{G} parameter name=\"doc\" string=\"false\">",
        raw_json,
        f"</{G} parameter>\n</{G} invoke>\n</{G} calls>",
    ]
    tokenizer, tokens = _tokenize_blocks(blocks)
    cls = ParserManager.get_parser(
        tool_parser_name="deepseek_v41",
        reasoning_parser_name="deepseek_v41",
        enable_auto_tools=True,
    )
    parser = cls(tokenizer, tools, chat_template_kwargs={"thinking": False})
    output = collect_output(
        replay_streaming(
            parser,
            tokens,
            chunk_size=1,
            finished_on_last=True,
            tools=tools,
            prompt_token_ids=[51],
        )
    )
    assert len(output.tool_calls) == 1
    assert output.tool_calls[0]["name"] == "write"
    assert json.loads(output.tool_calls[0]["arguments"]) == payload
