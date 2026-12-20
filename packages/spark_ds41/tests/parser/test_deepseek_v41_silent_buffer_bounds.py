# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounds on silent buffering inside DeepSeek V4.1 DSML tool-call states.

An unclosed or malformed DSML tool-call stream must terminate with a structured
``GenerationError`` once silently buffered characters exceed the configured cap,
instead of swallowing hundreds of thousands of tokens while emitting zero SSE
deltas. Legitimate large ``string="true"`` tool calls actively stream deltas,
and legitimate large ``string="false"`` JSON arguments (e.g. arrays/objects
crossing ``MAX_SILENT_TOOL_ARGS_CHARS``) complete up to
``MAX_SILENT_HELD_ARG_CHARS``.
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
    },
    {
        "type": "function",
        "function": {
            "name": "batch",
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {"type": "array"},
                    "meta": {"type": "object"},
                    "count": {"type": "integer"},
                },
                "required": ["items"],
            },
        },
    },
]


def _tokenize_blocks(blocks: list[str], *, piece_size: int = 32):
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
                for off in range(0, len(part), piece_size):
                    piece = part[off : off + piece_size]
                    tokens.append((next_id, piece))
                    next_id += 1
    tokenizer = MockTokenizer(vocab, tokens)
    tokenizer._special_ids = {50, 51}
    tokenizer._all_special_tokens = ["<think>", "</think>"]
    return tokenizer, tokens


def _tokenize_raw_pieces(pieces: list[str]):
    """Build a MockTokenizer where each list element is emitted as one token,
    splitting only on ``G`` (the genuine DSML atom)."""
    vocab = {ATOM: ATOM_ID, "<think>": 50, "</think>": 51}
    tokens: list[tuple[int, str]] = []
    next_id = 1000
    for block in pieces:
        parts = block.split(G)
        for idx, part in enumerate(parts):
            if idx > 0:
                tokens.append((ATOM_ID, ATOM))
            if part:
                tokens.append((next_id, part))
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

    Returns ``(exc, total_chars_fed)``.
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
    assert v41mod.MAX_SILENT_HELD_ARG_CHARS > v41mod.MAX_SILENT_TOOL_ARGS_CHARS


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


def test_param_head_gt_inside_quoted_attribute_keeps_counting():
    # A `>` inside an unclosed quoted attribute (e.g. `name="x>`) must NOT
    # clear the PARAM_HEAD counter; the 8,192-char structural cap still fires.
    cap = v41mod.MAX_SILENT_TOOL_BUFFER_CHARS
    sentinel = "QUOTED_GT_LOOP_"
    filler = sentinel * ((cap // len(sentinel)) + 40)
    prefix = f"<{G} calls>\n<{G} invoke name=\"write\">\n<{G} parameter name=\"x>"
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


def test_held_closer_lookahead_releases_within_cap_and_preserves_literal_recovery():
    # Held closer lookahead must stay bounded to MAX_SILENT_TOOL_BUFFER_CHARS
    # without breaking literal closer recovery in long string arguments, whether
    # the 8,193 spaces arrive split across chunks or in the same chunk as the
    # following non-whitespace text.
    spaces = " " * (v41mod.MAX_SILENT_TOOL_BUFFER_CHARS + 1)
    tail_text = "after-long-whitespace"
    expected_content = f"partial</{ATOM} invoke>{spaces}{tail_text}"

    # 1) Spaces split across many small chunks, then non-whitespace text, then closers.
    split_blocks = [
        f"<{G} calls>\n<{G} invoke name=\"write\">\n"
        f"<{G} parameter name=\"path\" string=\"true\">a.txt</{G} parameter>\n"
        f"<{G} parameter name=\"content\" string=\"true\">partial"
        f"</{G} invoke>",
        spaces,
        tail_text,
        f"</{G} parameter>\n</{G} invoke>\n</{G} calls>",
    ]
    tok_split, tokens_split = _tokenize_blocks(split_blocks, piece_size=32)
    parser_split = _parser_for(tok_split, thinking=False)
    req = _test_request(tools=WRITE_TOOLS)

    # Verify lookahead releases deltas before the spaces finish (no unbounded
    # silent buffering in _v41_held_ws).
    deltas_split = []
    emitted_during_spaces = False
    seen_chars = 0
    spaces_end = len(split_blocks[0].replace(G, ATOM)) + len(spaces)
    for idx, (tid, piece) in enumerate(tokens_split):
        seen_chars += len(piece)
        d = parser_split.parse_delta(
            piece,
            [tid],
            req,
            prompt_token_ids=[51],
            finished=(idx == len(tokens_split) - 1),
        )
        if d is not None:
            deltas_split.append(d)
            if (
                seen_chars <= spaces_end
                and d.tool_calls
                and d.tool_calls[0].function
                and d.tool_calls[0].function.arguments
                and "invoke>" in d.tool_calls[0].function.arguments
            ):
                emitted_during_spaces = True

    assert emitted_during_spaces
    out_split = collect_output(deltas_split)
    assert len(out_split.tool_calls) == 1
    assert json.loads(out_split.tool_calls[0]["arguments"]) == {
        "path": "a.txt",
        "content": expected_content,
    }

    # 2) Same argument with all 8,193 spaces + following text in one text item.
    merged_pieces = [
        f"<{G} calls>\n<{G} invoke name=\"write\">\n"
        f"<{G} parameter name=\"path\" string=\"true\">a.txt</{G} parameter>\n"
        f"<{G} parameter name=\"content\" string=\"true\">partial",
        f"</{G} invoke>",
        spaces + tail_text,
        f"</{G} parameter>\n</{G} invoke>\n</{G} calls>",
    ]
    tok_merged, tokens_merged = _tokenize_raw_pieces(merged_pieces)
    out_merged = collect_output(
        replay_streaming(
            _parser_for(tok_merged, thinking=False),
            tokens_merged,
            chunk_size=1,
            finished_on_last=True,
            tools=WRITE_TOOLS,
            prompt_token_ids=[51],
        )
    )
    assert len(out_merged.tool_calls) == 1
    assert json.loads(out_merged.tool_calls[0]["arguments"]) == {
        "path": "a.txt",
        "content": expected_content,
    }


def test_held_closer_in_unclosed_bare_parameter_still_terminates_within_cap():
    # In a non-streaming bare parameter, releasing a held closer after
    # MAX_SILENT_TOOL_BUFFER_CHARS still produces zero SSE deltas and must
    # terminate within MAX_SILENT_TOOL_ARGS_CHARS.
    cap = v41mod.MAX_SILENT_TOOL_ARGS_CHARS
    prefix = (
        f"<{G} calls>\n<{G} invoke name=\"write\">\n"
        f"<{G} parameter name=\"content\">partial"
        f"</{G} invoke>"
    )
    filler = " \n" * (cap + 128)
    exc, fed_chars = _stream_until_error([prefix, filler])
    assert "TOOL_ARGS" in str(exc)
    assert fed_chars <= len(prefix.replace(G, ATOM)) + cap + 128


def test_unclosed_bare_parameter_in_tool_args_terminates_within_cap():
    # A bare parameter (no string="true") with non-JSON text holds back
    # streaming deltas while waiting for a closing delimiter; an unclosed loop
    # must fail within MAX_SILENT_TOOL_ARGS_CHARS rather than buffering
    # indefinitely.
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


def test_malformed_json_in_string_false_terminates_at_args_cap():
    cap = v41mod.MAX_SILENT_TOOL_ARGS_CHARS
    sentinel = "MALFORMED_JSON_BODY_"
    filler = "[1, 2, " + sentinel * ((cap // len(sentinel)) + 20)
    prefix = (
        f"<{G} calls>\n<{G} invoke name=\"batch\">\n"
        f"<{G} parameter name=\"items\" string=\"false\">"
    )
    exc, fed_chars = _stream_until_error([prefix, filler])
    assert "TOOL_ARGS" in str(exc)
    assert sentinel not in str(exc)
    assert fed_chars <= len(prefix.replace(G, ATOM)) + cap + 128


def test_pathological_json_nesting_in_string_false_terminates_at_args_cap():
    cap = v41mod.MAX_SILENT_TOOL_ARGS_CHARS
    filler = "[" * (cap + 512)
    prefix = (
        f"<{G} calls>\n<{G} invoke name=\"batch\">\n"
        f"<{G} parameter name=\"items\" string=\"false\">"
    )
    exc, fed_chars = _stream_until_error([prefix, filler])
    assert "TOOL_ARGS" in str(exc)
    assert fed_chars <= len(prefix.replace(G, ATOM)) + cap + 128


def test_runaway_valid_json_loop_terminates_at_held_outer_cap():
    # Even a syntactically valid infinite held JSON argument (for example an
    # object whose duplicate key disables incremental container streaming, or
    # when VLLM_DSV41_STREAM_JSON_VALUES=0) must still be stopped by the hard
    # outer bound MAX_SILENT_HELD_ARG_CHARS (well below the 900s / ~360k-token
    # incident).
    outer_cap = v41mod.MAX_SILENT_HELD_ARG_CHARS
    elem = '"repeat_item",'
    filler = '{"k":1,"k":2,"items":[' + elem * ((outer_cap // len(elem)) + 64)
    prefix = (
        f"<{G} calls>\n<{G} invoke name=\"batch\">\n"
        f"<{G} parameter name=\"items\" string=\"false\">"
    )
    exc, fed_chars = _stream_until_error([prefix, filler])
    assert "TOOL_ARGS" in str(exc)
    assert str(outer_cap) in str(exc)
    assert "repeat_item" not in str(exc)
    assert fed_chars <= len(prefix.replace(G, ATOM)) + outer_cap + 256


def test_valid_large_json_array_above_args_cap_completes_parse_delta_and_streaming():
    # Regression for valid large string="false" JSON arguments exceeding
    # MAX_SILENT_TOOL_ARGS_CHARS (16,384) delivered in small chunks: must
    # complete intact in both parse_delta and extract_tool_calls_streaming.
    items = [
        {"id": i, "label": f"record-{i:04d}", "ok": (i % 2 == 0), "score": i * 0.25}
        for i in range(400)
    ]
    items_json = json.dumps(items, ensure_ascii=False)
    assert len(items_json) > v41mod.MAX_SILENT_TOOL_ARGS_CHARS + 4096
    assert len(items_json) < v41mod.MAX_SILENT_HELD_ARG_CHARS

    blocks = [
        f"<{G} calls>\n<{G} invoke name=\"batch\">\n"
        f"<{G} parameter name=\"items\" string=\"false\">",
        items_json,
        f"</{G} parameter>\n"
        f"<{G} parameter name=\"count\" string=\"false\">400</{G} parameter>\n"
        f"</{G} invoke>\n</{G} calls>",
    ]

    # 1) parse_delta path with small 16-char chunks.
    tokenizer, tokens = _tokenize_blocks(blocks, piece_size=16)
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
    assert output.tool_calls[0]["name"] == "batch"
    assert json.loads(output.tool_calls[0]["arguments"]) == {
        "items": items,
        "count": 400,
    }

    # 2) extract_tool_calls_streaming adapter path with small 16-char chunks.
    tokenizer2, tokens2 = _tokenize_blocks(blocks, piece_size=16)
    req = _test_request(tools=WRITE_TOOLS)
    tp = DeepSeekV41EngineToolParser(
        tokenizer2, req.tools, chat_template_kwargs={"thinking": False}
    )
    deltas = []
    prev_text = ""
    prev_ids: list[int] = []
    for tid, piece in tokens2:
        cur_ids = prev_ids + [tid]
        cur_text = prev_text + piece
        d = tp.extract_tool_calls_streaming(
            prev_text, cur_text, piece, prev_ids, cur_ids, [tid], req
        )
        if d is not None:
            deltas.append(d)
        prev_text, prev_ids = cur_text, cur_ids
    finish_d = tp._parser_engine.finish_streaming()
    if finish_d is not None:
        deltas.append(finish_d)

    out_tp = collect_output(deltas)
    assert len(out_tp.tool_calls) == 1
    assert out_tp.tool_calls[0]["name"] == "batch"
    assert json.loads(out_tp.tool_calls[0]["arguments"]) == {
        "items": items,
        "count": 400,
    }


def test_valid_large_single_json_object_above_args_cap_completes():
    # Single string="false" JSON object > 16,384 chars with trailing newline
    # between </parameter> and </invoke> (no second parameter).
    meta = {f"key_{i:04d}": {"val": f"payload-{i:04d}", "nums": [i, i + 1]} for i in range(450)}
    meta_json = json.dumps(meta, ensure_ascii=False)
    assert len(meta_json) > v41mod.MAX_SILENT_TOOL_ARGS_CHARS + 4096

    blocks = [
        f"<{G} calls>\n<{G} invoke name=\"batch\">\n"
        f"<{G} parameter name=\"meta\" string=\"false\">",
        meta_json,
        f"</{G} parameter>\n</{G} invoke>\n</{G} calls>",
    ]
    tokenizer, tokens = _tokenize_blocks(blocks, piece_size=24)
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
    assert output.tool_calls[0]["name"] == "batch"
    assert json.loads(output.tool_calls[0]["arguments"]) == {"meta": meta}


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
