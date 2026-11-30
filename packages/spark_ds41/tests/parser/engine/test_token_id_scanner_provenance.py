# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Strict TokenIDScanner, safe streaming prefix/terminator, and V4.1 tool identity tests."""

from __future__ import annotations

import dataclasses
import json
from unittest.mock import MagicMock

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.deepseek_v41 import DeepSeekV41Parser, deepseek_v41_config
from vllm.parser.engine.adapters import make_adapters
from vllm.parser.engine.events import EventType
from vllm.parser.engine.incremental_lexer import (
    CONTENT_TERMINAL,
    IncrementalLexer,
    LexToken,
    terminals_from_literals,
)
from vllm.parser.engine.parser_engine import ParserEngine, ReasoningEnd
from vllm.parser.engine.parser_engine_config import (
    ParserEngineConfig,
    ParserState,
    Transition,
)
from vllm.parser.engine.token_id_scanner import (
    DROP_TERMINAL,
    PreLexedTerminal,
    TextChunk,
    TokenIDScanner,
)
from vllm.tokenizers.deepseek_v41_encoding import encode_messages

CHANNEL_START = "<|channel>"
CHANNEL_END = "<channel|>"
CHANNEL_START_ID = 100
CHANNEL_END_ID = 101
REGULAR_TOKEN_ID = 200
TOOL_START = "<tool_call>"
TOOL_END = "</tool_call>"
TOOL_START_ID = 110
TOOL_END_ID = 111


def make_mock_tokenizer(
    vocab: dict[str, int],
    special_tokens: list[str] | None = None,
) -> MagicMock:
    id_to_text = {v: k for k, v in vocab.items()}
    tokenizer = MagicMock()
    tokenizer.encode.return_value = [1, 2, 3]
    tokenizer.get_vocab.return_value = dict(vocab)
    tokenizer.decode.side_effect = lambda ids: "".join(
        id_to_text.get(i, chr(i) if i < 128 else f"<{i}>") for i in ids
    )
    st = special_tokens if special_tokens is not None else list(vocab.keys())
    tokenizer.all_special_tokens = st
    tokenizer.all_special_ids = [vocab[t] for t in st if t in vocab]
    return tokenizer


@pytest.fixture
def tokenizer():
    tok = MagicMock()
    tok.get_vocab.return_value = {
        CHANNEL_START: CHANNEL_START_ID,
        CHANNEL_END: CHANNEL_END_ID,
    }
    tok.decode.side_effect = lambda ids: {
        CHANNEL_START_ID: CHANNEL_START,
        CHANNEL_END_ID: CHANNEL_END,
        REGULAR_TOKEN_ID: "regular",
    }.get(ids[0], f"<unk:{ids[0]}>")
    return tok


@pytest.fixture
def scanner(tokenizer):
    return TokenIDScanner(
        token_id_to_terminal={
            CHANNEL_START_ID: "THINK_START",
            CHANNEL_END_ID: "THINK_END",
        },
        tokenizer=tokenizer,
    )


@pytest.fixture
def strict_tokenizer():
    from tokenizers import Tokenizer, decoders, models
    from transformers import TokenizersBackend

    class CountingTokenizer(TokenizersBackend):
        decoded_ids = 0

        def decode(self, token_ids, *args, **kwargs):
            self.decoded_ids += len(token_ids)
            return super().decode(token_ids, *args, **kwargs)

    backend = Tokenizer(
        models.WordLevel(
            {"a": 0, "<bos>": 1, "<call>": 2, "ÿ": 3, "b": 4}, unk_token="a"
        )
    )
    backend.decoder = decoders.ByteLevel()
    return CountingTokenizer(
        tokenizer_object=backend,
        bos_token="<bos>",
        additional_special_tokens=["<call>"],
    )


class TestHoldbackTextRecovery:
    def test_reconstructed_text_matches_suffix(self, scanner):
        result = scanner.scan(
            delta_text=f"regular{CHANNEL_END} held regular{CHANNEL_END}",
            delta_token_ids=[REGULAR_TOKEN_ID, CHANNEL_END_ID],
        )

        assert result == [
            TextChunk(f"regular{CHANNEL_END} held "),
            TextChunk("regular", ("regular",), 1),
            PreLexedTerminal("THINK_END", CHANNEL_END_ID, CHANNEL_END),
        ]


@pytest.mark.parametrize("bos_text", ["<bos>", ""])
def test_strict_scanner_distinguishes_delayed_and_omitted_drop(
    strict_tokenizer, bos_text
):
    """A delayed or skipped BOS must not hide the following trusted terminal."""
    scanner = TokenIDScanner(
        {1: DROP_TERMINAL, 2: "TOOL_START"},
        strict_tokenizer,
        strict_token_spans=True,
    )
    assert scanner.scan("", [1, 2, 0]) == []
    assert scanner.scan(bos_text[:3], []) == []
    items = list(scanner.scan(bos_text[3:] + "<call>a", []))
    items.extend(scanner.flush_pending())

    assert [item.terminal for item in items if isinstance(item, PreLexedTerminal)] == (
        [DROP_TERMINAL, "TOOL_START"] if bos_text else ["TOOL_START"]
    )
    assert "".join(item.text for item in items if isinstance(item, TextChunk)) == "a"
    assert not scanner.has_pending


def test_strict_scanner_delayed_text_has_linear_decode_work(strict_tokenizer):
    """Releasing a held-back tail must not repeatedly decode all pending IDs."""
    scanner = TokenIDScanner({}, strict_tokenizer, strict_token_spans=True)
    token_count = 200
    items: list[TextChunk | PreLexedTerminal] = []
    for _ in range(token_count):
        items.extend(scanner.scan("", [0]))
    for _ in range(token_count):
        items.extend(scanner.scan("a", []))
    items.extend(scanner.flush_pending())

    assert "".join(item.text for item in items) == "a" * token_count
    assert not scanner.has_pending
    assert strict_tokenizer.decoded_ids <= 3 * token_count


@pytest.mark.parametrize("with_terminal", [False, True])
def test_strict_scanner_reuses_decode_work_for_aligned_runs(
    strict_tokenizer, with_terminal
):
    """Measure decode work, not timing, on full runs and repeated one-token runs."""
    scanner = TokenIDScanner(
        {2: "TOOL_START"}, strict_tokenizer, strict_token_spans=True
    )
    ids = [0, 2] if with_terminal else [0, 0]
    text = "a<call>" if with_terminal else "aa"
    expected = (
        [TextChunk("a", token_count=1), PreLexedTerminal("TOOL_START", 2, "<call>")]
        if with_terminal
        else [TextChunk("aa", token_count=2)]
    )
    for _ in range(32):
        assert scanner.scan(text, ids) == expected
    assert not scanner.has_pending
    assert strict_tokenizer.decoded_ids <= 2


def test_composite_terminal_variant_without_atom_stays_content():
    """A variant lacking its required token atom must fail closed, not crash."""
    atom = "｜DSML｜"
    trusted = f"<{atom} parameter"
    lexer = IncrementalLexer(
        terminals_from_literals({"PARAM_START": (trusted, "parameter")}),
        token_id_guards={"PARAM_START": atom},
    )
    lexer.require_token_ids = True
    assert lexer.feed("parameter") == [LexToken(CONTENT_TERMINAL, "parameter")]
    spans = ((1, 1 + len(atom)),)
    assert lexer.feed(trusted, token_id_spans=spans) == [
        LexToken("PARAM_START", trusted, token_id_spans=spans)
    ]


def test_strict_scanner_invalid_utf8_does_not_hide_held_back_tokens(strict_tokenizer):
    """U+FFFD expansion must not make a held-back prefix look byte-aligned."""
    scanner = TokenIDScanner(
        {2: "TOOL_START"}, strict_tokenizer, strict_token_spans=True
    )
    # ByteLevel piece ÿ represents byte 0xFF; its replacement takes three bytes.
    assert strict_tokenizer.decode([3, 0, 4]) == "\ufffdab"
    assert scanner.scan("\ufffd", [3, 0, 4]) == [TextChunk("\ufffd", token_count=1)]
    assert scanner.scan("ab<call>", [2]) == [
        TextChunk("ab", token_count=2),
        PreLexedTerminal("TOOL_START", 2, "<call>"),
    ]
    assert not scanner.has_pending


class TestStopStrippedTrailingDrop:
    """Serving strips the stop token's text but keeps its ID in the delta."""

    DROP_TEXT = "<|observation|>"
    DROP_TEXT_2 = "<|user|>"
    DROP_ID = 112
    DROP_ID_2 = 113
    TEXT_ID = 201
    BODY_ID = 202
    AFTER_ID = 203
    BODY = (
        "record_value<arg_key>value</arg_key><arg_value>"
        "</tool_call> and <tool_call></arg_value>"
    )

    def _scanner(self) -> TokenIDScanner:
        tok = MagicMock()
        tok.decode.side_effect = lambda ids: {
            self.TEXT_ID: "prefix",
            self.BODY_ID: self.BODY,
            self.AFTER_ID: "after",
            TOOL_START_ID: TOOL_START,
            TOOL_END_ID: TOOL_END,
            self.DROP_ID: self.DROP_TEXT,
            self.DROP_ID_2: self.DROP_TEXT_2,
        }[ids[0]]
        return TokenIDScanner(
            {
                TOOL_START_ID: "TOOL_START",
                TOOL_END_ID: "TOOL_END",
                self.DROP_ID: DROP_TERMINAL,
                self.DROP_ID_2: DROP_TERMINAL,
            },
            tok,
        )

    def test_anchors_stay_on_structural_tokens(self):
        scanner = self._scanner()
        ids = [self.TEXT_ID, TOOL_START_ID, self.BODY_ID, TOOL_END_ID, self.DROP_ID]
        text = f"prefix{TOOL_START}{self.BODY}{TOOL_END}"

        items = scanner.scan(text, ids)

        assert items == [
            TextChunk("prefix", ("prefix",), 1),
            PreLexedTerminal("TOOL_START", TOOL_START_ID, TOOL_START),
            TextChunk(self.BODY, (self.BODY,), 1),
            PreLexedTerminal("TOOL_END", TOOL_END_ID, TOOL_END),
        ]
        assert scanner.flush_pending() == [
            PreLexedTerminal(DROP_TERMINAL, self.DROP_ID, self.DROP_TEXT)
        ]

    def test_text_token_count_is_kept(self):
        scanner = self._scanner()

        items = scanner.scan("prefix", [self.TEXT_ID, self.DROP_ID])

        assert items == [TextChunk("prefix", ("prefix",), 1)]

    def test_holdback_prefix_is_preserved(self):
        scanner = self._scanner()

        items = scanner.scan("holdback prefix", [self.TEXT_ID, self.DROP_ID])

        assert items == [
            TextChunk("holdback "),
            TextChunk("prefix", ("prefix",), 1),
        ]
        assert scanner.flush_pending() == [
            PreLexedTerminal(DROP_TERMINAL, self.DROP_ID, self.DROP_TEXT)
        ]

    def test_multiple_drops_flush_in_order(self):
        scanner = self._scanner()

        items = scanner.scan(
            "prefix",
            [self.TEXT_ID, self.DROP_ID, self.DROP_ID_2],
        )

        assert items == [TextChunk("prefix", ("prefix",), 1)]
        assert scanner.flush_pending() == [
            PreLexedTerminal(DROP_TERMINAL, self.DROP_ID, self.DROP_TEXT),
            PreLexedTerminal(DROP_TERMINAL, self.DROP_ID_2, self.DROP_TEXT_2),
        ]

    def test_deferred_drop_resolves_on_next_delta(self):
        scanner = self._scanner()
        scanner.scan("prefix", [self.TEXT_ID, self.DROP_ID])

        items = scanner.scan(self.DROP_TEXT + "after", [self.AFTER_ID])

        assert items == [
            PreLexedTerminal(DROP_TERMINAL, self.DROP_ID, self.DROP_TEXT),
            TextChunk("after", ("after",), 1),
        ]
        assert scanner._deferred_terminals == []


# ── ParserEngine reasoning-end offset & safe streaming JSON helpers ──

_VOCAB: dict[str, int] = {
    "<think>": 200,
    "</think>": 201,
    "<tool_call>": 202,
    "</tool_call>": 203,
}


def _hermes_config() -> ParserEngineConfig:
    return ParserEngineConfig(
        name="hermes_test",
        terminals={
            "TOOL_START": "<tool_call>",
            "TOOL_END": "</tool_call>",
        },
        token_id_terminals={
            "TOOL_START": "<tool_call>",
            "TOOL_END": "</tool_call>",
        },
        transitions={
            (ParserState.CONTENT, "TOOL_START"): Transition(
                ParserState.TOOL_ARGS,
                (EventType.TOOL_CALL_START,),
            ),
            (ParserState.TOOL_ARGS, "TOOL_END"): Transition(
                ParserState.CONTENT,
                (EventType.TOOL_CALL_END,),
            ),
        },
        content_events={
            ParserState.CONTENT: EventType.TEXT_CHUNK,
            ParserState.TOOL_ARGS: EventType.ARG_VALUE_CHUNK,
        },
    )


class TestDeepSeekReasoningEndOffsets:
    """Verify reasoning-end offset resolution on DeepSeek V4.1 and tool-only configs."""

    def test_deepseek_v41_find_reasoning_end_returns_first_match(self):
        cfg = deepseek_v41_config(thinking=True)
        vocab = {
            "<think>": 50,
            "</think>": 51,
            "｜DSML｜": 128825,
            "<｜DSML｜ calls>": 300,
        }
        engine = ParserEngine(
            make_mock_tokenizer(vocab),
            tools=None,
            parser_engine_config=dataclasses.replace(
                cfg,
                composite_token_id_terminals={},
            ),
        )
        assert engine.find_reasoning_end([5, 51, 6, 51]) == ReasoningEnd(1, False)
        assert engine.find_reasoning_end([5, 300, 6]) == ReasoningEnd(1, True)
        assert engine.find_reasoning_end([5, 6]) == ReasoningEnd(2, False)
        assert engine.find_reasoning_end([]) == ReasoningEnd(0, False)
        assert engine.find_reasoning_end([-1, 51]) == ReasoningEnd(1, False)

    def test_find_reasoning_end_with_empty_set_returns_none(self):
        engine = ParserEngine(
            make_mock_tokenizer(_VOCAB),
            tools=None,
            parser_engine_config=_hermes_config(),
        )
        assert engine.find_reasoning_end([201]) is None


class TestSafeArgPrefixStrict:
    """Unit tests for ParserEngine._safe_arg_prefix withholding dangling separators."""

    @pytest.mark.parametrize(
        "json_str, expected",
        [
            ('{"a": 1}', ""),
            ('{"a": 1, "b": 2}', '{"a": 1'),
            ('{"a": "hello", "b": "world"}', '{"a": "hello", "b": "world'),
            ('{"obj": {"x": 1}, "b": 2}', '{"obj": {"x": 1}'),
            ('{"url": "http://x:80", "b": 1}', '{"url": "http://x:80"'),
            ('{"a": 1', ""),
            ("{}", ""),
            ("{", ""),
            ("", ""),
            ('{"k":1}', ""),
            ('{"k": 1, "v":2}', '{"k": 1'),
            ('{"k":"value"}', '{"k":"value'),
            ('{"k":"unterminated', '{"k":"unterminated'),
            (r'{"k":"escaped \" quote"}', r'{"k":"escaped \" quote'),
            # A complete trailing value followed by a separator is kept whole.
            ('{"a": "x", "b": 2, ', '{"a": "x", "b": 2'),
            # Unfinished containers are withheld with their key.
            ('{"a": "x", "obj": {"b": ', '{"a": "x"'),
            ('{"a": "x", "items": [1, ', '{"a": "x"'),
            # A streamed string never ends inside an escape sequence.
            ('{"t": "ab\\', '{"t": "ab'),
            ('{"t": "ab\\u12', '{"t": "ab'),
            ('{"t": "ab\\u12ab', '{"t": "ab\\u12ab'),
            ('{"t": "ab\\n', '{"t": "ab\\n'),
        ],
    )
    def test_safe_arg_prefix_withholds_dangling_separator(self, json_str, expected):
        assert ParserEngine._safe_arg_prefix(json_str)[0] == expected

    def test_schema_typed_trailing_string_is_withheld_with_its_key(self):
        # ``count`` may be coerced to a number, so its value cannot stream and
        # the separator must not be left dangling either.
        json_str = '{"path": "README.md", "count": "1'
        assert (
            ParserEngine._safe_arg_prefix(json_str, {"path"})[0]
            == '{"path": "README.md"'
        )


class TestJsonPrefixTerminator:
    """Unit tests for ParserEngine._json_prefix_terminator.

    Every non-empty suffix must make the prefix parse; a prefix with no valid
    completion yields "" so the caller can decline to close it.
    """

    @pytest.mark.parametrize(
        "prefix, expected",
        [
            ('{"a": "x', '"}'),
            ('{"a": "x\\', '\\"}'),
            ('{"a": [', "]}"),
            ('{"a": {"b": "x', '"}}'),
            # A dangling separator is completed with null, the one value every
            # schema type accepts.
            ('{"count": ', "null}"),
            ('{"a": "x", "b": ', "null}"),
            ('{"a": {"b": ', "null}}"),
            ('{"a": "x", "items": [1, ', "null]}"),
            # An object after a comma cannot be completed without inventing a key.
            ('{"a": 1, ', ""),
            # A partial escape cannot be completed without inventing characters.
            ('{"t": "ab\\u12', ""),
            ('{"flag": tr', ""),
            ("", ""),
        ],
    )
    def test_json_prefix_terminator(self, prefix, expected):
        suffix = ParserEngine._json_prefix_terminator(prefix)
        assert suffix == expected
        if suffix:
            json.loads(prefix + suffix)


@pytest.mark.parametrize("chunk_size", [1, 2, 7, 17, 1000])
def test_v41_namespaced_tools_keep_identity_in_full_stream_and_history(chunk_size):
    names = ["inventory::lookup", "billing::lookup"]
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "Look up A1."}],
        tools=[
            {
                "type": "function",
                "namespace": namespace,
                "function": {
                    "name": "lookup",
                    "parameters": {
                        "type": "object",
                        "properties": {"sku": {"type": "string"}},
                    },
                },
            }
            for namespace in ("inventory", "billing")
        ],
    )
    tokenizer = make_mock_tokenizer({"<think>": 50, "</think>": 51})
    _, adapter = make_adapters(DeepSeekV41Parser)

    def parser():
        return adapter(
            tokenizer, request.tools, chat_template_kwargs={"thinking": False}
        )

    text = (
        "<｜DSML｜ calls>\n"
        + "\n".join(
            f'<｜DSML｜ invoke name="{name}">\n'
            '<｜DSML｜ parameter name="sku" string="true">A1</｜DSML｜ parameter>\n'
            "</｜DSML｜ invoke>"
            for name in names
        )
        + "\n</｜DSML｜ calls>"
    )
    calls = parser().extract_tool_calls(text, request).tool_calls
    assert [call.function.name for call in calls] == names
    assert [json.loads(call.function.arguments) for call in calls] == [
        {"sku": "A1"}
    ] * 2
    stream = parser()
    collected: dict[int, dict[str, str]] = {}

    def collect(delta):
        if delta is None:
            return
        for call in delta.tool_calls:
            value = collected.setdefault(call.index, {"name": "", "arguments": ""})
            if call.function:
                value["name"] += call.function.name or ""
                value["arguments"] += call.function.arguments or ""

    previous = ""
    for offset in range(0, len(text), chunk_size):
        chunk = text[offset : offset + chunk_size]
        collect(
            stream.extract_tool_calls_streaming(
                previous,
                previous + chunk,
                chunk,
                (),
                (),
                (),
                request,
            )
        )
        previous += chunk
    collect(stream.finish_streaming())
    assert [collected[i]["name"] for i in sorted(collected)] == names
    assert [json.loads(collected[i]["arguments"]) for i in sorted(collected)] == (
        [{"sku": "A1"}] * 2
    )
    prompt = encode_messages(
        [
            {"role": "user", "content": "Look up A1."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [call.model_dump(exclude_none=True) for call in calls],
            },
        ],
        thinking_mode="chat",
    )
    assert all(f'name="{name}"' in prompt for name in names)
