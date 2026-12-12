"""Exercise native final argument boundaries through both serving paths."""
import json

import pytest

from tests.parser.engine.replay_harness import (
    DUMMY_TOOLS, MockTokenizer, _test_request, collect_output, replay_streaming,
)
from vllm.exceptions import GenerationError
from vllm.parser.parser_manager import ParserManager

ATOM = "｜DSML｜"
START = '\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="get_weather">\n'
CITY = '<｜DSML｜ parameter name="city" string="true">上海'
END = '</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>'


def parse(text, chunk, native=True):
    vocab = {"<think>": 50, "</think>": 51, ATOM: 128825}
    tokens = []
    remaining = text
    while remaining:
        piece = ATOM if native and remaining.startswith(ATOM) else remaining[0]
        tokens.append((vocab.get(piece, 100 + len(tokens)), piece))
        remaining = remaining[len(piece):]
    tokenizer = MockTokenizer(vocab, tokens)
    cls = ParserManager.get_parser(tool_parser_name="deepseek_v41",
                                   reasoning_parser_name="deepseek_v41",
                                   enable_auto_tools=True)
    parser = cls(tokenizer, chat_template_kwargs={"thinking": False})
    if chunk:
        output = collect_output(replay_streaming(parser, tokens, chunk_size=chunk,
                                finished_on_last=True, tools=DUMMY_TOOLS, prompt_token_ids=[51]))
        return [(c["name"], json.loads(c["arguments"])) for c in output.tool_calls]
    _, _, calls = parser.parse(text, _test_request(tools=DUMMY_TOOLS), enable_auto_tools=True,
                               model_output_token_ids=[t for t, _ in tokens])
    return [(c.name, json.loads(c.arguments)) for c in calls or ()]


@pytest.mark.parametrize("chunk", [0, 1, 7, 10000])
@pytest.mark.parametrize("end", ["</｜DSML｜>", "", "</｜DSML｜ para"])
def test_open_native_parameter_cannot_become_a_successful_call(chunk, end):
    with pytest.raises(GenerationError, match="incomplete DSML parameter") as exc:
        parse(START + CITY + end, chunk)
    assert "上海" not in str(exc.value)


@pytest.mark.parametrize("chunk", [0, 1, 7, 10000])
def test_native_complete_empty_and_literal_calls(chunk):
    assert parse(START + CITY + END, chunk) == [("get_weather", {"city": "上海"})]
    assert parse(START + '</｜DSML｜ invoke>\n</｜DSML｜ calls>', chunk) == [("get_weather", {})]
    assert parse(START + CITY + END, chunk, native=False) == []


@pytest.mark.parametrize("chunk", [0, 1, 7, 10000])
def test_open_second_value_does_not_authorize_first(chunk):
    first = CITY + '</｜DSML｜ parameter>\n'
    second = '<｜DSML｜ parameter name="count" string="false">5'
    with pytest.raises(GenerationError, match="incomplete DSML parameter"):
        parse(START + first + second, chunk)
