# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Structural DSML closer lookahead for DeepSeek V4.1 tool arguments."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import vllm.parser.deepseek_v41 as v41mod
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.engine.registered_adapters import (
    DeepSeekV41ParserReasoningAdapter,
)
from vllm.tokenizers import get_tokenizer
from vllm.tool_parsers.deepseekv41_engine_tool_parser import (
    DeepSeekV41EngineToolParser,
)

pytestmark = pytest.mark.skip_global_cleanup

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "write a file",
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
            "name": "set_cfg",
            "description": "set config",
            "parameters": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer"},
                    "cfg": {"type": "object"},
                    "tag": {"type": "string"},
                },
                "required": ["n"],
            },
        },
    },
]

S, E = "<｜DSML｜ calls>", "</｜DSML｜ calls>"
IS, IE = '<｜DSML｜ invoke name="', "</｜DSML｜ invoke>"
PS, PE = "<｜DSML｜ parameter", "</｜DSML｜ parameter>"


def _p(name: str, val: str, s: str | None = "true") -> str:
    attr = f' string="{s}"' if s is not None else ""
    return f'{PS} name="{name}"{attr}>{val}{PE}\n'


def _wf(path: str, content: str) -> str:
    return f'{IS}write_file">\n{_p("path", path)}{_p("content", content)}{IE}\n'


CASES = {
    "A_control": f"Writing it.\n\n{S}\n{_wf('a.txt', 'hello world')}{E}",
    "B_value_holds_calls_closer": f"Writing it.\n\n{S}\n{_wf('dsml.md', 'The block ends with ' + E + ' on its own line.')}{E}",
    "C_value_holds_param_closer": f"Writing it.\n\n{S}\n{_wf('dsml.md', 'A param ends with ' + PE + ' then more.')}{E}",
    "D_value_holds_invoke_closer": f"Writing it.\n\n{S}\n{_wf('dsml.md', 'An invoke ends with ' + IE + ' then more.')}{E}",
    "E_two_calls_first_holds_closer": f"{S}\n{_wf('one.md', 'see ' + E + ' here')}{_wf('two.txt', 'second')}{E}",
    "E2_all_three_closers_multiline": f"{S}\n{_wf('doc.md', 'line1 ' + PE + chr(10) + 'line2 ' + IE + chr(10) + 'line3 ' + E + chr(10) + 'end')}{E}",
    "F_orphan_closers_only": f"{IE}\n{E}",
    "G_json_answer_with_tools": '{"city": "Paris", "temp_c": 21}',
    "H_parallel_calls": f"{S}\n{_wf('a.txt', 'one')}{_wf('b.txt', 'two')}{E}",
    "I_string_false_values": f'{S}\n{IS}set_cfg">\n{_p("n", "5", "false")}{_p("cfg", json.dumps({"a": [1, 2], "b": None}), "false")}{IE}\n{E}',
    "J_string_false_json_holding_invoke_closer": f'{S}\n{IS}set_cfg">\n{_p("n", "7", "false")}{_p("cfg", json.dumps({"note": "a " + IE + " b"}, ensure_ascii=False), "false")}{IE}\n{E}',
    "K_missing_string_attr": f'{S}\n{IS}set_cfg">\n{_p("n", "3", None)}{_p("tag", "plain", None)}{IE}\n{E}',
    "L_omit_invoke_end": f'{S}\n{IS}write_file">\n{_p("path", "a.txt")}{_p("content", "hi")}{E}',
    "M_omit_param_close_before_next_head": f'{S}\n{IS}write_file">\n{PS} name="path" string="true">a.txt\n{_p("content", "hi")}{IE}\n{E}',
    "N_omit_param_close_then_invoke_end": f'{S}\n{IS}write_file">\n{_p("path", "a.txt")}{PS} name="content" string="true">hello\n{IE}\n{E}',
    "N2_omit_param_close_then_invoke_end_eos": f'{S}\n{IS}write_file">\n{_p("path", "a.txt")}{PS} name="content" string="true">hello\n{IE}',
    "O_truncated_mid_value": f'{S}\n{IS}write_file">\n{_p("path", "a.txt")}{PS} name="content" string="true">partial tex',
    "O2_truncated_after_literal_closer": f'{S}\n{IS}write_file">\n{_p("path", "a.txt")}{PS} name="content" string="true">see {E} and then tru',
    "Q_ambiguous_value_holds_closer_plus_head": f"{S}\n{_wf('x.md', 'a' + PE + chr(10) + PS + ' name=' + chr(34) + 'z' + chr(34) + ' string=' + chr(34) + 'true' + chr(34) + '>b')}{E}",
    "R_value_ends_with_literal_param_closer": f"{S}\n{_wf('x.md', 'the tag is ' + PE)}{E}",
    "T_text_after_block": f"{S}\n{_wf('a.txt', 'x')}{E}\ntrailing words",
    "U_json_body": f'{S}\n{IS}write_file">\n{json.dumps({"path": "j.txt", "content": "json body"})}\n{IE}\n{E}',
    "U2_json_body_holds_invoke_closer": f'{S}\n{IS}write_file">\n{json.dumps({"path": "j.txt", "content": "has " + IE + " inside"}, ensure_ascii=False)}\n{IE}\n{E}',
}

REASONING_CASES = {
    "P_reasoning_mentions_closers": f"<think>I could write {E} or {IE} in prose here.</think>Plain answer, no tools.",
    "P2_reasoning_then_call": f"<think>plan: use {PE} maybe</think>{S}\n{_wf('a.txt', 'ok')}{E}",
}

UNCHANGED = {
    "A_control",
    "F_orphan_closers_only",
    "G_json_answer_with_tools",
    "H_parallel_calls",
    "I_string_false_values",
    "K_missing_string_attr",
    "L_omit_invoke_end",
    "M_omit_param_close_before_next_head",
    "O_truncated_mid_value",
    "T_text_after_block",
    "U_json_body",
}
TRUNCATION = {"O_truncated_mid_value", "O2_truncated_after_literal_closer"}
FIXED = {
    "B_value_holds_calls_closer": [
        ("write_file", {"path": "dsml.md", "content": f"The block ends with {E} on its own line."})
    ],
    "C_value_holds_param_closer": [
        ("write_file", {"path": "dsml.md", "content": f"A param ends with {PE} then more."})
    ],
    "D_value_holds_invoke_closer": [
        ("write_file", {"path": "dsml.md", "content": f"An invoke ends with {IE} then more."})
    ],
    "E_two_calls_first_holds_closer": [
        ("write_file", {"path": "one.md", "content": f"see {E} here"}),
        ("write_file", {"path": "two.txt", "content": "second"}),
    ],
    "E2_all_three_closers_multiline": [
        ("write_file", {"path": "doc.md", "content": f"line1 {PE}\nline2 {IE}\nline3 {E}\nend"})
    ],
    "J_string_false_json_holding_invoke_closer": [
        ("set_cfg", {"n": 7, "cfg": {"note": f"a {IE} b"}})
    ],
}


def _resolve_tokenizer_path() -> str | None:
    hub = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    snapshots = sorted(
        hub.glob("models--deepseek-ai--DeepSeek-V4.1-Flash*/snapshots/*")
    )
    for candidate in (
        *(["/models"] if Path("/models/tokenizer.json").is_file() else []),
        *(str(s) for s in snapshots),
        MODEL,
    ):
        try:
            get_tokenizer(candidate, tokenizer_mode="deepseek_v41")
            return candidate
        except Exception:
            if candidate == MODEL:
                if os.environ.get("HF_HUB_OFFLINE") or os.environ.get(
                    "TRANSFORMERS_OFFLINE"
                ):
                    return None
                raise
    return None


@pytest.fixture(scope="module")
def tokenizer():
    path = _resolve_tokenizer_path()
    if path is None:
        pytest.skip(f"needs Hugging Face {MODEL} (offline)")
    return get_tokenizer(path, tokenizer_mode="deepseek_v41")


@pytest.fixture(scope="module")
def tokenizer_path() -> str:
    path = _resolve_tokenizer_path()
    if path is None:
        pytest.skip(f"needs Hugging Face {MODEL} (offline)")
    return path


def _req(stream: bool = False) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "x"}],
        tools=TOOLS,
        stream=stream,
    )


def _parsed(args: str):
    try:
        return (json.loads(args) if args else None), True
    except Exception:
        return args, False


def _run_nonstream(tok, text: str) -> dict:
    r = _req()
    tp = DeepSeekV41EngineToolParser(tok, r.tools, chat_template_kwargs={"thinking": False})
    out = tp.extract_tool_calls(text, r)
    calls = []
    for c in out.tool_calls:
        a, ok = _parsed(c.function.arguments)
        calls.append({"name": c.function.name, "args": a, "json_ok": ok})
    return {"tools_called": out.tools_called, "calls": calls, "content": out.content}


def _run_stream(tok, text: str, chunk: int) -> dict:
    r = _req(stream=True)
    tp = DeepSeekV41EngineToolParser(tok, r.tools, chat_template_kwargs={"thinking": False})
    ids = tok.encode(text, add_special_tokens=False)
    prev_text, prev_ids, content, calls = "", [], "", {}

    def absorb(d):
        nonlocal content
        if d is None:
            return
        if d.content:
            content += d.content
        for tc in d.tool_calls or []:
            c = calls.setdefault(tc.index, {"name": None, "args": ""})
            if tc.function and tc.function.name:
                c["name"] = tc.function.name
            if tc.function and tc.function.arguments:
                c["args"] += tc.function.arguments

    for i in range(0, len(ids), chunk):
        cur_ids = ids[: i + chunk]
        cur_text = tok.decode(cur_ids)
        delta = cur_text[len(prev_text) :]
        absorb(
            tp.extract_tool_calls_streaming(
                prev_text, cur_text, delta, prev_ids, cur_ids, ids[i : i + chunk], r
            )
        )
        prev_text, prev_ids = cur_text, cur_ids
    if hasattr(tp, "finish_streaming"):
        absorb(tp.finish_streaming())
    out = []
    for k in sorted(calls):
        a, ok = _parsed(calls[k]["args"])
        out.append({"name": calls[k]["name"], "args": a, "json_ok": ok})
    return {"calls": out, "content": content}


def _calls_of(block: dict) -> list[tuple]:
    return [(c["name"], c["args"]) for c in block.get("calls", [])]


def test_structural_dsml_active_by_default() -> None:
    assert v41mod._STRUCTURAL_ACTIVE is True


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_structural_closer_matrix_case(tokenizer, case_name: str) -> None:
    from vllm.exceptions import GenerationError

    text = CASES[case_name]
    ns = _run_nonstream(tokenizer, text)
    for chunk in (1, 3, 7, 10**6):
        if case_name in TRUNCATION:
            with pytest.raises(GenerationError, match="incomplete DSML parameter"):
                _run_stream(tokenizer, text, chunk)
            continue
        st = _run_stream(tokenizer, text, chunk)
        for call in st["calls"]:
            assert call["json_ok"], f"G1 {case_name} chunk={chunk}: {call['args']!r}"
        assert _calls_of(st) == _calls_of(ns), (
            f"G2 {case_name} chunk={chunk}: stream {_calls_of(st)} != nonstream {_calls_of(ns)}"
        )
    if case_name in FIXED:
        assert _calls_of(ns) == FIXED[case_name]
    if case_name in ("N_omit_param_close_then_invoke_end", "N2_omit_param_close_then_invoke_end_eos"):
        assert _calls_of(ns) == [("write_file", {"path": "a.txt", "content": "hello\n"})]
    if case_name == "R_value_ends_with_literal_param_closer":
        assert _calls_of(ns) == [("write_file", {"path": "x.md", "content": f"the tag is {PE}"})]


NEXT_HEAD = f'{PS} name="j" string="true">'
OPEN_VALUES = {
    "plain": "a > b",
    "after_literal_closer": f"see {PE} and a > b",
}


@pytest.mark.parametrize("value_name", sorted(OPEN_VALUES))
@pytest.mark.parametrize("cut", range(len(PS), len(NEXT_HEAD)))
def test_unfinished_next_tag_is_held_back(value_name: str, cut: int) -> None:
    # The model left out the parameter closer and the next head is still arriving.
    # Its text must not be streamed as part of the open value, at any cut point.
    value = OPEN_VALUES[value_name]
    raw = f'{PS} name="k" string="true">{value}{NEXT_HEAD[:cut]}'
    assert json.loads(v41mod._structural_dsml_arg_converter(raw, True)) == {"k": value}
    assert v41mod._structural_open_value_extender(raw) is None


@pytest.mark.parametrize("value_name", sorted(OPEN_VALUES))
def test_open_value_without_unfinished_tag_still_extends(value_name: str) -> None:
    value = OPEN_VALUES[value_name]
    raw = f'{PS} name="k" string="true">{value}'
    assert json.loads(v41mod._structural_dsml_arg_converter(raw, True)) == {"k": value}
    assert v41mod._structural_open_value_extender(raw) is not None


def _run_text_stream(tok, text: str, chunk: int) -> dict:
    """Stream by characters with no token ids: the text path of the parser."""
    r = _req(stream=True)
    tp = DeepSeekV41EngineToolParser(
        tok, r.tools, chat_template_kwargs={"thinking": False}
    )
    prev_text, calls = "", {}

    def absorb(d):
        for tc in (d.tool_calls if d is not None else None) or []:
            c = calls.setdefault(tc.index, {"name": None, "args": ""})
            if tc.function and tc.function.name:
                c["name"] = tc.function.name
            if tc.function and tc.function.arguments:
                c["args"] += tc.function.arguments

    for i in range(0, len(text), chunk):
        cur_text = text[: i + chunk]
        absorb(
            tp.extract_tool_calls_streaming(
                prev_text, cur_text, cur_text[len(prev_text) :], [], [], [], r
            )
        )
        prev_text = cur_text
    if hasattr(tp, "finish_streaming"):
        absorb(tp.finish_streaming())
    out = []
    for k in sorted(calls):
        a, ok = _parsed(calls[k]["args"])
        out.append({"name": calls[k]["name"], "args": a, "json_ok": ok})
    return {"calls": out}


@pytest.mark.parametrize("chunk", [1, 2, 3, 5, 7, 11])
def test_text_stream_holds_back_next_head_after_missing_closer(
    tokenizer, chunk: int
) -> None:
    # The first value holds a ">" and its closer is missing, so the next head is
    # the only thing that ends it. No chunking may leak that head into the value.
    text = (
        f'{S}\n{IS}write_file">\n{PS} name="path" string="true">a > b.txt\n'
        f'{_p("content", "hi")}{IE}\n{E}'
    )
    st = _run_text_stream(tokenizer, text, chunk)
    assert st["calls"] == [
        {
            "name": "write_file",
            "args": {"path": "a > b.txt\n", "content": "hi"},
            "json_ok": True,
        }
    ]


@pytest.mark.parametrize("case_name", sorted(REASONING_CASES))
def test_reasoning_unchanged_with_dsml_closers(tokenizer, case_name: str) -> None:
    text = REASONING_CASES[case_name]
    rp = DeepSeekV41ParserReasoningAdapter(
        tokenizer, chat_template_kwargs={"thinking": True}
    )
    reasoning, content = rp.extract_reasoning(text, _req())
    assert reasoning is not None
    ns = _run_nonstream(tokenizer, text.split("</think>", 1)[1])
    if case_name == "P_reasoning_mentions_closers":
        assert "Plain answer" in (content or "")
        assert _calls_of(ns) == []
    else:
        assert _calls_of(ns) == [("write_file", {"path": "a.txt", "content": "ok"})]


def test_the_stock_parser_fails_the_fixed_cases(
    tokenizer, tokenizer_path: str
) -> None:
    probe = f"""
import json, sys
sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})
import tests.conftest  # noqa: F401
from vllm.exceptions import GenerationError
from vllm.parser import deepseek_v41
deepseek_v41._STRUCTURAL_ACTIVE = False  # the stock engine
from vllm.tokenizers import get_tokenizer
from tests.parser.test_deepseek_v41_structural_closers import (
    CASES, UNCHANGED, FIXED, _run_nonstream, _run_stream, _calls_of,
)
tok = get_tokenizer({tokenizer_path!r}, tokenizer_mode="deepseek_v41")
out = {{}}
for k in sorted(UNCHANGED | set(FIXED)):
    ns = _run_nonstream(tok, CASES[k])
    if k in FIXED:
        try:
            s1 = _run_stream(tok, CASES[k], 1)
        except GenerationError as exc:
            s1 = {{"generation_error": str(exc)}}
    else:
        s1 = _run_stream(tok, CASES[k], 1)
    out[k] = {{"ns": ns, "s1": s1}}
print(json.dumps(out))
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        check=True,
        capture_output=True,
        text=True,
    )
    from vllm.exceptions import GenerationError

    stock = json.loads(proc.stdout)
    for k in UNCHANGED:
        assert stock[k]["ns"] == _run_nonstream(tokenizer, CASES[k])
        if k in TRUNCATION:
            with pytest.raises(GenerationError, match="incomplete DSML parameter"):
                _run_stream(tokenizer, CASES[k], 1)
        else:
            assert stock[k]["s1"] == _run_stream(tokenizer, CASES[k], 1)
    for k, expected in FIXED.items():
        assert _calls_of(stock[k]["ns"]) != expected, f"instrument check failed on {k}"


def _bpe_spelled_ids(tok, text: str) -> list[int]:
    added = set(tok.get_added_vocab().values())
    ids: list[int] = []
    for tid in tok.encode(text, add_special_tokens=False):
        if tid not in added:
            ids.append(tid)
            continue
        for ch in tok.decode([tid]):
            ids.extend(tok.encode(ch, add_special_tokens=False))
    return ids


def _run_serving(
    tok,
    ids: list[int],
    *,
    tools=None,
    tool_choice="auto",
    thinking: bool = True,
    chunk: int | None = None,
):
    from vllm.parser.parser_manager import ParserManager

    active_tools = TOOLS if tools is None else tools
    cls = ParserManager.get_parser(
        tool_parser_name="deepseek_v41",
        reasoning_parser_name="deepseek_v41",
        enable_auto_tools=True,
    )
    req = ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "x"}],
        tools=active_tools,
        tool_choice=tool_choice,
        include_reasoning=True,
        stream=chunk is not None,
        chat_template_kwargs={"thinking": thinking},
    )
    parser = cls(tok, active_tools, chat_template_kwargs={"thinking": thinking})
    p_tok = tok.convert_tokens_to_ids("<think>" if thinking else "</think>")
    prompt_ids = [p_tok]
    if chunk is None:
        parser.set_prompt_token_ids(prompt_ids)
        r, c, calls = parser.parse(
            tok.decode(ids),
            req,
            enable_auto_tools=True,
            model_output_token_ids=ids,
        )
        return r or "", c or "", [(tc.name, json.loads(tc.arguments)) for tc in calls or []]

    r_acc, c_acc = "", ""
    merged: dict[int, list[str]] = {}
    prev_txt = ""
    for i in range(0, len(ids), chunk):
        sub = ids[: i + chunk]
        cur_txt = tok.decode(sub)
        delta_txt = cur_txt[len(prev_txt) :]
        prev_txt = cur_txt
        d = parser.parse_delta(
            delta_txt,
            ids[i : i + chunk],
            req,
            prompt_token_ids=prompt_ids,
            finished=(i + chunk >= len(ids)),
        )
        if d is None:
            continue
        r_acc += d.reasoning or ""
        c_acc += d.content or ""
        for tc in d.tool_calls or []:
            slot = merged.setdefault(tc.index, ["", ""])
            slot[0] += tc.function.name or ""
            slot[1] += tc.function.arguments or ""
    return r_acc, c_acc, [(n, json.loads(a)) for _, (n, a) in sorted(merged.items())]


@pytest.mark.parametrize("chunk", [None, 1, 5])
def test_preamble_exits_and_spacing_variants_and_orphan_invoke(tokenizer, chunk) -> None:
    t_end = tokenizer.convert_tokens_to_ids("</think>")

    empty_ids = (
        _bpe_spelled_ids(tokenizer, "Plan.")
        + [t_end]
        + _bpe_spelled_ids(tokenizer, "Before. ")
        + tokenizer.encode(f"{S}\n{E}", add_special_tokens=False)
        + _bpe_spelled_ids(tokenizer, " After.")
    )
    r, c, calls = _run_serving(tokenizer, empty_ids, chunk=chunk)
    assert r == "Plan." and calls == [] and "Before." in c and "After." in c

    for variant in (
        '<｜DSML｜calls>\n<｜DSML｜ invoke name="write_file">\n'
        '<｜DSML｜ parameter name="path" string="true">a.txt</｜DSML｜ parameter>\n'
        '<｜DSML｜ parameter name="content" string="true">ok</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n</｜DSML｜calls>",
        '<｜DSML｜ tool_calls>\n<｜DSML｜ invoke name="write_file">\n'
        '<｜DSML｜ parameter name="path" string="true">a.txt</｜DSML｜ parameter>\n'
        '<｜DSML｜ parameter name="content" string="true">ok</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n</｜DSML｜ tool_calls>",
        '<｜DSML｜tool_calls>\n<｜DSML｜invoke name="write_file">\n'
        '<｜DSML｜parameter name="path" string="true">a.txt</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="content" string="true">ok</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
        '<｜DSML｜ function_calls>\n<｜DSML｜ function name="write_file" >\n'
        '<｜DSML｜ parameter name="path">a.txt</｜DSML｜ parameter>\n'
        '<｜DSML｜ parameter name="content">ok</｜DSML｜ parameter>\n'
        "</｜DSML｜ function>\n</｜DSML｜ function_calls>",
    ):
        v_ids = (
            _bpe_spelled_ids(tokenizer, "Plan.")
            + [t_end]
            + _bpe_spelled_ids(tokenizer, "Writing.\n\n")
            + tokenizer.encode(variant, add_special_tokens=False)
        )
        _, vc, vcalls = _run_serving(tokenizer, v_ids, chunk=chunk)
        assert vc == "Writing.\n\n"
        assert vcalls == [("write_file", {"path": "a.txt", "content": "ok"})]

        bpe_v_ids = (
            _bpe_spelled_ids(tokenizer, "Plan.")
            + [t_end]
            + _bpe_spelled_ids(tokenizer, "Quoted:\n\n" + variant)
        )
        _, bc, bcalls = _run_serving(tokenizer, bpe_v_ids, chunk=chunk)
        assert bcalls == [] and bc == "Quoted:\n\n" + variant

    orphan_ids = _bpe_spelled_ids(tokenizer, "Direct plan.") + tokenizer.encode(
        f'{IS}set_cfg">\n{_p("n", "9", "false")}{IE}\n{E}',
        add_special_tokens=False,
    )
    or_r, or_c, or_calls = _run_serving(tokenizer, orphan_ids, chunk=chunk)
    assert or_r == "Direct plan." and or_c == "" and or_calls == [("set_cfg", {"n": 9})]


@pytest.mark.parametrize("chunk", [None, 1, 5])
def test_headless_parameter_recovery_and_forced_tool_choice(tokenizer, chunk) -> None:
    t_end = tokenizer.convert_tokens_to_ids("</think>")

    # 1. Headless parameter block uniquely matching `write_file`
    headless = (
        f'{PS} name="path">notes.md{PE}\n'
        f'{PS} name="content">hello{PE}\n'
        f"{IE}\n{E}"
    )
    h_ids = (
        _bpe_spelled_ids(tokenizer, "Plan.")
        + [t_end]
        + _bpe_spelled_ids(tokenizer, "Saving.\n\n")
        + tokenizer.encode(headless, add_special_tokens=False)
    )
    r, c, calls = _run_serving(tokenizer, h_ids, chunk=chunk)
    assert r == "Plan." and c == "Saving.\n\n"
    assert calls == [("write_file", {"path": "notes.md", "content": "hello"})]

    # 2. Substituted `parameter` for `invoke` (`name="set_cfg"`)
    sub = f'{PS} name="set_cfg">\n{PS} name="n">42{PE}\n{IE}\n{E}'
    s_ids = (
        _bpe_spelled_ids(tokenizer, "Plan.")
        + [t_end]
        + tokenizer.encode(sub, add_special_tokens=False)
    )
    _, sc, scalls = _run_serving(tokenizer, s_ids, chunk=chunk)
    assert sc == "" and scalls == [("set_cfg", {"n": 42})]

    # 3. Ambiguous parameter keys across two declared tools -> quarantined
    dup_tools = [
        {
            "type": "function",
            "function": {
                "name": "search_a",
                "parameters": {
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                    "required": ["q"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_b",
                "parameters": {
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                    "required": ["q"],
                },
            },
        },
    ]
    amb_ids = (
        _bpe_spelled_ids(tokenizer, "Plan.")
        + [t_end]
        + _bpe_spelled_ids(tokenizer, "Searching.\n\n")
        + tokenizer.encode(f'{PS} name="q" string="true">abc{PE}\n{IE}\n{E}', add_special_tokens=False)
    )
    _, ac, acalls = _run_serving(tokenizer, amb_ids, tools=dup_tools, chunk=chunk)
    assert acalls == [] and ac == "Searching.\n\n"

    # 4. Forced/named tool_choice accepts BPE-spelled post-`</think>` DSML
    forced_ids = (
        _bpe_spelled_ids(tokenizer, f"Mention {S} in reasoning.")
        + [t_end]
        + _bpe_spelled_ids(tokenizer, f'\n\n{S}\n{IS}set_cfg">\n{_p("n", "11", "false")}{IE}\n{E}')
    )
    for tc in ("required", {"type": "function", "function": {"name": "set_cfg"}}):
        fr, fc, fcalls = _run_serving(tokenizer, forced_ids, tool_choice=tc, chunk=chunk)
        assert fr == f"Mention {S} in reasoning." and fc == ""
        assert fcalls == [("set_cfg", {"n": 11})]


@pytest.mark.parametrize("mode", [None, "auto", "fast", "", "CHAT", 1, False, []])
def test_explicit_invalid_thinking_mode_is_rejected(mode):
    from vllm.tokenizers.deepseek_v41_encoding import with_thinking_mode

    with pytest.raises(ValueError, match="thinking_mode"):
        with_thinking_mode({"thinking_mode": mode})


@pytest.mark.parametrize("mode,enabled", [("chat", False), ("thinking", True)])
def test_explicit_thinking_mode_overrides_aliases_without_mutation(mode, enabled):
    from vllm.tokenizers.deepseek_v41_encoding import with_thinking_mode

    options = dict(thinking_mode=mode, thinking=not enabled, enable_thinking=not enabled,
                   reasoning_effort="none")
    original = options.copy()
    resolved = with_thinking_mode(options)
    assert resolved["thinking"] is enabled
    assert resolved["enable_thinking"] is enabled
    assert "reasoning_effort" not in resolved
    assert options == original
    assert with_thinking_mode({"thinking": False}) == {"thinking": False}


@pytest.mark.parametrize("mode", ["chat", "thinking"])
def test_prompt_and_reply_agree_on_explicit_thinking_mode(tokenizer, mode):
    enabled = mode == "thinking"
    controls = dict(thinking_mode=mode, thinking=not enabled, enable_thinking=not enabled)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "question"}],
        tokenize=False, add_generation_prompt=True, **controls,
    )
    assert prompt.endswith("<think>" if enabled else "</think>")
    parser = DeepSeekV41ParserReasoningAdapter(tokenizer, chat_template_kwargs=controls)
    raw = "plan</think>answer" if enabled else "answer"
    reasoning, content = parser.extract_reasoning(raw, _req())
    assert (reasoning or "").strip() == ("plan" if enabled else "")
    assert content.strip() == "answer"
