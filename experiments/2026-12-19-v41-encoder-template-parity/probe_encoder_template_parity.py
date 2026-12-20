#!/usr/bin/env python3
"""Compare the pinned DeepSeek V4.1 chat template with the baseline encoder.

Host-side, CPU-only probe.  It renders a matrix of requests through the
pinned 2026-11-10 `chat_template.jinja` and through the baseline Python
encoder from vLLM (the two tokenizer files under `overlay/`), then records
text, token-ID and error parity for every case.

The template fixture and the baseline encoder files are pinned by SHA-256 and
git blob hashes in this experiment; see README.md for the provenance.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import platform
import sys
import types
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent
DEFAULT_TEMPLATE = ROOT / "fixtures" / "chat_template.jinja"
OVERLAY = ROOT / "overlay" / "vllm"

TEMPLATE_SHA256 = "95b7033a693b321ceaefb6f89ad07d1e0cf2b095305711f934a4ac649456739d"
TEMPLATE_SIZE = 16722
ENCODER_FILES = {
    "deepseek_v41.py": {
        "sha256": "9581791f885df191a1b6aad488c3c55da4e93570fc26b7afd262479da61d2c35",
        "git_blob": "ab990ccc5fd0e7a1cc0e84961e092c2befb99b4f",
    },
    "deepseek_v41_encoding.py": {
        "sha256": "679a296c1a2742d1275dd9da5dae50be73e79452493a47f34b6ea0d78ab41714",
        "git_blob": "935f842c63596d10ef9aea5f95c5a734f3f3fbff",
    },
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def git_blob_hash(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _package(name: str, path: Path | None = None) -> types.ModuleType:
    module = types.ModuleType(name)
    if path is not None:
        module.__path__ = [str(path)]
    sys.modules[name] = module
    return module


def _stub(name: str, **attrs: Any) -> types.ModuleType:
    module = _package(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def load_encoder():
    """Load baseline `get_deepseek_v41_tokenizer` from the pinned overlay."""
    if str(OVERLAY.parent) not in sys.path:
        sys.path.insert(0, str(OVERLAY.parent))
    if "vllm.tokenizers.deepseek_v41" in sys.modules:
        return importlib.import_module("vllm.tokenizers.deepseek_v41")
    _package("vllm", OVERLAY)
    _package("vllm.tokenizers", OVERLAY / "tokenizers")
    _package("vllm.renderers")
    _stub("vllm.renderers.chat_utils", ChatCompletionMessageParam=Any, ConversationMessage=Any)
    _stub("vllm.tokenizers.hf", HfTokenizer=Any, get_cached_tokenizer=lambda tokenizer: tokenizer)
    protocol = _stub("vllm.tokenizers.protocol")
    protocol.TokenizerLike = type("TokenizerLike", (), {})
    return importlib.import_module("vllm.tokenizers.deepseek_v41")


def _assistant(arguments: Any = "__MISSING__", *, reasoning: str | None = "I should check the weather.", content: str = ""):
    fn: dict[str, Any] = {"name": "get_weather"}
    if arguments != "__MISSING__":
        fn["arguments"] = arguments
    message: dict[str, Any] = {
        "role": "assistant",
        "content": content,
        "tool_calls": [{"id": "call_1", "type": "function", "function": fn}],
    }
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    return message


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Look up current weather.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]
TOOL_RESULT = {"role": "tool", "tool_call_id": "call_1", "content": '{"temp": 18}'}
U = {"role": "user", "content": "Hola"}
Q = {"role": "user", "content": "question"}
USER_END = {"role": "user", "content": "Now answer."}


def build_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    def add(
        case_id: str,
        category: str,
        claim: str,
        messages: list[dict[str, Any]],
        *,
        kwargs: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        note: str = "",
    ) -> None:
        cases.append(
            {
                "id": case_id,
                "category": category,
                "claim": claim,
                "messages": messages,
                "kwargs": kwargs or {},
                "tools": tools,
                "add_generation_prompt": add_generation_prompt,
                "note": note,
            }
        )

    # Controls: ordinary requests expected to match.
    add("control_default_user", "control", "baseline", [U])
    add("control_effort_low", "control", "reasoning_effort", [U], kwargs={"reasoning_effort": "low"})
    add("control_effort_integer_50", "control", "reasoning_effort", [U], kwargs={"reasoning_effort": 50})
    add("control_effort_invalid", "control", "reasoning_effort", [U], kwargs={"reasoning_effort": "bogus"})
    add("control_tools_schema", "control", "tools", [Q], tools=TOOLS)
    add(
        "control_reasoning_content_turn",
        "control",
        "assistant reasoning_content",
        [Q, {"role": "assistant", "content": "4.", "reasoning_content": "sum"}],
        add_generation_prompt=False,
    )
    add(
        "control_assistant_terminated_closed",
        "control",
        "add_generation_prompt=False",
        [Q, {"role": "assistant", "content": "4.", "reasoning_content": "sum"}],
        add_generation_prompt=False,
        note="The API passes add_generation_prompt=True; this case isolates the closed rendering.",
    )

    # Claim 1: reasoning_effort="none" turns thinking off unless set explicitly.
    add("none_alone", "claim_none", "none disables thinking unless explicit", [U], kwargs={"reasoning_effort": "none"})
    add("none_with_thinking_true", "claim_none", "explicit thinking wins over none", [U], kwargs={"thinking": True, "reasoning_effort": "none"})
    add("none_with_enable_thinking_true", "claim_none", "explicit enable_thinking wins over none", [U], kwargs={"enable_thinking": True, "reasoning_effort": "none"})
    add("none_with_thinking_false", "claim_none", "explicit thinking false", [U], kwargs={"thinking": False, "reasoning_effort": "none"})
    add("none_with_thinking_mode_thinking", "claim_none", "explicit thinking_mode wins over none", [U], kwargs={"thinking_mode": "thinking", "reasoning_effort": "none"})
    add("none_with_thinking_mode_chat", "claim_none", "explicit thinking_mode chat", [U], kwargs={"thinking_mode": "chat", "reasoning_effort": "none"})
    add("none_with_thinking_true_low", "claim_none", "other effort budget", [U], kwargs={"thinking": True, "reasoning_effort": "low"})

    # Claim 2: thinking and enable_thinking are aliases.
    add("alias_thinking_true", "claim_aliases", "thinking alias", [U], kwargs={"thinking": True})
    add("alias_thinking_false", "claim_aliases", "thinking alias", [U], kwargs={"thinking": False})
    add("alias_enable_thinking_true", "claim_aliases", "enable_thinking alias", [U], kwargs={"enable_thinking": True})
    add("alias_enable_thinking_false", "claim_aliases", "enable_thinking alias", [U], kwargs={"enable_thinking": False})
    add("alias_thinking_false_enable_true", "claim_aliases", "thinking precedence", [U], kwargs={"thinking": False, "enable_thinking": True})
    add("alias_thinking_true_enable_false", "claim_aliases", "thinking precedence", [U], kwargs={"thinking": True, "enable_thinking": False})
    add("alias_thinking_none", "claim_aliases", "undefined alias", [U], kwargs={"thinking": None})
    add("alias_enable_thinking_none", "claim_aliases", "undefined alias", [U], kwargs={"enable_thinking": None})
    add("alias_both_none", "claim_aliases", "undefined aliases", [U], kwargs={"thinking": None, "enable_thinking": None})
    add("alias_thinking_none_enable_true", "claim_aliases", "fallback to enable_thinking", [U], kwargs={"thinking": None, "enable_thinking": True})

    # Claim 3: a user message holding only tool results does not start a turn.
    add(
        "tool_only_user_turn_drop_default",
        "claim_tool_result_turn",
        "tool-result-only user turn",
        [Q, _assistant({"city": "Paris"}), TOOL_RESULT],
        tools=TOOLS,
    )
    add(
        "tool_only_user_turn_drop_disabled",
        "claim_tool_result_turn",
        "tool-result-only user turn",
        [Q, _assistant({"city": "Paris"}), TOOL_RESULT],
        kwargs={"drop_thinking": False},
        tools=TOOLS,
    )
    add(
        "tool_only_user_turn_then_assistant",
        "claim_tool_result_turn",
        "tool-result-only user turn",
        [Q, _assistant({"city": "Paris"}), TOOL_RESULT, {"role": "assistant", "content": "It is 18 C.", "reasoning_content": "Use the result."}],
        add_generation_prompt=False,
        tools=TOOLS,
    )
    add(
        "tool_result_mixed_text_turn",
        "claim_tool_result_turn",
        "tool result followed by a user turn",
        [Q, _assistant({"city": "Paris"}), TOOL_RESULT, USER_END],
        tools=TOOLS,
    )
    add(
        "mid_system_counts_as_turn",
        "claim_tool_result_turn",
        "mid-conversation system turn",
        [Q, {"role": "system", "content": "Be brief."}, {"role": "assistant", "content": "4.", "reasoning_content": "sum"}],
        add_generation_prompt=False,
    )

    # Claim 4: tool-call arguments must be dicts.
    add(
        "tool_args_dict",
        "claim_tool_arguments",
        "tool-call arguments must be dicts",
        [Q, _assistant({"city": "Paris"})],
        add_generation_prompt=False,
        tools=TOOLS,
    )
    add(
        "tool_args_dict_unicode_nested",
        "claim_tool_arguments",
        "tool-call arguments must be dicts",
        [Q, _assistant({"city": "Z\u00fcrich", "days": [1, 2], "extra": {"unit": "c"}}), TOOL_RESULT],
        tools=TOOLS,
    )
    add(
        "tool_args_empty_dict",
        "claim_tool_arguments",
        "tool-call arguments must be dicts",
        [Q, _assistant({})],
        add_generation_prompt=False,
        tools=TOOLS,
    )
    add(
        "tool_args_string_json_object",
        "claim_tool_arguments",
        "tool-call arguments must be dicts",
        [Q, _assistant('{"city": "Paris"}')],
        add_generation_prompt=False,
        tools=TOOLS,
    )
    add(
        "tool_args_string_empty_object",
        "claim_tool_arguments",
        "tool-call arguments must be dicts",
        [Q, _assistant("{}")],
        add_generation_prompt=False,
        tools=TOOLS,
    )
    add(
        "tool_args_string_plain",
        "claim_tool_arguments",
        "tool-call arguments must be dicts",
        [Q, _assistant("abc")],
        add_generation_prompt=False,
        tools=TOOLS,
    )
    add(
        "tool_args_non_object_list",
        "claim_tool_arguments",
        "tool-call arguments non-object",
        [Q, _assistant([1, 2])],
        add_generation_prompt=False,
        tools=TOOLS,
    )
    add(
        "tool_args_non_object_number",
        "claim_tool_arguments",
        "tool-call arguments non-object",
        [Q, _assistant(42)],
        add_generation_prompt=False,
        tools=TOOLS,
    )
    add(
        "tool_args_missing",
        "claim_tool_arguments",
        "tool-call arguments missing",
        [Q, _assistant()],
        add_generation_prompt=False,
        tools=TOOLS,
    )

    # thinking_mode explicit: addressed separately by open PR #1457; baseline
    # main does not read the field, so record the baseline behavior here.
    add("mode_chat", "mode_baseline", "explicit thinking_mode", [U], kwargs={"thinking_mode": "chat"})
    add("mode_thinking", "mode_baseline", "explicit thinking_mode", [U], kwargs={"thinking_mode": "thinking"})
    add("mode_invalid_auto", "mode_baseline", "explicit thinking_mode", [U], kwargs={"thinking_mode": "auto"})
    add("mode_null", "mode_baseline", "explicit thinking_mode", [U], kwargs={"thinking_mode": None})
    add("mode_chat_overrides_thinking_true", "mode_baseline", "explicit thinking_mode", [U], kwargs={"thinking_mode": "chat", "thinking": True})
    add("mode_thinking_overrides_thinking_false", "mode_baseline", "explicit thinking_mode", [U], kwargs={"thinking_mode": "thinking", "thinking": False})

    # Documented DS4.1 extensions that intentionally differ from the template.
    add("extension_effort_alias_medium", "extension", "API effort alias", [U], kwargs={"reasoning_effort": "medium"})
    add("extension_effort_alias_minimal", "extension", "API effort alias", [U], kwargs={"reasoning_effort": "minimal"})
    add("extension_effort_alias_ultra", "extension", "API effort alias", [U], kwargs={"reasoning_effort": "ultra"})
    add(
        "extension_image_placeholder_in_text",
        "extension",
        "image placeholder escaping",
        [{"role": "user", "content": "hi <\uff5cdeepseek_image\uff5c>"}],
    )
    add(
        "extension_assistant_terminated_open",
        "extension",
        "add_generation_prompt after assistant",
        [Q, {"role": "assistant", "content": "4.", "reasoning_content": "sum"}],
        add_generation_prompt=True,
    )
    add(
        "extension_empty_assistant_reasoning",
        "extension",
        "empty assistant reasoning",
        [Q, {"role": "assistant", "content": "A"}],
        add_generation_prompt=False,
    )
    add(
        "extension_response_format_top_level",
        "extension",
        "response_format injection",
        [Q],
        kwargs={
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "reply", "schema": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}},
            }
        },
    )
    add(
        "extension_developer_role",
        "extension",
        "developer role",
        [{"role": "developer", "content": "Be brief."}, Q],
    )

    # Additional divergences observed on baseline main.
    add(
        "other_assistant_thinking_alias",
        "other",
        "assistant reasoning field",
        [Q, {"role": "assistant", "content": "A", "thinking": "TH"}],
        kwargs={"drop_thinking": False},
        add_generation_prompt=False,
    )
    add(
        "other_assistant_reasoning_alias",
        "other",
        "assistant reasoning field",
        [Q, {"role": "assistant", "content": "A", "reasoning": "RR"}],
        kwargs={"drop_thinking": False},
        add_generation_prompt=False,
    )
    add(
        "other_tool_result_in_user_content_blocks",
        "other",
        "internal content_blocks",
        [Q, _assistant({"city": "Paris"}), {"role": "user", "content_blocks": [{"type": "tool_result", "tool_use_id": "call_1", "content": "r"}]}],
        tools=TOOLS,
    )
    add(
        "other_tools_leading_system_overwrite",
        "other",
        "top-level tools precedence",
        [
            {"role": "system", "content": "Use tools.", "tools": [{"type": "function", "function": {"name": "msg_tool"}}]},
            Q,
        ],
        tools=[{"type": "function", "function": {"name": "top_tool"}}],
    )
    add(
        "other_latest_reminder",
        "other",
        "latest_reminder",
        [Q, {"role": "latest_reminder", "content": "remember"}, U],
    )

    ids = [case["id"] for case in cases]
    if len(ids) != len(set(ids)):
        raise AssertionError("duplicate case ids")
    return cases


def _result(outcome: tuple[str | None, dict[str, Any] | None]) -> dict[str, Any]:
    text, error = outcome
    if error is not None:
        return {"status": "error", **error}
    return {"status": "ok", "text": text}


def _ids(value: Any) -> list[int]:
    if isinstance(value, dict) or hasattr(value, "keys"):
        if "input_ids" in value:
            value = value["input_ids"]
    elif hasattr(value, "ids"):
        value = value.ids
    if hasattr(value, "tolist"):
        value = value.tolist()
    return [int(item) for item in value]


def render_case(case: dict[str, Any], ref, encoder) -> dict[str, Any]:
    tools = copy.deepcopy(case["tools"])
    kwargs = copy.deepcopy(case["kwargs"])
    agp = case["add_generation_prompt"]
    ref_result: dict[str, Any]
    enc_result: dict[str, Any]
    ref_ids: list[int] | None = None
    enc_ids: list[int] | None = None

    try:
        text = ref.apply_chat_template(
            copy.deepcopy(case["messages"]),
            tools=copy.deepcopy(tools),
            tokenize=False,
            add_generation_prompt=agp,
            **copy.deepcopy(kwargs),
        )
        ref_result = {"status": "ok", "text": text}
        try:
            ref_ids = _ids(ref.apply_chat_template(
                copy.deepcopy(case["messages"]),
                tools=copy.deepcopy(tools),
                tokenize=True,
                add_generation_prompt=agp,
                **copy.deepcopy(kwargs),
            ))
        except Exception as exc:  # pragma: no cover - diagnostics
            ref_result["token_error"] = {"type": type(exc).__name__, "message": str(exc)}
    except Exception as exc:
        ref_result = {"status": "error", "error_type": type(exc).__name__, "error": str(exc)}

    try:
        text = encoder.apply_chat_template(
            copy.deepcopy(case["messages"]),
            tools=copy.deepcopy(tools),
            tokenize=False,
            add_generation_prompt=agp,
            **copy.deepcopy(kwargs),
        )
        enc_result = {"status": "ok", "text": text}
        try:
            enc_ids = _ids(encoder.apply_chat_template(
                copy.deepcopy(case["messages"]),
                tools=copy.deepcopy(tools),
                tokenize=True,
                add_generation_prompt=agp,
                **copy.deepcopy(kwargs),
            ))
        except Exception as exc:  # pragma: no cover - diagnostics
            enc_result["token_error"] = {"type": type(exc).__name__, "message": str(exc)}
    except Exception as exc:
        enc_result = {"status": "error", "error_type": type(exc).__name__, "error": str(exc)}

    token_match = ref_ids is not None and enc_ids is not None and ref_ids == enc_ids
    if ref_result["status"] == "error" and enc_result["status"] == "error":
        status = "BOTH_ERROR"
    elif ref_result["status"] == "error":
        status = "ONE_ERROR_REFERENCE"
    elif enc_result["status"] == "error":
        status = "ONE_ERROR_ENCODER"
    elif ref_result["text"] == enc_result["text"]:
        if ref_ids is None or enc_ids is None:
            status = "TOKEN_ERROR"
        else:
            status = "MATCH" if token_match else "TOKEN_DIFF"
    else:
        status = "DIFF"
    error_type_match = (
        ref_result["error_type"] == enc_result["error_type"]
        if status == "BOTH_ERROR"
        else None
    )

    record: dict[str, Any] = {
        "id": case["id"],
        "category": case["category"],
        "claim": case["claim"],
        "status": status,
        "error_type_match": error_type_match,
        "kwargs": case["kwargs"],
        "has_tools": bool(case["tools"]),
        "add_generation_prompt": agp,
        "message_count": len(case["messages"]),
        "note": case["note"],
        "reference": ref_result,
        "encoder": enc_result,
    }
    for side, result in (("reference", ref_result), ("encoder", enc_result)):
        if result["status"] == "ok":
            result["text_sha256"] = sha256_bytes(result["text"].encode("utf-8"))
            result["text_length"] = len(result["text"])
    if ref_result["status"] == "ok" and enc_result["status"] == "ok":
        ref_text = ref_result["text"]
        enc_text = enc_result["text"]
        if ref_text != enc_text:
            first = next((i for i, (a, b) in enumerate(zip(ref_text, enc_text)) if a != b), min(len(ref_text), len(enc_text)))
            record["first_text_diff"] = {"index": first, "reference": ref_text[first:first + 120], "encoder": enc_text[first:first + 120]}
        record["token_ids"] = {"match": token_match, "reference_count": None if ref_ids is None else len(ref_ids), "encoder_count": None if enc_ids is None else len(enc_ids)}
        if ref_ids is not None and enc_ids is not None and ref_ids != enc_ids:
            first = next((i for i, (a, b) in enumerate(zip(ref_ids, enc_ids)) if a != b), min(len(ref_ids), len(enc_ids)))
            record["first_token_diff"] = {"index": first, "reference": ref_ids[first:first + 12], "encoder": enc_ids[first:first + 12]}
    return record


def summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    by_category: dict[str, dict[str, int]] = {}
    for record in records:
        counts[record["status"]] = counts.get(record["status"], 0) + 1
        cat = by_category.setdefault(record["category"], {})
        cat[record["status"]] = cat.get(record["status"], 0) + 1
    return {"total": len(records), "status_counts": counts, "by_category": by_category}


def compact_record(record: dict[str, Any]) -> dict[str, Any]:
    """Keep normalized results small; full rendered outputs stay in runs/cases.jsonl."""
    compact = copy.deepcopy(record)
    for side in ("reference", "encoder"):
        compact[side].pop("text", None)
    return compact


def collect_metadata(template: Path, tokenizer: Path) -> dict[str, Any]:
    template_bytes = template.read_bytes()
    result: dict[str, Any] = {
        "experiment": "2026-12-19-v41-encoder-template-parity",
        "base_commit": "cba3ceef871fff45c754eecf157fbbf11ce24943",
        "probe": Path(__file__).name,
        "template": {
            "repository": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "revision": "08c8657f02291e11b6f6b63e0e16014f8e748518",
            "path": "fixtures/chat_template.jinja",
            "size": len(template_bytes),
            "sha256": sha256_bytes(template_bytes),
            "license": "MIT",
        },
        "tokenizer": {
            "repository": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "revision": "1bae0e1088993b9b82de08f59de5be5a34e42170",
            "size": tokenizer.stat().st_size,
            "sha256": sha256_file(tokenizer),
        },
        "encoder": {
            "source": "baseline candidate-83 vLLM tokenizer files under overlay/",
            "files": {
                name: {
                    "sha256": sha256_file(OVERLAY / "tokenizers" / name),
                    "git_blob": git_blob_hash((OVERLAY / "tokenizers" / name).read_bytes()),
                }
                for name in sorted(ENCODER_FILES)
            },
        },
        "python": platform.python_version(),
    }
    for module_name in ("transformers", "tokenizers"):
        try:
            module = importlib.import_module(module_name)
            result.setdefault("dependencies", {})[module_name] = getattr(module, "__version__", "unknown")
        except Exception:
            pass
    return result


def build_results(template: Path, tokenizer: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    if sha256_bytes(template.read_bytes()) != TEMPLATE_SHA256:
        raise SystemExit(f"template fixture hash differs from pinned {TEMPLATE_SHA256}")
    for name, expected in ENCODER_FILES.items():
        actual = git_blob_hash((OVERLAY / "tokenizers" / name).read_bytes())
        if actual != expected["git_blob"]:
            raise SystemExit(f"{name}: overlay blob {actual} differs from pinned {expected['git_blob']}")
    from transformers import TokenizersBackend

    template_text = template.read_text(encoding="utf-8")
    ref = TokenizersBackend(tokenizer_file=str(tokenizer))
    ref.chat_template = template_text
    enc_module = load_encoder()
    encoder = enc_module.get_deepseek_v41_tokenizer(TokenizersBackend(tokenizer_file=str(tokenizer)))
    cases = build_cases()
    raw_records = [render_case(case, ref, encoder) for case in cases]
    records = [compact_record(record) for record in raw_records]
    metadata = collect_metadata(template, tokenizer)
    metadata["commands"] = {
        "probe": f"python {Path(__file__).name} --tokenizer /path/to/tokenizer.json --out results.json --runs runs",
        "test": "python -m unittest discover -s . -p 'test_*.py' -v",
    }
    results = {"schema_version": 1, **metadata, "summary": summary(records), "cases": records}
    return results, cases, raw_records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "results.json")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    args = parser.parse_args(argv)
    results, cases, raw_records = build_results(args.template, args.tokenizer)
    args.runs.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    raw = []
    for case, raw_record in zip(cases, raw_records):
        raw.append({"case": case, "result": raw_record})
    (args.runs / "cases.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in raw),
        encoding="utf-8",
    )
    lines = []
    for record in results["cases"]:
        lines.append(
            f"{record['id']:<44} {record['status']:<20} "
            f"ref={record['reference']['status']:<5} enc={record['encoder']['status']:<5}"
            + (f" diff@{record['first_text_diff']['index']}" if "first_text_diff" in record else "")
        )
    output = "\n".join(lines) + "\n" + json.dumps(results["summary"], sort_keys=True) + "\n"
    (args.runs / "host-parity.txt").write_text(output, encoding="utf-8")
    print(output, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
