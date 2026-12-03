#!/usr/bin/env python3
"""Reproducible parity probe for VLLM_DS41_CED_REPLAY_WINDOW (default 128 vs 2560).

Runs read-only requests against a live vLLM /v1/completions endpoint (from inside
the spark-ds41f container or any host with transformers + vllm tokenizer access):

  1. Cold t=0 logprob parity (default CED path vs prompt_logprobs=0 full prefill):
     - P1_lux_625         (625t, with 4 coding tools, effort=max)
     - P2_jn_626          (626t, with 4 coding tools, effort=max)
     - P3_lux_notools_125 (125t <= 128 negative control, no tools)
  2. Active CED compaction parity at 3,500t (drops [0, 940), replays [940, 3500))
     against full 3,500t prefill (prompt_logprobs=0).
  3. 17,900t chunk-straddling cold prefill (> 16,384) + warm APC prefix-hit check.
  4. Optional greedy (temperature=0.0, max_tokens=1024) Turn-1 reasoning depth on
     P1_lux_625 and P2_jn_626.

Example usage inside the vLLM container:
  python3 probes/run_ced_parity_probe.py --base-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.request
from typing import Any

from transformers import AutoTokenizer
from vllm.tokenizers.deepseek_v41 import get_deepseek_v41_tokenizer

NEUTRAL_SYSTEM = (
    "You are an autonomous software engineering assistant working in a local macOS workspace directory "
    "(`/Users/dev/village_project`). You have access to Bash, Write, Edit, and Read tools. "
    "When the user gives an open-ended creative coding task, inspect the workspace if needed and "
    "build a complete, self-contained, runnable implementation directly in the current directory."
)

P1_LUX_USER = "许愿式编程了，搞一个经典鲁西南农村整个村的html写实风格建模， 放在当前目录"
P2_JN_USER = "许愿式编程了，搞一个经典江南水乡古镇的html写实风格3D建模，放在当前目录"

CC_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Execute a bash command in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The bash command to execute"},
                    "description": {"type": "string", "description": "Short description of command"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Write content to a file on disk, creating parent directories if needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Path of the file to write"},
                    "content": {"type": "string", "description": "Full content of the file"},
                },
                "required": ["file_path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Edit",
            "description": "Replace an exact string in an existing file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                },
                "required": ["file_path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read a file from disk.",
            "parameters": {
                "type": "object",
                "properties": {"file_path": {"type": "string"}},
                "required": ["file_path"],
            },
        },
    },
]


def post_json(base_url: str, path: str, body: dict[str, Any], timeout: int = 240) -> tuple[dict[str, Any], float]:
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data, time.time() - t0


def top_probs(resp: dict[str, Any], k: int = 5) -> dict[str, float]:
    raw = resp["choices"][0]["logprobs"]["top_logprobs"][0]
    items = sorted(raw.items(), key=lambda kv: -kv[1])[:k]
    return {tok: round(math.exp(lp), 5) for tok, lp in items}


def cached_tokens(resp: dict[str, Any]) -> Any:
    details = resp.get("usage", {}).get("prompt_tokens_details") or {}
    return details.get("cached_tokens")


def render_ids(tok: Any, user_text: str, use_tools: bool) -> list[int]:
    msgs = [
        {"role": "system", "content": NEUTRAL_SYSTEM},
        {"role": "user", "content": user_text},
    ]
    rendered = tok.apply_chat_template(
        msgs,
        tools=CC_TOOLS if use_tools else None,
        tokenize=False,
        add_generation_prompt=True,
        thinking=True,
        reasoning_effort="max",
    )
    return tok.encode(rendered, add_special_tokens=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify VLLM_DS41_CED_REPLAY_WINDOW t=0 parity & compaction")
    ap.add_argument("--base-url", default=os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--model", default=os.environ.get("VLLM_MODEL", "deepseek-v4.1-flash"))
    ap.add_argument("--model-path", default=os.environ.get("MODEL_PATH", "/models"))
    ap.add_argument("--skip-greedy", action="store_true", help="Skip 1024-token greedy Turn-1 depth check")
    ap.add_argument("--skip-long", action="store_true", help="Skip 17,900t chunk-straddling + warm APC check")
    args = ap.parse_args()

    hf_tok = AutoTokenizer.from_pretrained(args.model_path)
    tok = get_deepseek_v41_tokenizer(hf_tok)

    p1_ids = render_ids(tok, P1_LUX_USER, use_tools=True)
    p2_ids = render_ids(tok, P2_JN_USER, use_tools=True)
    p3_ids = render_ids(tok, P1_LUX_USER, use_tools=False)
    print(f"Prompt lengths: P1_lux={len(p1_ids)}t, P2_jn={len(p2_ids)}t, P3_notools={len(p3_ids)}t")

    print("\n=== TEST 1: t=0 LOGPROB PARITY (DEFAULT CED vs prompt_logprobs=0 FULL) ===")
    for name, ids in [
        ("P1_lux_625", p1_ids),
        ("P2_jn_626", p2_ids),
        ("P3_lux_notools_125", p3_ids),
    ]:
        r_def, dt_def = post_json(
            args.base_url,
            "/v1/completions",
            {"model": args.model, "prompt": ids, "max_tokens": 1, "temperature": 1.0, "logprobs": 5},
        )
        r_plp, dt_plp = post_json(
            args.base_url,
            "/v1/completions",
            {
                "model": args.model,
                "prompt": ids,
                "max_tokens": 1,
                "temperature": 1.0,
                "logprobs": 5,
                "prompt_logprobs": 0,
            },
        )
        print(f"  {name} ({len(ids)}t):")
        print(f"    DEFAULT (cached={cached_tokens(r_def)}, {dt_def:.2f}s): {top_probs(r_def, 4)}")
        print(f"    FULL    (cached={cached_tokens(r_plp)}, {dt_plp:.2f}s): {top_probs(r_plp, 4)}")

    print("\n=== TEST 2: COLD 3,500t ACTIVE COMPACTION PARITY (CED vs FULL 3500) ===")
    nonce = f"CED_EXACT_CHECK_{int(time.time())}: "
    txt3500 = nonce + (
        "DeepSeek V4.1 decoder uses 20 layers of sliding-window attention with window size 128, "
        "so the exact causal receptive field is 2560 tokens. "
        * 115
    )
    ids3500 = tok.encode(txt3500, add_special_tokens=False)[:3500]
    r_cdef, dt_cdef = post_json(
        args.base_url,
        "/v1/completions",
        {"model": args.model, "prompt": ids3500, "max_tokens": 1, "temperature": 1.0, "logprobs": 5},
    )
    r_cplp, dt_cplp = post_json(
        args.base_url,
        "/v1/completions",
        {
            "model": args.model,
            "prompt": ids3500,
            "max_tokens": 1,
            "temperature": 1.0,
            "logprobs": 5,
            "prompt_logprobs": 0,
        },
    )
    t_def, t_plp = top_probs(r_cdef, 5), top_probs(r_cplp, 5)
    print(f"  DEFAULT (cached={cached_tokens(r_cdef)}, {dt_cdef:.2f}s): {t_def}")
    print(f"  FULL    (cached={cached_tokens(r_cplp)}, {dt_cplp:.2f}s): {t_plp}")
    print(f"  EXACT_5DEC_MATCH: {t_def == t_plp}")

    if not args.skip_long:
        print("\n=== TEST 3: 17,900t CHUNK-STRADDLING PREFILL + WARM APC HIT ===")
        lnonce = f"NONCE_{int(time.time())}_"
        filler = (
            lnonce
            + "The quick brown fox jumps over the lazy dog while testing 20-layer SWA CED chunk "
            "boundaries across 16384 tokens. "
        ) * 780
        long_ids = tok.encode(filler, add_special_tokens=False)[:17900]
        rc1, dtc1 = post_json(
            args.base_url,
            "/v1/completions",
            {"model": args.model, "prompt": long_ids, "max_tokens": 8, "temperature": 0.0, "logprobs": 3},
        )
        print(
            f"  COLD {len(long_ids)}t ({dtc1:.2f}s): cached={cached_tokens(rc1)}, "
            f"top3={top_probs(rc1, 3)}"
        )
        extra_ids = tok.encode(" Summarize in one word: ", add_special_tokens=False)
        rc2, dtc2 = post_json(
            args.base_url,
            "/v1/completions",
            {"model": args.model, "prompt": long_ids + extra_ids, "max_tokens": 8, "temperature": 0.0},
        )
        print(
            f"  WARM {len(long_ids)}+{len(extra_ids)}t ({dtc2:.2f}s): cached={cached_tokens(rc2)}, "
            f"out={rc2['choices'][0]['text']!r}"
        )

    if not args.skip_greedy:
        print("\n=== TEST 4: GREEDY (temp=0.0, max_tokens=1024) TURN-1 REASONING DEPTH ===")
        for name, ids in [("P1_lux_625", p1_ids), ("P2_jn_626", p2_ids)]:
            rg, dtg = post_json(
                args.base_url,
                "/v1/completions",
                {"model": args.model, "prompt": ids, "max_tokens": 1024, "temperature": 0.0},
            )
            txt = rg["choices"][0]["text"]
            comp_toks = rg["usage"]["completion_tokens"]
            think_chars = txt.find("</think>") if "</think>" in txt else len(txt)
            print(
                f"  {name}: tokens={comp_toks}, think_chars={think_chars}, "
                f"finish={rg['choices'][0]['finish_reason']} ({dtg:.2f}s)"
            )


if __name__ == "__main__":
    main()
