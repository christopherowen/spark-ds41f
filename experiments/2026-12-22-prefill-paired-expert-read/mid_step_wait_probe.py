#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measure mid-step prompt arrival waits during a lone 262K prefill.

When a long prompt starts alone (0 running decodes, 0 waiting prompts),
``paired-expert-read`` schedules 32,768-token (or 36,864-token) steps instead of
16,384-token (or 18,432-token) steps. A short prompt arriving mid-step waits for
that unsegmented step to finish before running ahead of the remaining chunks.

This script runs ``--repeats`` rounds (each with a fresh unique prefix salt so no
KV blocks hit). In each round, it starts one cold ~262K-token prompt at t=0 and
sends one short ~256-token probe at a staggered offset ``delay_s`` into the long
prefill, recording the short probe's TTFT and the long prompt's TTFT.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import sys
import time
import urllib.request
import uuid
from pathlib import Path


def stream_ttft(url: str, model: str, text: str, max_tokens: int, salt: str) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_salt": salt,
        "chat_template_kwargs": {"thinking": False},
    }
    headers = {"Content-Type": "application/json"}
    api_key_mod = sys.modules.get("spark_ds41f.api_key")
    if api_key_mod is not None:
        tok = api_key_mod.configured_api_key()
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
    )
    t0 = time.monotonic()
    first_s = None
    prompt_tokens = 0
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            pkt = json.loads(payload)
            choices = pkt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if (delta.get("content") or delta.get("reasoning_content")) and first_s is None:
                    first_s = time.monotonic() - t0
            usage = pkt.get("usage")
            if usage and usage.get("prompt_tokens"):
                prompt_tokens = int(usage["prompt_tokens"])
    total_s = time.monotonic() - t0
    return {
        "ttft_s": round(first_s if first_s is not None else total_s, 4),
        "total_s": round(total_s, 4),
        "prompt_tokens": prompt_tokens,
    }


def build_long_text(approx_tokens: int, tag: str) -> str:
    # ~4 tokens per segment (" alpha beta gamma 1234")
    base = (
        "Section header: distributed systems fault tolerance, memory hierarchy "
        "bandwidth analysis, cache coherence protocols, and deterministic replay. "
    )
    words = base.split()
    chunk = " ".join(f"{words[i % len(words)]}_{i % 997}" for i in range(2048))
    reps = max(1, approx_tokens // 4096)
    return f"[{tag}] " + "\n".join(f"Block {r}: {chunk}" for r in range(reps)) + "\nReply with OK."


def main(argv: list[str] | None = None) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from spark_ds41f import api_key

    api_key.install()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("url")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--long-tokens", type=int, default=262144)
    ap.add_argument(
        "--delays",
        default="0.5,0.9,1.3,1.7,2.3,2.9",
        help="comma-separated probe arrival delays (s) into each solo long prefill",
    )
    ap.add_argument("--out", help="optional JSON output file")
    args = ap.parse_args(argv)

    url = args.url.rstrip("/").removesuffix("/v1")
    delays = [float(x) for x in args.delays.split(",") if x.strip()]

    # Warm up single short request so HTTP/renderer workers are ready
    _ = stream_ttft(url, args.model, "Say OK.", 4, f"warm-{uuid.uuid4().hex}")

    rounds = []
    for idx, delay_s in enumerate(delays):
        salt_long = f"lone-long-{idx}-{uuid.uuid4().hex}"
        salt_probe = f"mid-probe-{idx}-{uuid.uuid4().hex}"
        long_text = build_long_text(args.long_tokens, salt_long)
        probe_text = (
            f"[{salt_probe}] Summarize in two words: cache locality reduces DRAM traffic. "
            * 8
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fut_long = pool.submit(stream_ttft, url, args.model, long_text, 4, salt_long)
            time.sleep(delay_s)
            fut_probe = pool.submit(stream_ttft, url, args.model, probe_text, 8, salt_probe)
            res_probe = fut_probe.result()
            res_long = fut_long.result()
        rec = {
            "round": idx,
            "delay_s": delay_s,
            "probe_ttft_s": res_probe["ttft_s"],
            "probe_tokens": res_probe["prompt_tokens"],
            "long_ttft_s": res_long["ttft_s"],
            "long_tokens": res_long["prompt_tokens"],
        }
        print(json.dumps(rec), flush=True)
        rounds.append(rec)

    probe_waits = [r["probe_ttft_s"] for r in rounds]
    summary = {
        "rounds": len(rounds),
        "probe_ttft_median_s": round(statistics.median(probe_waits), 4),
        "probe_ttft_mean_s": round(statistics.fmean(probe_waits), 4),
        "probe_ttft_p90_s": round(sorted(probe_waits)[int(0.9 * (len(probe_waits) - 1))], 4),
        "probe_ttft_max_s": round(max(probe_waits), 4),
        "details": rounds,
    }
    print("MID_STEP_WAIT_SUMMARY " + json.dumps(summary, sort_keys=True), flush=True)
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
