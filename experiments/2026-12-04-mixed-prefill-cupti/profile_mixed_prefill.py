#!/usr/bin/env python3
"""Capture a CUPTI trace of a 32K prefill running concurrently with 11 active decode streams (stall-11 regime)."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import threading
import time
import urllib.request
import uuid


def post(base: str, path: str, body: dict | None = None, timeout: int = 600):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(body or {}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        ct = resp.headers.get("content-type", "")
        return json.load(resp) if ct.startswith("application/json") else resp.read().decode()


def make_long_prompt(target_words: int = 24000, seed: int = 7) -> str:
    rng = random.Random(seed)
    vocab = [
        "def", "return", "class", "import", "matrix", "tensor", "kernel", "stream",
        "buffer", "offset", "stride", "block", "chunk", "cache", "prefill", "decode",
        "layer", "norm", "attention", "router", "expert", "weight", "scale", "quant",
        "graph", "token", "index", "table", "memory", "worker", "stage", "device",
    ]
    lines = []
    words = 0
    i = 0
    while words < target_words:
        toks = [rng.choice(vocab) for _ in range(16)]
        lines.append(f"# row {i}: " + " ".join(toks))
        words += 18
        i += 1
    return "\n".join(lines) + "\n\nSummarize the document above in one sentence."


def run_decode_stream(base: str, model: str, idx: int, started_ev: threading.Event, stop_ev: threading.Event) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": f"Write a detailed essay about topic {idx}: distributed systems, compilers, and GPU architecture."}],
        "max_tokens": 512,
        "temperature": 0,
        "stream": True,
        "cache_salt": uuid.uuid4().hex,
        "chat_template_kwargs": {"thinking": False},
    }
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    tokens = 0
    gaps = []
    last = None
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            if stop_ev.is_set():
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            now = time.perf_counter()
            tokens += 1
            if tokens == 4:
                started_ev.set()
            if last is not None:
                gaps.append(now - last)
            last = now
    return {"idx": idx, "tokens": tokens, "max_gap_s": round(max(gaps) if gaps else 0.0, 4)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("base_url")
    parser.add_argument("--streams", type=int, default=11)
    parser.add_argument("--words", type=int, default=24000)
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    with urllib.request.urlopen(f"{base}/v1/models", timeout=60) as resp:
        model = json.load(resp)["data"][0]["id"]

    prompt = make_long_prompt(args.words, seed=7)

    # Warmup: 1 short + 1 unprofiled 32K prefill
    post(base, "/v1/chat/completions", {
        "model": model, "messages": [{"role": "user", "content": "Say hello."}],
        "max_tokens": 8, "temperature": 0, "cache_salt": uuid.uuid4().hex,
        "chat_template_kwargs": {"thinking": False},
    })
    t0 = time.perf_counter()
    warm = post(base, "/v1/chat/completions", {
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1, "temperature": 0, "cache_salt": uuid.uuid4().hex,
        "chat_template_kwargs": {"thinking": False},
    })
    warm_s = time.perf_counter() - t0
    ptok = warm["usage"]["prompt_tokens"]
    print(f"warmup pure prefill: prompt_tokens={ptok}, wall={warm_s:.3f}s ({ptok/warm_s:.1f} tok/s)", flush=True)

    # Start 11 decode streams and wait until all are actively decoding
    evs = [threading.Event() for _ in range(args.streams)]
    stop_ev = threading.Event()
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=args.streams)
    futs = [pool.submit(run_decode_stream, base, model, i, evs[i], stop_ev) for i in range(args.streams)]
    for ev in evs:
        ev.wait(timeout=60)
    time.sleep(0.3)

    # Profile mixed prefill (2 x 16K chunks + 11 decode streams)
    post(base, "/start_profile")
    t0 = time.perf_counter()
    res = post(base, "/v1/chat/completions", {
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1, "temperature": 0, "cache_salt": uuid.uuid4().hex,
        "chat_template_kwargs": {"thinking": False},
    })
    mixed_s = time.perf_counter() - t0
    post(base, "/stop_profile")

    stop_ev.set()
    stream_stats = [f.result(timeout=60) for f in futs]
    pool.shutdown(wait=True)
    max_gap = max(s["max_gap_s"] for s in stream_stats)
    print(json.dumps({
        "prompt_tokens": res["usage"]["prompt_tokens"],
        "warm_pure_s": round(warm_s, 4),
        "warm_pure_tps": round(ptok / warm_s, 1),
        "mixed_profiled_s": round(mixed_s, 4),
        "mixed_profiled_tps": round(res["usage"]["prompt_tokens"] / mixed_s, 1),
        "max_decode_gap_s": max_gap,
        "streams": args.streams,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
