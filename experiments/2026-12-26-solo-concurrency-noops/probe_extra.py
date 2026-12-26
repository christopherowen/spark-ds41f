#!/usr/bin/env python3
"""Deterministic structured-c1 + peak-concurrency (c64 / c8) probe for solo-noop screening.

Measures:
1. Single-stream structured JSON decode (1 warmup + 5 timed greedy 384-token runs,
   recording median/mean tok/s and exact output SHA-256 parity).
2. Peak concurrency burst wave (1 warmup + 3 timed closed-wave bursts at
   --peak-concurrency, default 64 on tp4-ring / 8 on tp2-direct, 192 tokens each)
   to confirm burst coalescing and peak multi-stream throughput do not regress.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import statistics
import time
import urllib.request


STRUCTURED_PROMPT = (
    "Emit a strict JSON array of 12 Kubernetes Pod Disruption Budget objects for "
    "services svc-01 through svc-12 in namespace prod-mesh. Each object must have "
    "keys apiVersion, kind, metadata (name, namespace, labels.app, labels.tier), "
    "and spec (minAvailable, selector.matchLabels.app). Output raw JSON only, no markdown."
)


def _detect_model(base_url: str) -> str:
    with urllib.request.urlopen(f"{base_url}/v1/models", timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["data"][0]["id"]


async def _one_chat(
    host: str,
    port: int,
    model: str,
    prompt: str,
    max_tokens: int,
    seed: int = 42,
) -> tuple[float, int, str]:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "seed": seed,
            "max_tokens": max_tokens,
            "stream": False,
            "chat_template_kwargs": {"thinking": False},
        }
    ).encode("utf-8")
    req = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii") + body

    t0 = time.perf_counter()
    reader, writer = await asyncio.open_connection(host, port)
    try:
        writer.write(req)
        await writer.drain()
        raw = await reader.read()
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass
    dt = time.perf_counter() - t0
    _, _, payload = raw.partition(b"\r\n\r\n")
    # Handle chunked transfer encoding if present.
    text_body = payload.decode("utf-8", errors="replace").strip()
    if not text_body.startswith("{"):
        idx = text_body.find("{")
        ridx = text_body.rfind("}")
        if idx >= 0 and ridx > idx:
            text_body = text_body[idx : ridx + 1]
    parsed = json.loads(text_body)
    choice = parsed["choices"][0]["message"]
    content = (choice.get("content") or "") + (choice.get("reasoning_content") or "")
    comp_tokens = int(parsed["usage"]["completion_tokens"])
    sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return dt, comp_tokens, sha


async def _run_probe(base_url: str, peak_c: int) -> dict:
    assert base_url.startswith("http://")
    hp = base_url.removeprefix("http://").split("/")[0]
    host, port_s = hp.split(":")
    port = int(port_s)
    model = _detect_model(base_url)

    # 1. Structured C1: 1 warmup + 5 timed runs (unique salt prefix per run to avoid KV hit).
    await _one_chat(host, port, model, f"[warmup] {STRUCTURED_PROMPT}", 384)
    struct_tps: list[float] = []
    struct_shas: list[str] = []
    struct_tokens: list[int] = []
    for i in range(5):
        p = f"[run-{i:02d}] {STRUCTURED_PROMPT}"
        dt, toks, sha = await _one_chat(host, port, model, p, 384)
        struct_tps.append(toks / dt)
        struct_shas.append(sha)
        struct_tokens.append(toks)

    # 2. Peak concurrency C=peak_c: 1 warmup wave + 3 timed waves.
    async def _wave(wave_idx: int) -> tuple[float, int]:
        prompts = [
            f"[wave-{wave_idx}-req-{r:03d}] Implement a Python ring buffer class with "
            f"push, pop, peek, resize, and iterator methods plus docstrings (variant {r})."
            for r in range(peak_c)
        ]
        t0 = time.perf_counter()
        results = await asyncio.gather(
            *(_one_chat(host, port, model, pr, 192, seed=100 + r) for r, pr in enumerate(prompts))
        )
        wall = time.perf_counter() - t0
        total_toks = sum(toks for _, toks, _ in results)
        return total_toks / wall, total_toks

    await _wave(0)
    peak_waves: list[float] = []
    peak_tokens: list[int] = []
    for w in range(1, 4):
        tps, tot = await _wave(w)
        peak_waves.append(tps)
        peak_tokens.append(tot)

    return {
        "model": model,
        "structured_c1": {
            "median_tps": round(statistics.median(struct_tps), 3),
            "mean_tps": round(statistics.mean(struct_tps), 3),
            "samples_tps": [round(x, 3) for x in struct_tps],
            "tokens": struct_tokens,
            "shas": struct_shas,
            "combined_sha256": hashlib.sha256("|".join(struct_shas).encode()).hexdigest(),
        },
        f"concurrency_c{peak_c}": {
            "median_tps": round(statistics.median(peak_waves), 3),
            "mean_tps": round(statistics.mean(peak_waves), 3),
            "waves_tps": [round(x, 3) for x in peak_waves],
            "total_tokens": peak_tokens,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("url", default="http://127.0.0.1:8000", nargs="?")
    ap.add_argument("--peak-concurrency", type=int, default=64)
    args = ap.parse_args()
    out = asyncio.run(_run_probe(args.url, args.peak_concurrency))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
