#!/usr/bin/env python3
"""Decode-concurrency sweep for the live DS4F ring endpoint.

Replicates the spark-ds41f 1209 tp3-triangle-4k decode-suite methodology:
  - cases: prose / code (lab DISTINCT_*_PROMPTS corpus, extracted verbatim)
  - concurrency: 1, 2, 4, 8   rounds per point: 6 (+1 discarded warmup per case)
  - greedy temp 0, max_tokens 256, chat_template_kwargs {"thinking": false}
    (the report's exact literal), seed-fixed prompt rotation per round
  - SSE streaming with include_usage; per-request ttft/first/last, completion
    and reasoning tokens, finish reason, output hash
  - aggregate tps = sum(completion_tokens)/round wall; per-stream decode tps
    = completion/(last-first)

ZERO cluster lifecycle: HTTP only, no ssh, no docker, no cooling, no reboot.
"""
import json, time, threading, urllib.request, hashlib, statistics, sys, os

URL = "http://192.168.0.169:8000/v1/chat/completions"
MODELS_URL = "http://192.168.0.169:8000/v1/models"
METRICS_URL = "http://192.168.0.169:8000/metrics"
MODEL = "deepseek-v4.1-flash"
PROMPTS_PATH = "/tmp/ring_prompts.json"
OUT_PATH = "/tmp/ring_bench_1221_distinct.jsonl"
CASES = ["prose", "code"]
CONCURRENCY = [8]
ROUNDS = 3
MAX_TOKENS = 256
CKW = {"thinking": False}


def log(obj):
    line = json.dumps(obj, default=str)
    with open(OUT_PATH, "a") as f:
        f.write(line + "\n")
        f.flush()
    print(line, flush=True)


def engine_load():
    """Best-effort pre-run load check (self-traffic contamination caveat)."""
    try:
        req = urllib.request.Request(METRICS_URL)
        with urllib.request.urlopen(req, timeout=10) as r:
            txt = r.read().decode("utf-8", "replace")
        running = waiting = None
        for ln in txt.splitlines():
            if ln.startswith("vllm:num_requests_running"):
                running = ln.split()[-1]
            elif ln.startswith("vllm:num_requests_waiting"):
                waiting = ln.split()[-1]
        return {"num_requests_running": running, "num_requests_waiting": waiting}
    except Exception as e:
        return {"metrics_error": repr(e)[:120]}


def one_request(prompt, t_base):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "chat_template_kwargs": CKW,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    res = {"ok": False}
    try:
        t0 = time.perf_counter()
        first = last = None
        completion_tokens = reasoning_tokens = None
        content_chars = reasoning_chars = 0
        finish = None
        parts = []
        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    d = json.loads(payload)
                except Exception:
                    continue
                chs = d.get("choices") or []
                if chs:
                    delta = chs[0].get("delta") or {}
                    c = delta.get("content") or ""
                    r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    now = time.perf_counter() - t0
                    if (c or r):
                        if first is None:
                            first = now
                        last = now
                    if c:
                        content_chars += len(c)
                        parts.append(c)
                    if r:
                        reasoning_chars += len(r)
                    fr = chs[0].get("finish_reason")
                    if fr:
                        finish = fr
                u = d.get("usage")
                if u:
                    completion_tokens = u.get("completion_tokens")
                    det = u.get("completion_tokens_details") or {}
                    reasoning_tokens = det.get("reasoning_tokens")
        dec_tps = None
        if completion_tokens and first is not None and last is not None and last > first:
            dec_tps = completion_tokens / (last - first)
        res = {
            "ok": True,
            "ttft_s": round(first, 4) if first is not None else None,
            "first_s": round(first, 4) if first is not None else None,
            "last_s": round(last, 4) if last is not None else None,
            "completion_tokens": completion_tokens,
            "reasoning_tokens": reasoning_tokens,
            "content_chars": content_chars,
            "reasoning_chars": reasoning_chars,
            "finish_reason": finish,
            "decode_tps": round(dec_tps, 2) if dec_tps else None,
            "output_sha256": hashlib.sha256("".join(parts).encode()).hexdigest()[:16],
        }
    except Exception as e:
        res = {"ok": False, "error": repr(e)[:200]}
    return res


def run_round(case, c, rnd, prompts):
    offset = rnd % len(prompts)
    chosen = [prompts[(offset + i) % len(prompts)] for i in range(c)]
    barrier = threading.Barrier(c + 1)
    results = [None] * c

    def worker(i):
        barrier.wait()
        results[i] = one_request(chosen[i], None)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(c)]
    t_start = time.perf_counter()
    for t in threads:
        t.start()
    barrier.wait()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t_start

    oks = [r for r in results if r and r.get("ok")]
    total_tok = sum(r.get("completion_tokens") or 0 for r in oks)
    per_stream = [r["decode_tps"] for r in oks if r.get("decode_tps")]
    ttfts = [r["ttft_s"] for r in oks if r.get("ttft_s") is not None]
    reason_toks = [r.get("reasoning_tokens") for r in oks if r.get("reasoning_tokens") is not None]
    return {
        "case": case, "c": c, "round": rnd,
        "wall_s": round(wall, 3),
        "ok": len(oks), "failed": c - len(oks),
        "agg_tps": round(total_tok / wall, 2) if wall > 0 else None,
        "per_stream_decode_median": round(statistics.median(per_stream), 2) if per_stream else None,
        "ttft_median": round(statistics.median(ttfts), 3) if ttfts else None,
        "ttft_max": round(max(ttfts), 3) if ttfts else None,
        "reasoning_share": round(sum(reason_toks) / total_tok, 3) if total_tok and reason_toks else 0.0,
        "finish_reasons": sorted({r.get("finish_reason") for r in oks}),
        "outputs_distinct": len({r.get("output_sha256") for r in oks}),
        "errors": [r.get("error") for r in results if r and not r.get("ok")][:2],
    }


def med(values):
    return round(statistics.median(values), 2) if values else None


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    prompts = json.load(open(PROMPTS_PATH))
    models = json.loads(urllib.request.urlopen(
        urllib.request.Request(MODELS_URL), timeout=10).read().decode())
    served = [m["id"] for m in models.get("data", [])]
    log({"event": "pre", "served": served, "load": engine_load(),
         "endpoint": URL, "model": MODEL, "max_tokens": MAX_TOKENS,
         "temperature": 0, "chat_template_kwargs": CKW})
    if MODEL not in served:
        log({"event": "fatal", "error": f"model {MODEL} not served; got {served}"})
        sys.exit(1)

    if mode == "smoke":
        r = run_round("prose", 1, 0, prompts["prose"])
        log({"event": "smoke", **r})
        print("DONE", flush=True)
        return

    # full sweep: warmup (discarded) then 6 rounds per (case, c) point
    for case in CASES:
        w = run_round(case, 1, 99, prompts[case])
        log({"event": "warmup_discarded", **w})
    for rnd in range(ROUNDS):
        for case in CASES:
            for c in CONCURRENCY:
                r = run_round(case, c, rnd, prompts[case])
                log({"event": "point", **r})
        log({"event": "round_done", "round": rnd, "ts": time.time()})

    # summary: medians across rounds per point
    lines = open(OUT_PATH).read().splitlines()
    pts = {}
    for ln in lines:
        try:
            d = json.loads(ln)
        except Exception:
            continue
        if d.get("event") == "point":
            pts.setdefault((d["case"], d["c"]), []).append(d)
    summary = []
    for (case, c), rows in sorted(pts.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        summary.append({
            "case": case, "c": c, "n": len(rows),
            "agg_tps_median": med([r["agg_tps"] for r in rows if r["agg_tps"]]),
            "agg_tps_range": [min(r["agg_tps"] for r in rows if r["agg_tps"]),
                              max(r["agg_tps"] for r in rows if r["agg_tps"])] if rows else None,
            "per_stream_median": med([r["per_stream_decode_median"] for r in rows if r["per_stream_decode_median"]]),
            "ttft_median": med([r["ttft_median"] for r in rows if r["ttft_median"]]),
            "reasoning_share": med([r["reasoning_share"] for r in rows]),
            "failed_total": sum(r["failed"] for r in rows),
        })
    log({"event": "summary", "points": summary})
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
