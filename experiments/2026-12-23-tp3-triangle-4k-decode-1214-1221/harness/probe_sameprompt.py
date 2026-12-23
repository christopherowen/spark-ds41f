#!/usr/bin/env python3
"""#1473-methodology probe: engine-side step_ms + tokens/step + per-stream at c1/c16.

Replicates the decode-point schema from christopherowen/spark-ds41f#1473:
  points: prose/code x c1/c16 x 4 rounds (+1 discarded warmup per case)
  max_tokens=256, temp 0, chat_template_kwargs {"thinking": false}
Engine-side metrics via /metrics deltas around each round:
  vllm:iteration_tokens_total        -> engine steps + tokens (tokens/step)
  vllm:request_decode_time_seconds   -> decode-phase time per request
  vllm:spec_decode_num_*_total       -> acceptance (accepted/verified, accepted/drafts)
Client-side: per-request ttft/decode_tps via SSE (same parse as ring_bench_c8).
step_ms = wall*1000/delta_steps (includes prefill steps; ~1-2% contamination
at c16, identical methodology across stacks -> fair A/B).
ZERO cluster lifecycle: HTTP + metrics only.

Usage: python3 ring_probe_1473.py <stack-label>
"""
import json, time, threading, urllib.request, hashlib, statistics, sys

URL = "http://192.168.0.169:8000/v1/chat/completions"
MODELS_URL = "http://192.168.0.169:8000/v1/models"
METRICS_URL = "http://192.168.0.169:8000/metrics"
MODEL = "deepseek-v4.1-flash"
PROMPTS_PATH = "/tmp/ring_prompts.json"
STACK = sys.argv[1] if len(sys.argv) > 1 else "unknown"
OUT_PATH = "/tmp/ring_probe_1473_%s_%s.jsonl" % (STACK, time.strftime("%Y%m%dT%H%M%S"))
CASES = ["prose", "code"]
CONCURRENCY = [8]
ROUNDS = 3
MAX_TOKENS = 256
CKW = {"thinking": True}


def log(obj):
    line = json.dumps(obj, default=str)
    with open(OUT_PATH, "a") as f:
        f.write(line + "\n")
        f.flush()
    print(line, flush=True)


def fetch_metrics_raw():
    req = urllib.request.Request(METRICS_URL)
    with urllib.request.urlopen(req, timeout=15) as r:
        return r.read().decode("utf-8", "replace")


def parse_snapshot(txt):
    m = {}
    for ln in txt.splitlines():
        if ln.startswith("#") or not ln.strip():
            continue
        parts = ln.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        name, val = parts
        try:
            v = float(val)
        except ValueError:
            continue
        base = name.split("{")[0]
        m[base] = m.get(base, 0.0) + v
    d = {}
    if "vllm:iteration_tokens_total_sum" in m and "vllm:iteration_tokens_total_count" in m:
        d["steps"] = m["vllm:iteration_tokens_total_count"]
        d["tokens"] = m["vllm:iteration_tokens_total_sum"]
    else:
        inf_key = 'vllm:iteration_tokens_total{le="+Inf"}'
        d["steps"] = m.get(inf_key, 0.0)
        toks, prev = 0.0, 0.0
        les = []
        for k, v in m.items():
            if k.startswith("vllm:iteration_tokens_total{le=") and k != inf_key:
                try:
                    les.append((float(k.split('le="')[1].rstrip('"}')), v))
                except ValueError:
                    pass
        for le, v in sorted(les):
            toks += (v - prev) * le
            prev = v
        d["tokens"] = toks
    d["decode_time"] = m.get("vllm:request_decode_time_seconds_sum", 0.0)
    d["decode_n"] = m.get("vllm:request_decode_time_seconds_count", 0.0)
    d["accepted"] = m.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)
    d["verified"] = m.get("vllm:spec_decode_num_verified_tokens_total", 0.0)
    d["drafts"] = m.get("vllm:spec_decode_num_drafts_total", 0.0)
    d["running"] = m.get("vllm:num_requests_running", None)
    return d


def one_request(prompt):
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
        content_chars = 0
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
            "completion_tokens": completion_tokens,
            "reasoning_tokens": reasoning_tokens,
            "content_chars": content_chars,
            "finish_reason": finish,
            "decode_tps": round(dec_tps, 2) if dec_tps else None,
            "output_sha256": hashlib.sha256("".join(parts).encode()).hexdigest()[:16],
        }
    except Exception as e:
        res = {"ok": False, "error": repr(e)[:200]}
    return res


def run_round(case, c, rnd, prompts):
    m0 = parse_snapshot(fetch_metrics_raw())
    offset = rnd % len(prompts)
    chosen = [prompts[offset % len(prompts)]] * c
    barrier = threading.Barrier(c + 1)
    results = [None] * c

    def worker(i):
        barrier.wait()
        results[i] = one_request(chosen[i])

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(c)]
    t_start = time.perf_counter()
    for t in threads:
        t.start()
    barrier.wait()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t_start
    m1 = parse_snapshot(fetch_metrics_raw())

    dsteps = m1["steps"] - m0["steps"]
    dtokens = m1["tokens"] - m0["tokens"]
    ddecode_t = m1["decode_time"] - m0["decode_time"]
    ddecode_n = m1["decode_n"] - m0["decode_n"]
    daccepted = m1["accepted"] - m0["accepted"]
    dverified = m1["verified"] - m0["verified"]
    ddrafts = m1["drafts"] - m0["drafts"]

    oks = [r for r in results if r and r.get("ok")]
    total_tok = sum(r.get("completion_tokens") or 0 for r in oks)
    per_stream = [r["decode_tps"] for r in oks if r.get("decode_tps")]
    ttfts = [r["ttft_s"] for r in oks if r.get("ttft_s") is not None]
    return {
        "case": case, "c": c, "round": rnd,
        "wall_s": round(wall, 3),
        "ok": len(oks), "failed": c - len(oks),
        "agg_tps": round(total_tok / wall, 2) if wall > 0 else None,
        "per_stream_decode_median": round(statistics.median(per_stream), 2) if per_stream else None,
        "ttft_median": round(statistics.median(ttfts), 3) if ttfts else None,
        "ttft_max": round(max(ttfts), 3) if ttfts else None,
        "engine_steps": int(dsteps),
        "step_ms": round(wall * 1000 / dsteps, 2) if dsteps > 0 else None,
        "tokens_per_step": round(dtokens / dsteps, 3) if dsteps > 0 else None,
        "acceptance_verified": round(daccepted / dverified, 3) if dverified > 0 else None,
        "acceptance_drafts": round(daccepted / ddrafts, 3) if ddrafts > 0 else None,
        "req_decode_time_mean_s": round(ddecode_t / ddecode_n, 3) if ddecode_n > 0 else None,
        "finish_reasons": sorted({str(r.get("finish_reason")) for r in oks}),
        "outputs_distinct": len({r.get("output_sha256") for r in oks}),
        "errors": [r.get("error") for r in results if r and not r.get("ok")][:2],
    }


def med(values):
    return round(statistics.median(values), 2) if values else None


def main():
    prompts = json.load(open(PROMPTS_PATH))
    models = json.loads(urllib.request.urlopen(
        urllib.request.Request(MODELS_URL), timeout=10).read().decode())
    served = [m["id"] for m in models.get("data", [])]
    log({"event": "pre", "stack": STACK, "served": served, "endpoint": URL,
         "model": MODEL, "max_tokens": MAX_TOKENS, "temperature": 0,
         "chat_template_kwargs": CKW, "points": "prose/code x c1/c16"})
    if MODEL not in served:
        log({"event": "fatal", "error": "model %s not served; got %s" % (MODEL, served)})
        sys.exit(1)

    for case in CASES:
        for c in CONCURRENCY:
            w = run_round(case, c, 99, prompts[case])
            log({"event": "warmup_discarded", **w})
    for rnd in range(ROUNDS):
        for case in CASES:
            for c in CONCURRENCY:
                r = run_round(case, c, rnd, prompts[case])
                log({"event": "point", **r})
        log({"event": "round_done", "round": rnd, "ts": time.time()})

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
            "step_ms_median": med([r["step_ms"] for r in rows if r.get("step_ms")]),
            "step_ms_range": [min(r["step_ms"] for r in rows if r.get("step_ms")),
                              max(r["step_ms"] for r in rows if r.get("step_ms"))] if any(r.get("step_ms") for r in rows) else None,
            "tokens_per_step_median": med([r["tokens_per_step"] for r in rows if r.get("tokens_per_step")]),
            "per_stream_median": med([r["per_stream_decode_median"] for r in rows if r.get("per_stream_decode_median")]),
            "agg_tps_median": med([r["agg_tps"] for r in rows if r.get("agg_tps")]),
            "ttft_median": med([r["ttft_median"] for r in rows if r.get("ttft_median")]),
            "acceptance_verified_median": med([r["acceptance_verified"] for r in rows if r.get("acceptance_verified")]),
            "failed_total": sum(r["failed"] for r in rows),
        })
    log({"event": "summary", "stack": STACK, "points": summary})
    print("DONE", flush=True)


if __name__ == "__main__":
    main()