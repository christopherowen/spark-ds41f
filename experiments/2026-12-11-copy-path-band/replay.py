"""Replay one rebuilt RIPAL request: N rounds of C concurrent copies; print each read_file path.

usage: replay.py BODY.json [--rounds N] [--copies C] [--temperature T] [--logprobs K] [--url URL]
"""
import argparse, json, re, threading, time, urllib.request
GOOD = re.compile(r'^/workspace/session-\d+/file-\d+\.jsonl$')
ap = argparse.ArgumentParser()
ap.add_argument("body"); ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--copies", type=int, default=1)
ap.add_argument("--temperature", type=float); ap.add_argument("--logprobs", type=int, default=0)
ap.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions"); ap.add_argument("--label", default="")
a = ap.parse_args()
base = json.load(open(a.body))
if a.temperature is not None: base["temperature"] = a.temperature
if a.logprobs: base["logprobs"] = True; base["top_logprobs"] = a.logprobs

def one(results, i):
    t0 = time.time()
    req = urllib.request.Request(a.url, json.dumps(base).encode(), {"Content-Type": "application/json"})
    args, content, usage, lps, steps = "", "", {}, [], []
    with urllib.request.urlopen(req, timeout=300) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]": continue
            d = json.loads(line[6:])
            usage = d.get("usage") or usage
            for ch in d.get("choices") or []:
                delta = ch.get("delta") or {}
                for c in delta.get("tool_calls") or []:
                    f = c.get("function") or {}
                    if f.get("arguments"): args += f["arguments"]; steps.append(f["arguments"])
                if delta.get("content"): content += delta["content"]
                for lp in ((ch.get("logprobs") or {}).get("content") or []):
                    lps.append((lp["token"], round(lp["logprob"], 3), [(t["token"], round(t["logprob"], 2)) for t in lp.get("top_logprobs") or []][:6]))
    try: path = json.loads(args).get("path", "") if args else ""
    except Exception: path = "UNPARSED:" + args
    results[i] = (path, usage.get("completion_tokens"), (usage.get("sink_rejection") or {}), steps, lps, round(time.time() - t0, 2), content[:80])

for rnd in range(a.rounds):
    res = [None] * a.copies
    th = [threading.Thread(target=one, args=(res, i)) for i in range(a.copies)]
    for t in th: t.start()
    for t in th: t.join()
    for i, (path, ntok, sink, steps, lps, dt, content) in enumerate(res):
        ok = "ok " if GOOD.match(path) else "BAD"
        sink_nz = {k: v for k, v in sink.items() if v}
        print(f"{a.label} round {rnd} copy {i}: {ok} {path[-28:]!r} tokens={ntok} {dt}s sink={sink_nz} steps={steps}" + (f" content={content!r}" if content else ""), flush=True)
        if lps and ok == "BAD":
            for tok, lp, top in lps:
                if "file" in tok or lp < -0.5: print("     ", repr(tok), lp, top)
