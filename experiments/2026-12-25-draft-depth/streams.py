"""streams.py OUT.json: 2 and 4 streams started together, many different prompts, by kind of text (localhost:8000).
Temperature 0, thinking off, 384 tokens each. Per batch: tokens, seconds from the last first token to the last token."""
import concurrent.futures as cf, hashlib, json, sys, time, urllib.request
T = ["tidal power", "railway signals", "bread ovens", "glacier mapping", "chess clocks", "coral reefs", "typewriters", "satellite orbits",
     "beekeeping", "bridge cables", "desert farming", "violin making", "harbour cranes", "mountain rescue", "paper mills", "weather balloons"]
L = ["Python", "Rust", "Go", "TypeScript", "Java", "C", "Kotlin", "Ruby"]
C = ["LRU cache", "rate limiter", "CSV parser", "priority queue", "retry helper", "trie", "matrix class", "event bus"]
def prose(i): return f"Write a 400-word essay about {T[i % 16]} for a general reader, number {i}."
def code(i): return f"Write a complete {L[i % 8]} {C[(i * 3 + i // 8) % 8]} with unit tests. Variant {i}."
def table(i): return f"Return a compact JSON array of 60 objects with the fields id, name, country, year and score about {T[i % 16]}. Only JSON. Set {i}."
KINDS = {"prose": (prose,) * 4, "code": (code,) * 4, "structured": (table,) * 4, "mixed": (table, prose, code, prose)}
def ask(p):
    b = {"model": "deepseek-v4.1-flash", "messages": [{"role": "user", "content": p}], "temperature": 0, "max_tokens": 384, "stream": True,
         "stream_options": {"include_usage": True}, "chat_template_kwargs": {"thinking": False, "enable_thinking": False}}
    r = urllib.request.Request("http://localhost:8000/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    first = last = None; n = 0; text = []; used = 0
    for line in urllib.request.urlopen(r, timeout=300):
        if not line.startswith(b"data: {"): continue
        d = json.loads(line[6:]); used = (d.get("usage") or {}).get("completion_tokens", used)
        c = d["choices"][0]["delta"].get("content") if d["choices"] else None
        if c: last = time.perf_counter(); first = first or last; n += 1; text.append(c)
    return {"first": first, "last": last, "events": n, "tokens": used, "sha": hashlib.sha256("".join(text).encode()).hexdigest()[:12]}
out = []; k = 0
with cf.ThreadPoolExecutor(4) as x:
    [f.result() for f in [x.submit(ask, f"Warm up {i}: count to 50.") for i in range(4)]]
    for streams, rounds in ((4, 7), (2, 6)):
        for r in range(rounds):
            for kind, fs in KINDS.items():
                ps = [fs[j](k + j) for j in range(streams)]; k += streams
                t0 = time.perf_counter(); s = [f.result() for f in [x.submit(ask, p) for p in ps]]
                out.append({"streams": streams, "kind": kind, "wall": max(a["last"] for a in s) - t0, "runs": s})
json.dump(out, open(sys.argv[1], "w"))
for streams in (4, 2):
    for kind in KINDS:
        b = [o for o in out if o["streams"] == streams and o["kind"] == kind]; tok = sum(a["tokens"] for o in b for a in o["runs"])
        print(streams, kind, f"{tok / sum(o['wall'] for o in b):.1f} tok/s", "tokens a step", round(tok / sum(a["events"] for o in b for a in o["runs"]), 3))
