# SPDX-License-Identifier: Apache-2.0
"""stall.py URL OUT: N streams write; then a new prompt of P tokens comes. Its first word, the streams' longest gap from its start until 2 s after its first word, and their pace meanwhile."""
import http.client, json, random, statistics as st, sys, threading, time
from urllib.parse import urlparse
u = urlparse(sys.argv[1]); W = "river mill spring water step door date wall miller bridge stone field corn wagon road night lamp letter winter snow bread oven village bell church market horse cart rope well garden".split()
def text(n, r): return " ".join(r.choice(W) for _ in range(n))
def ask(content, most, seen, stop=None, eos=False):
    body = {"model": "deepseek-v4.1-flash", "messages": [{"role": "user", "content": content}], "max_tokens": most, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, "ignore_eos": eos, "chat_template_kwargs": {"thinking": False}}
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=300); c.request("POST", "/v1/chat/completions", json.dumps(body), {"content-type": "application/json"}); r = c.getresponse(); n = None
    for line in r:
        if stop is not None and stop.is_set(): break
        if line.startswith(b"data: {"):
            d = json.loads(line[6:]); n = (d.get("usage") or {}).get("prompt_tokens", n)
            if any(x["delta"].get("content") for x in d["choices"]): seen.append((time.perf_counter(), sum(len(x["delta"].get("content") or "") for x in d["choices"])))
    c.close(); return n
rnd = random.Random(sys.argv[2] + str(time.time())); rows = []
for streams in (3, 15, 31):
    for size in (6144, 8192, 16384):
        for k in range(5):
            stop = threading.Event(); seen = [[] for _ in range(streams)]
            T = [threading.Thread(target=ask, args=(f"Tell a very long story about a {rnd.choice(W)} and a {rnd.choice(W)}, number {rnd.randrange(10**6)}.", 4000, s, stop, True)) for s in seen]
            for t in T: t.start()
            t0 = time.perf_counter()
            while (min(len(s) for s in seen) < 20 or time.perf_counter() - t0 < 5) and time.perf_counter() - t0 < 60: time.sleep(.05)
            mine = []; a = time.perf_counter(); n = ask(text(int(size / 1.03), rnd) + "\n\nOne word: what is this?", 4, mine); first = mine[0][0] if mine else time.perf_counter(); time.sleep(2); b = time.perf_counter(); stop.set()
            for t in T: t.join()
            gaps = []; steps = []
            for s in seen:
                x = [a] + [t for t, _ in s if a < t < b]; gaps.append(max(q - p for p, q in zip(x, x[1:])) if len(x) > 1 else b - a); steps.append(sum(1 for t, _ in s if a < t < first))
            rows.append(dict(streams=streams, size=size, tokens=n, first=first - a, gap=max(gaps), steps=st.median(steps)))
        r = [x for x in rows if x["streams"] == streams and x["size"] == size]; m = lambda q: st.median(x[q] for x in r)
        print(f"{streams:3} streams, {r[0]['tokens']} tokens: first word {m('first'):.3f} s ({min(x['first'] for x in r):.3f}-{max(x['first'] for x in r):.3f}), longest gap {m('gap'):.3f} s, pieces a stream got before it {m('steps'):.0f}", flush=True)
json.dump(rows, open(sys.argv[2], "w"))
