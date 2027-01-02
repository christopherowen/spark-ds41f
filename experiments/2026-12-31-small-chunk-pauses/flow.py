# SPDX-License-Identifier: Apache-2.0
"""flow.py URL OUT: what N streams lose while new prompts of 8K tokens come one after another, and how long short questions then wait."""
import http.client, json, random, statistics as st, sys, threading, time
from urllib.parse import urlparse
u = urlparse(sys.argv[1]); W = "river mill spring water step door date wall miller bridge stone field corn wagon road night lamp letter winter snow bread oven village bell church market horse cart rope well garden".split()
def ask(content, most, seen, stop=None, eos=False):
    body = {"model": "deepseek-v4.1-flash", "messages": [{"role": "user", "content": content}], "max_tokens": most, "temperature": 0, "stream": True, "ignore_eos": eos, "chat_template_kwargs": {"thinking": False}}
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=300); c.request("POST", "/v1/chat/completions", json.dumps(body), {"content-type": "application/json"})
    for line in c.getresponse():
        if stop is not None and stop.is_set(): break
        if line.startswith(b"data: {"):
            n = sum(len(x["delta"].get("content") or "") for x in json.loads(line[6:])["choices"])
            if n: seen.append((time.perf_counter(), n))
    c.close()
out = []
for streams in (15, 31):
    rnd = random.Random(f"flow {streams}"); stop = threading.Event(); seen = [[] for _ in range(streams)]
    T = [threading.Thread(target=ask, args=(f"Tell a very long story about a {rnd.choice(W)} and a {rnd.choice(W)}, number {rnd.randrange(10**6)}.", 8000, s, stop, True)) for s in seen]
    for t in T: t.start()
    while min(len(s) for s in seen) < 20: time.sleep(.05)
    time.sleep(3); mark = random.Random(time.time_ns())
    def phase(name, seconds, long, short):
        end = threading.Event(); firsts, waits = [], []
        def reader():
            while not end.is_set():
                got = []; a = time.perf_counter(); ask(f"{mark.random()} " + " ".join(mark.choice(W) for _ in range(7950)) + "\n\nOne word: what is this?", 4, got); firsts.append(got[0][0] - a) if got else None
        def one():
            got = []; a = time.perf_counter(); ask(f"{mark.random()} " + " ".join(mark.choice(W) for _ in range(300)) + "\n\nOne word: what is this?", 4, got); waits.append(got[0][0] - a) if got else None
        a = time.perf_counter(); R = [threading.Thread(target=reader)] if long else []
        for t in R: t.start()
        while time.perf_counter() - a < seconds:
            if short: t = threading.Thread(target=one); t.start(); R.append(t)
            time.sleep(1)
        b = time.perf_counter(); end.set()
        for t in R: t.join()
        chars = sum(n for s in seen for t, n in s if a <= t < b) / (b - a); gaps = sorted(q - p for s in seen for (p, _), (q, _) in zip(s, s[1:]) if a <= p and q < b)
        r = dict(streams=streams, phase=name, chars_s=chars, prompts=len(firsts), first=st.median(firsts) if firsts else None, short=st.median(waits) if waits else None, short90=sorted(waits)[int(.9 * len(waits))] if waits else None, gap50=st.median(gaps), gap99=gaps[int(.99 * len(gaps))], seconds=b - a)
        out.append(r); print(f"{streams} streams, {name}: {chars:.0f} characters/s together, {len(firsts)} prompts in {b - a:.0f} s" + (f", their first word {r['first']:.3f} s" if firsts else "") + (f", short questions {r['short']:.3f} s (9 of 10 under {r['short90']:.3f})" if waits else "") + f", time between pieces {r['gap50'] * 1e3:.0f} ms, 99 of 100 under {r['gap99'] * 1e3:.0f}", flush=True); time.sleep(2)
    phase("nothing else", 20, False, False); phase("8K prompts one after another", 60, True, False); phase("the same and a short question every second", 40, True, True); stop.set()
    for t in T: t.join()
json.dump(out, open(sys.argv[2], "w"))
