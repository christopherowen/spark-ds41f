"""One client for every arm: decode, first token and ordinary-text prefill, each on its own.
usage: gap.py URL OUT.json   (run on the serving node; Sonar's checkout on PYTHONPATH for source_text)"""
import hashlib, json, os, re, subprocess, sys, threading, time, urllib.request, uuid
from sonar.matrix import source_text
URL, OUT = sys.argv[1].rstrip("/"), sys.argv[2]
PROSE = ["Explain how tides form and why some coasts have two high tides a day while others have one.",
 "Describe the causes and consequences of the fall of Constantinople in 1453.",
 "Explain how vaccines train the immune system, from injection to long-term memory.",
 "Write an essay on how railways changed the economy of nineteenth-century Europe.",
 "Explain how a central bank influences inflation, and where its influence ends.",
 "Describe how a violin is made, from choosing the wood to the final varnish.",
 "Explain plate tectonics to a curious adult, with examples from three continents.",
 "Write a short essay about how rivers shape the land and the people who live near them."]
CODE = ["Write a complete Python implementation of an LRU cache using only the standard library, with type hints and tests.",
 "Write a Go HTTP middleware that rate-limits requests per client IP with a token bucket, with comments.",
 "Write a Rust function that parses a CSV line with quoted fields, and unit tests for the edge cases.",
 "Write a TypeScript React hook that fetches paginated data with caching and cancellation.",
 "Write a C program that finds the longest common subsequence of two files, line by line.",
 "Write SQL to create an order-management schema and three reporting queries with window functions.",
 "Write a Java class for a thread-safe bounded blocking queue without java.util.concurrent queues.",
 "Write a Bash script that rotates and compresses log files older than a week, with a dry-run flag."]
WARM = ["Summarise the plot of Hamlet.", "Write a Python script that renames photos by date.", "Explain how a heat pump works.",
 "Write a JavaScript debounce function and explain it.", "Compare Kant and Mill on ethics.", "Write a C++ matrix class with operator overloading."]
get = lambda p: urllib.request.urlopen(URL + p, timeout=30).read().decode()
MODEL = json.loads(get("/v1/models"))["data"][0]["id"]
def disk():
    f = next(l.split() for l in open("/proc/diskstats") if l.split()[2] == "nvme0n1"); return int(f[5]) * 512
def counters():
    c = {}
    for l in get("/metrics").splitlines():
        m = re.match(r"([\w:]+)(?:\{[^}]*\})? ([\d.eE+-]+)$", l)
        if m and re.search(r"spec_|steps_total|accepted|draft|emitted|generation_tokens_total", m[1]) and "bucket" not in m[1]: c[m[1]] = c.get(m[1], 0) + float(m[2])
    return c
def ask(path, body):
    req = urllib.request.Request(URL + path, json.dumps(dict(body, model=MODEL, stream=True, stream_options={"include_usage": True})).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = last = None; usage = {}; text = ""; think = 0
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]": continue
            e = json.loads(line[6:]); usage = e.get("usage") or usage
            for c in e.get("choices") or []:
                d = c.get("delta") or {}; th = d.get("reasoning_content") or d.get("reasoning") or ""; s = th + (d.get("content") or c.get("text") or ""); think += len(th)
                if s: last = time.perf_counter(); first = first or last; text += s
    return dict(t0=t0, first=first or time.perf_counter(), last=last or time.perf_counter(), prompt=usage.get("prompt_tokens"), out=usage.get("completion_tokens"), think=think, sha=hashlib.sha256(text.encode()).hexdigest()[:12], head=text[:60])
def chat(p, n=256): return ask("/v1/chat/completions", dict(messages=[dict(role="user", content=p)], max_tokens=n, temperature=0, ignore_eos=True, cache_salt=uuid.uuid4().hex, chat_template_kwargs=dict(thinking=False, enable_thinking=False)))
smi = lambda: [int(x) for x in subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split(",")]
def cool():
    t = time.time()
    while smi()[0] >= 64 and time.time() - t < 120: time.sleep(3)
res = dict(url=URL, model=MODEL, started=time.strftime("%FT%TZ", time.gmtime()), groups=[])
def group(name, jobs):
    if not re.search(os.environ.get("ONLY", ""), name): return
    cool(); time.sleep(1); c0, d0, clocks, stop = counters(), disk(), [], threading.Event()
    def watch():
        while not stop.wait(2): clocks.append(smi())
    w = threading.Thread(target=watch); w.start(); out = [None] * len(jobs)
    def go(i):
        try: out[i] = jobs[i]()
        except Exception as x: out[i] = dict(error=repr(x)[:300])
    ts = [threading.Thread(target=go, args=(i,)) for i in range(len(jobs))]; [t.start() for t in ts]; [t.join() for t in ts]
    time.sleep(1); stop.set(); w.join(); ok = [o for o in out if o and "error" not in o]; g = dict(name=name, requests=out, disk_gb=(disk() - d0) / 1e9, counters={k: v - c0.get(k, 0) for k, v in counters().items() if v != c0.get(k, 0)}, clocks=clocks)
    if ok:
        g["ttft_s"] = [round(o["first"] - o["t0"], 3) for o in ok]; span = max(o["last"] for o in ok) - min(o["first"] for o in ok); n = sum(o["out"] - 1 for o in ok)
        g["decode_tps"] = round(n / span, 2) if span > 0.01 and n else None
    res["groups"].append(g); json.dump(res, open(OUT, "w"))
    print(time.strftime("%T"), name, "ttft", g.get("ttft_s"), "decode", g.get("decode_tps"), "prompt", [o.get("prompt") for o in out], "out", [o.get("out") for o in out], "think", sum(o.get("think", 0) for o in ok), "disk GB %.1f" % g["disk_gb"], "errors", [o["error"] for o in out if "error" in o], flush=True)
for p in WARM: group("warm", [lambda p=p: chat(p)])
for i in range(8):
    group("prose-c1", [lambda: chat(PROSE[i])]); group("code-c1", [lambda: chat(CODE[i])])
for r in range(2):
    for name, ps in (("prose", PROSE), ("code", CODE)): group(name + "-c4", [lambda p=p: chat(p) for p in ps[4 * r:4 * r + 4]])
for name, ps in (("prose", PROSE), ("code", CODE)): group(name + "-c8", [lambda p=p: chat(p) for p in ps])
for r in range(2):
    for size in (32768, 131072):
        text = source_text(int(size * 0.97), 7000 + 10 * r + size % 7) + "\n\nReply with the word ok."
        group(f"prefill-{size}", [lambda: ask("/v1/completions", dict(prompt=text, max_tokens=1, temperature=0, cache_salt=uuid.uuid4().hex))])
print("done", time.strftime("%T"))
