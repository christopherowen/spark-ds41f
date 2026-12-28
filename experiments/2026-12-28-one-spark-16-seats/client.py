"""usage: client.py URL OUT.json GROUPS   (GROUPS: comma-separated of c1, c4, c8, c16, behind)

Prose and code, 1 to 16 requests at once, and a short question behind eight long answers, at temperature 0.
Each group records its token rate, the drive's reads, the engine's draft counters and a hash of
every answer. Runs on the serving node."""
import hashlib, json, re, sys, threading, time, urllib.request, uuid

URL, OUT, GROUPS = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3].split(",")
PROSE = ["Explain how tides form and why some coasts have two high tides a day while others have one.",
         "Describe the causes and consequences of the fall of Constantinople in 1453.",
         "Explain how vaccines train the immune system, from injection to long-term memory.",
         "Write an essay on how railways changed the economy of nineteenth-century Europe.",
         "Explain why the sky is blue and sunsets are red, for a curious twelve-year-old.",
         "Describe how the printing press changed religion and politics in early modern Europe.",
         "Explain how central banks use interest rates to slow inflation, and what can go wrong.",
         "Write a short story about a lighthouse keeper who finds a message in a bottle."]
CODE = ["Write a complete Python implementation of an LRU cache using only the standard library, with type hints and tests.",
        "Write a Go HTTP middleware that rate-limits requests per client IP with a token bucket, with comments.",
        "Write a Rust function that parses a CSV line with quoted fields, and unit tests for the edge cases.",
        "Write a TypeScript React hook that fetches paginated data with caching and cancellation.",
        "Write a Python script that finds duplicate files in a folder tree by size and then by hash.",
        "Write a SQL schema and queries for a library that lends books, with overdue notices.",
        "Write a C function that parses an IPv4 address without library calls, with tests.",
        "Write a Bash script that rotates log files by size and keeps the last five, with comments."]
WARM = ["Summarise the plot of Hamlet.", "Write a Python script that renames photos by date.",
        "Explain how a heat pump works.", "Write a C++ matrix class with operator overloading."]
get = lambda p: urllib.request.urlopen(URL + p, timeout=30).read().decode()
MODEL = json.loads(get("/v1/models"))["data"][0]["id"]


def disk():
    return next(int(l.split()[5]) * 512 for l in open("/proc/diskstats") if l.split()[2] == "nvme0n1")


def available():
    return next(int(l.split()[1]) / 2**20 for l in open("/proc/meminfo") if l.startswith("MemAvailable"))


def counters():
    c = {}
    for line in get("/metrics").splitlines():
        m = re.match(r"([\w:]+)(?:\{[^}]*\})? ([\d.eE+-]+)$", line)
        if m and re.search(r"spec_|steps_total|accepted|draft", m[1]) and "bucket" not in m[1]:
            c[m[1]] = c.get(m[1], 0) + float(m[2])
    return c


def ask(path, body):
    body = dict(body, model=MODEL, temperature=0, stream=True, stream_options={"include_usage": True}, cache_salt=uuid.uuid4().hex)
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = last = None; usage = {}; text = ""
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:]); usage = event.get("usage") or usage
            for c in event.get("choices") or []:
                s = (c.get("delta") or {}).get("content") or c.get("text") or ""
                if s:
                    last = time.perf_counter(); first = first or last; text += s
    end = time.perf_counter()
    return dict(t0=t0, first=first or end, last=last or end, prompt=usage.get("prompt_tokens"), out=usage.get("completion_tokens"),
                sha=hashlib.sha256(text.encode()).hexdigest()[:12])


def chat(text, n, **more):
    return ask("/v1/chat/completions", dict(messages=[dict(role="user", content=text)], max_tokens=n,
                                            chat_template_kwargs=dict(thinking=False, enable_thinking=False), **more))


result = dict(started=time.strftime("%FT%TZ", time.gmtime()), groups=[])


def group(name, jobs):
    c0, d0, low, out = counters(), disk(), available(), [None] * len(jobs)

    def go(i):
        try:
            out[i] = jobs[i]()
        except Exception as error:
            out[i] = dict(error=repr(error)[:300])

    threads = [threading.Thread(target=go, args=(i,)) for i in range(len(jobs))]
    [t.start() for t in threads]
    while any(t.is_alive() for t in threads):
        time.sleep(0.5); low = min(low, available())
    ok = [o for o in out if "error" not in o]
    g = dict(name=name, requests=out, disk_gb=round((disk() - d0) / 1e9, 1), lowest_available_gib=round(low, 2),
             counters={k: v - c0.get(k, 0) for k, v in counters().items() if v != c0.get(k, 0)})
    if ok:
        g["ttft_s"] = [round(o["first"] - o["t0"], 2) for o in ok]
        g["finish_s"] = [round(o["last"] - o["t0"], 2) for o in ok]
        tokens, span = sum(o["out"] - 1 for o in ok), max(o["last"] for o in ok) - min(o["first"] for o in ok)
        g["decode_tps"] = round(tokens / span, 2) if span > 0.01 and tokens else None
    result["groups"].append(g); json.dump(result, open(OUT, "w"), indent=1)
    print(time.strftime("%T"), name, "ttft", g.get("ttft_s"), "finish", g.get("finish_s"), "decode", g.get("decode_tps"), "prompt", [o.get("prompt") for o in out],
          "out", [o.get("out") for o in out], "sha", [o.get("sha") for o in out], "GB", g["disk_gb"], "low GiB", g["lowest_available_gib"],
          "errors", [o["error"] for o in out if "error" in o], flush=True)


for text in WARM:
    group("warm", [lambda: chat(text, 192, ignore_eos=True)])
if "c1" in GROUPS:
    for a, b in zip(PROSE[:4], CODE[:4]):
        group("prose-c1", [lambda: chat(a, 256, ignore_eos=True)]); group("code-c1", [lambda: chat(b, 256, ignore_eos=True)])
for name, n in (("c4", 4), ("c8", 8)):
    if name in GROUPS:
        for kind, texts in (("prose", PROSE), ("code", CODE)):
            group(f"{kind}-{name}", [lambda t=t: chat(t, 256, ignore_eos=True) for t in texts[:n]])
if "c16" in GROUPS:
    group("mixed-c16", [lambda t=t: chat(t, 256, ignore_eos=True) for pair in zip(PROSE, CODE) for t in pair])
if "behind" in GROUPS:  # the last request comes 15 s after eight long answers have started
    def short():
        time.sleep(15)
        return chat("What is the capital of Australia, and why is it not Sydney?", 64, ignore_eos=True)
    group("behind", [lambda t=t: chat(t, 600, ignore_eos=True) for t in PROSE[:4] + CODE[:4]] + [short])
print("done", time.strftime("%T"))
