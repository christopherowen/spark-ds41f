"""usage: client.py URL OUT.json GROUPS   (GROUPS: comma-separated, run in the order given)

one, four, eight: prose and code answers, that many requests at a time. copy1, copy4: a passage repeated word by word.
ask1, ask4: a question about a passage.
All at temperature 0. A group records the time to the first token, the decode rate from there on, the drive's reads, the
draft counters and a hash of every answer. Runs on the serving node, whose Python library is the text to copy."""
import hashlib, json, pathlib, random, re, sys, sysconfig, threading, time, urllib.request, uuid

URL, OUT, GROUPS = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3].split(",")
PROSE = ["Explain how tides form and why some coasts have two high tides a day while others have one.",
         "Describe the causes and consequences of the fall of Constantinople in 1453.",
         "Explain how vaccines train the immune system, from injection to long-term memory.",
         "Write an essay on how railways changed the economy of nineteenth-century Europe."]
CODE = ["Write a complete Python implementation of an LRU cache using only the standard library, with type hints and tests.",
        "Write a Go HTTP middleware that rate-limits requests per client IP with a token bucket, with comments.",
        "Write a Rust function that parses a CSV line with quoted fields, and unit tests for the edge cases.",
        "Write a TypeScript React hook that fetches paginated data with caching and cancellation."]
WARM = ["Summarise the plot of Hamlet.", "Write a Python script that renames photos by date.",
        "Explain how a heat pump works.", "Write a C++ matrix class with operator overloading."]
get = lambda p: urllib.request.urlopen(URL + p, timeout=30).read().decode()
MODEL = json.loads(get("/v1/models"))["data"][0]["id"]


def source_text(tokens, seed):
    """About ``tokens`` tokens of the Python library's source, from a file that ``seed`` picks onward."""
    root = pathlib.Path(sysconfig.get_paths()["stdlib"])
    files = sorted(p for p in root.glob("*.py") if p.stat().st_size > 4000)
    at, text = random.Random(seed).randrange(len(files)), ""
    while len(text) < tokens * 4:
        text += files[at % len(files)].read_text(encoding="utf-8", errors="replace"); at += 1
    return f"Document {seed}:\n" + text[: tokens * 4]


def disk():
    return next(int(l.split()[5]) * 512 for l in open("/proc/diskstats") if l.split()[2] == "nvme0n1")


def available():
    return next(int(l.split()[1]) / 2**20 for l in open("/proc/meminfo") if l.startswith("MemAvailable"))


def counters():
    c = {}
    for line in get("/metrics").splitlines():
        m = re.match(r"vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens|verified_tokens)_total(?:\{[^}]*\})? ([\d.eE+-]+)$", line)
        if m:
            c[m[1]] = c.get(m[1], 0) + float(m[2])
    return c


def chat(text, n, **more):
    body = dict(model=MODEL, messages=[dict(role="user", content=text)], max_tokens=n, temperature=0, stream=True,
                stream_options={"include_usage": True}, cache_salt=uuid.uuid4().hex,
                chat_template_kwargs=dict(thinking=False, enable_thinking=False), **more)
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    started, t0 = time.time(), time.perf_counter(); first = last = None; usage = {}; text = ""
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:]); usage = event.get("usage") or usage
            for c in event.get("choices") or []:
                s = (c.get("delta") or {}).get("content") or ""
                if s:
                    last = time.perf_counter(); first = first or last; text += s
    end = time.perf_counter()
    return dict(started=started, t0=t0, first=first or end, last=last or end, prompt=usage.get("prompt_tokens"),
                out=usage.get("completion_tokens"), sha=hashlib.sha256(text.encode()).hexdigest()[:12])


result = dict(started=time.strftime("%FT%TZ", time.gmtime()), order=GROUPS, groups=[])


def group(at, name, jobs):
    c0, d0, low, out = counters(), disk(), available(), [None] * len(jobs)

    def go(i):
        try:
            out[i] = jobs[i]()
        except Exception as error:
            out[i] = dict(error=repr(error)[:300])

    threads = [threading.Thread(target=go, args=(i,)) for i in range(len(jobs))]
    [t.start() for t in threads]
    while any(t.is_alive() for t in threads):
        time.sleep(0.25); low = min(low, available())
    ok = [o for o in out if "error" not in o]
    g = dict(at=at, name=name, requests=out, gb=round((disk() - d0) / 1e9, 1), lowest_available_gib=round(low, 2),
             counters={k: v - c0.get(k, 0) for k, v in counters().items()})
    if ok:
        g["ttft"] = round(sum(o["first"] - o["t0"] for o in ok) / len(ok), 3)
        g["tps"] = round(sum(o["out"] - 1 for o in ok) / (max(o["last"] for o in ok) - min(o["first"] for o in ok)), 3)
    result["groups"].append(g); json.dump(result, open(OUT, "w"), indent=1)
    print(time.strftime("%T"), at, name, "ttft", g.get("ttft"), "tok/s", g.get("tps"), "GB", g["gb"], g["counters"], "low", g["lowest_available_gib"],
          "sha", [o.get("sha") for o in out], *[o["error"] for o in out if "error" in o], flush=True)


answer = lambda text: lambda: chat(text, 256, ignore_eos=True)


def copy(seed, tokens):
    text = source_text(tokens, seed)
    return lambda: chat("Repeat the following text exactly, from its first character to its last, and write nothing else.\n\n" + text, tokens - 100)


def ask(seed, tokens):
    text = source_text(tokens, seed)
    return lambda: chat(text + "\n\nExplain what this code does and suggest three improvements, with code.", 256, ignore_eos=True)


for text in WARM:
    group(0, "warm", [lambda: chat(text, 192, ignore_eos=True)])
for at, name in enumerate(GROUPS, 1):
    if name == "one":
        for a, b in zip(PROSE, CODE):
            group(at, "one-prose", [answer(a)]); group(at, "one-code", [answer(b)])
    elif name == "four":
        group(at, "four-prose", [answer(t) for t in PROSE]); group(at, "four-code", [answer(t) for t in CODE])
    elif name == "eight":
        group(at, "eight", [answer(t) for t in PROSE + CODE])
    elif name == "copy1":
        for seed in (11, 12, 13):
            group(at, "copy1", [copy(seed, 1500)])
    elif name == "copy4":
        group(at, "copy4", [copy(seed, 900) for seed in (21, 22, 23, 24)])
    elif name == "ask1":
        for seed in (31, 32, 33):
            group(at, "ask1", [ask(seed, 1500)])
    elif name == "ask4":
        group(at, "ask4", [ask(seed, 1500) for seed in (41, 42, 43, 44)])
    else:
        sys.exit(f"unknown group {name}")
print("ok")
