"""usage: client.py URL OUT.json GROUPS   (GROUPS: comma-separated of straight, four, mid, long, copy)

The client of 2026-12-28-draft-price-boots, unchanged, and after it eight copying requests at once (`copy-eight`), whose steps are the widest,
and a prompt of about 26,000 tokens that comes while two answers run (`beside`), with the arrival time of every piece of the answers.
From that client: that of 2026-12-28-pair-counts-by-row, unchanged, and then two copying requests at once (`copy-two`): with all their
drafts they make steps of 32 rows, the widest that run as decode steps. Then two copies beside two answers (`mix-four`) and eight answers
at once (`eight`), whose steps use more than half of the slots as well.
Prose and code at temperature 0: one request at a time (straight), four at once with a pause before
(four), prompts of 400 to 3,500 tokens after a pause (mid) and one of about 30,000 (long). Each group
records its first-token time, token rate and the drive's reads before the first token, after it
and while nothing ran, and a hash of every answer. Runs on the serving node."""
import hashlib, json, pathlib, random, re, sys, sysconfig, threading, time, urllib.request, uuid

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
    body = dict(body, model=MODEL, temperature=0, stream=True, stream_options={"include_usage": True})
    body.setdefault("cache_salt", uuid.uuid4().hex)
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = last = None; usage = {}; text = ""; times = []
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:]); usage = event.get("usage") or usage
            for c in event.get("choices") or []:
                s = (c.get("delta") or {}).get("content") or c.get("text") or ""
                if s:
                    last = time.perf_counter(); first = first or last; text += s; times.append(round(last, 4))
    end = time.perf_counter()
    return dict(t0=t0, first=first or end, last=last or end, prompt=usage.get("prompt_tokens"), out=usage.get("completion_tokens"), text=text, times=times,
                sha=hashlib.sha256(text.encode()).hexdigest()[:12])


def chat(text, n, **more):
    messages = [dict(role="user", content=text)] if isinstance(text, str) else text
    return ask("/v1/chat/completions", dict(messages=messages, max_tokens=n,
                                            chat_template_kwargs=dict(thinking=False, enable_thinking=False), **more))


result = dict(started=time.strftime("%FT%TZ", time.gmtime()), groups=[])


samples = []


def watch():
    while True:
        samples.append((time.perf_counter(), disk()))
        time.sleep(0.05)


def read_by(t):
    """The drive's byte count at time ``t``."""
    return next((b for s, b in reversed(samples) if s <= t), samples[0][1])


def group(name, texts, pause, tokens=256, after=None, **more):
    before_idle = result["groups"][-1]["last"] if result["groups"] else samples[0][0]
    time.sleep(pause)
    c0, got = counters(), [None] * len(texts)

    def one(i):
        time.sleep(after[i] if after else 0)
        got[i] = chat(texts[i], tokens if isinstance(tokens, int) else tokens[i], **{"ignore_eos": True, **more})

    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(texts))]
    [t.start() for t in threads]; [t.join() for t in threads]
    c1 = counters()
    t0, first, last = min(g["t0"] for g in got), max(g["first"] for g in got), max(g["last"] for g in got)
    time.sleep(0.1)
    answers = [g.pop("text") for g in got]
    if not after:
        [g.pop("times") for g in got]
    g = dict(name=name, last=last, ttft=round(first - t0, 3),
             tps=round(sum(g["out"] - 1 for g in got) / (last - min(g["first"] for g in got)), 2),
             gb_idle=round((read_by(t0) - read_by(before_idle)) / 1e9, 2),
             gb_first=round((read_by(first) - read_by(t0)) / 1e9, 2),
             gb_decode=round((read_by(last) - read_by(first)) / 1e9, 2),
             available_gib=round(available(), 2),
             counters={k: v - c0.get(k, 0) for k, v in c1.items() if v != c0.get(k, 0)}, requests=got)
    result["groups"].append(g)
    json.dump(result, open(OUT, "w"), indent=1)
    print(name, {k: g[k] for k in ("ttft", "tps", "gb_idle", "gb_first", "gb_decode")}, flush=True)
    return answers


threading.Thread(target=watch, daemon=True).start()
time.sleep(0.2)
for text in WARM:
    group("warm", [text], 0)
for name, pause in (("straight", 0),):
    if name in GROUPS:
        for prose, code in zip(PROSE, CODE):
            group(f"{name}-prose", [prose], pause)
            group(f"{name}-code", [code], pause)
if "four" in GROUPS:
    for name, texts in (("prose", PROSE), ("code", CODE)):
        group(f"four-{name}", texts[:4], 4)
        group(f"four-{name}", texts[4:], 4)
if "mid" in GROUPS:
    source = "".join(open(f"docs/{name}.md").read() for name in ("methodology", "setup", "switchless-topology"))
    for i, size in enumerate((400, 800, 1200, 1800, 2600, 3500)):
        part = source[i * 14000:][: size * 4]
        group("mid", [f"Say in a few sentences what this text is about.\n\n{part}"], 4, tokens=64)
if "long" in GROUPS:
    source = "".join(open(f"docs/{name}.md").read() for name in ("methodology", "setup", "switchless-topology", "testing", "upstreams"))
    for i in range(2):
        group("long", [f"Part {i}. Say in a few sentences what this text is about.\n\n{source[i * 1000:][:120000]}"], 4, tokens=64)
if "copy" in GROUPS:
    library = pathlib.Path(sysconfig.get_paths()["stdlib"])
    files = sorted(p for p in library.glob("*.py") if p.stat().st_size > 9000)

    def repeat(seed, size):
        text = random.Random(seed).choice(files).read_text(encoding="utf-8", errors="replace")[: size * 4]
        return f"Repeat the following text exactly, from its first character to its last, and write nothing else.\n\n{text}"

    for seed in (11, 12):
        group("copy-one", [repeat(seed, 1500)], 0, tokens=1400, ignore_eos=False)
    group("copy-four", [repeat(seed, 1000) for seed in (21, 22, 23, 24)], 0, tokens=900, ignore_eos=False)
    group("after-four-prose", PROSE[:4], 4)
    group("after-four-code", CODE[:4], 4)
    group("copy-two", [repeat(seed, 1000) for seed in (31, 32)], 0, tokens=900, ignore_eos=False)
    group("mix-four", [repeat(41, 1000), PROSE[1], repeat(42, 1000), CODE[1]], 4, tokens=[600, 160, 600, 160])
    group("eight", PROSE[:4] + CODE[:4], 4, tokens=160)
    group("copy-eight", [repeat(seed, 700) for seed in range(51, 59)], 4, tokens=600, ignore_eos=False)
    source = "".join(open(f"docs/{name}.md").read() for name in ("methodology", "setup", "switchless-topology", "testing", "upstreams"))
    for i in range(2):  # the prompt comes 4 s after the answers, when both are in decode
        long = f"Text {i}. Say in a few sentences what this text is about.\n\n{source[i * 1500:][:120000]}"
        group("beside", [PROSE[2 + i], CODE[2 + i], long], 4, tokens=[500, 500, 64], after=[0, 0, 4])
print("ok")
