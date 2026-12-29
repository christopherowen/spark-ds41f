"""usage: client.py URL OUT.json GROUPS   (GROUPS: comma-separated of c1, c4, long, one-1, one-2)

Temperature 0, 256 tokens an answer. c1: five prose and five code prompts, one request at a time. c4: two
groups of four at once of each. long: two prompts of about 25K tokens. one-N: one prose prompt without the
warm-up, for the trace. Each group records its first-token time, token rate, the drive's reads and the
memory available, each request a hash of its answer. Runs on the serving node."""
import glob, hashlib, json, sys, threading, time, urllib.request, uuid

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
ASK = "Say in a few sentences what this text is about.\n\n"
TEXT = "".join(open(p, errors="replace").read() for p in sorted(glob.glob("experiments/2026-1[01]*/README.md")))
MODEL = json.loads(urllib.request.urlopen(URL + "/v1/models", timeout=30).read())["data"][0]["id"]


def disk():
    return next(int(l.split()[5]) * 512 for l in open("/proc/diskstats") if l.split()[2] == "nvme0n1")


def available():
    return next(int(l.split()[1]) / 2**20 for l in open("/proc/meminfo") if l.startswith("MemAvailable"))


def ask(messages, n, salt):
    body = dict(model=MODEL, messages=messages, max_tokens=n, temperature=0, ignore_eos=True, stream=True,
                stream_options={"include_usage": True}, cache_salt=salt,
                chat_template_kwargs=dict(thinking=False, enable_thinking=False))
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = last = None; usage = {}; text = ""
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
    return dict(t0=t0, first=first or end, last=last or end, prompt=usage.get("prompt_tokens"),
                cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                out=usage.get("completion_tokens"), text=text, sha=hashlib.sha256(text.encode()).hexdigest()[:12])


result = dict(started=time.strftime("%FT%TZ", time.gmtime()), groups=[])
low = [available()]


def watch():
    while True:
        low[0] = min(low[0], available())
        time.sleep(0.1)


def group(name, chats, tokens=256, salts=None):
    """``chats``: one list of messages, or one question, per request; all start at once."""
    chats = [[dict(role="user", content=c)] if isinstance(c, str) else c for c in chats]
    salts = salts or [uuid.uuid4().hex for _ in chats]
    got, d0 = [None] * len(chats), disk()
    low[0] = available()

    def one(i):
        got[i] = ask(chats[i], tokens, salts[i])

    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(chats))]
    [t.start() for t in threads]; [t.join() for t in threads]
    t0, first, last = min(g["t0"] for g in got), max(g["first"] for g in got), max(g["last"] for g in got)
    answers = [g.pop("text") for g in got]
    g = dict(name=name, at=round(t0 - START, 1), ttft=round(first - t0, 3),
             tps=round(sum(g["out"] - 1 for g in got) / (last - min(g["first"] for g in got)), 2),
             gb=round((disk() - d0) / 1e9, 2), low_gib=round(low[0], 2), requests=got)
    result["groups"].append(g)
    json.dump(result, open(OUT, "w"), indent=1)
    print(name, {k: g[k] for k in ("at", "ttft", "tps", "gb", "low_gib")}, [r["cached"] for r in got], flush=True)
    return answers


def singles(name):
    for prose, code in zip(PROSE[:5], CODE[:5]):
        group(f"{name}-prose", [prose])
        group(f"{name}-code", [code])


START = time.perf_counter()
threading.Thread(target=watch, daemon=True).start()
if not GROUPS[0].startswith("one"):
    for text in WARM:
        group("warm", [text])
for name in GROUPS:
    if name.startswith("one"):
        group("one", [PROSE[4 + int(name[-1])]])
    elif name == "c1":
        singles("c1")
    elif name == "c4":
        for kind, texts in (("prose", PROSE), ("code", CODE)):
            group(f"c4-{kind}", texts[:4])
            group(f"c4-{kind}", texts[4:])
    elif name == "long":
        for i in range(2):
            group("long", [ASK + TEXT[200_000 + i * 130_000:][:100_000]], 64)
print("ok")
