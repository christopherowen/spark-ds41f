"""usage: client.py URL OUT.json

At temperature 0, on the serving node, about 13 minutes. Every question has 18 to 26 tokens and is asked after another one's answer of 256 tokens:
  pause-P               P seconds after that answer: 0, 0.1, 0.3, 1 and 4; three prose and three code questions each, 256 tokens
  four-prose, four-code four at once after four seconds, twice each
  mid                   a prompt of 400 to 3,500 tokens after four seconds, 64 tokens
  next                  the next question of a chat after half a second and after four, 128 tokens
Each group records its first-token time, its rate, the drive's reads before the first token, after it and in the pause, and a hash of each answer."""
import hashlib, json, re, sys, threading, time, urllib.request, uuid

URL, OUT = sys.argv[1].rstrip("/"), sys.argv[2]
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
    return dict(t0=t0, first=first or end, last=last or end, prompt=usage.get("prompt_tokens"), out=usage.get("completion_tokens"), text=text,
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
        time.sleep(0.01)


def read_by(t):
    """The drive's byte count at time ``t``."""
    return next((b for s, b in reversed(samples) if s <= t), samples[0][1])


ended, metrics = [None], [{}]  # when the last answer ended, and the engine's counters after an earlier group


def group(name, texts, pause, tokens=256, **more):
    """The questions ``texts`` at once, ``pause`` seconds after the last answer's end. What is noted of a group waits
    for a pause long enough: with less than 0.3 s the counters are those of this group and the one before."""
    if ended[0] is not None and pause >= 0.3:
        note()
    if ended[0] is not None:
        time.sleep(max(0.0, ended[0] + pause - time.perf_counter()))
    got = [None] * len(texts)

    def one(i):
        got[i] = chat(texts[i], tokens, ignore_eos=True, **more)

    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(texts))]
    [t.start() for t in threads]; [t.join() for t in threads]
    ended[0] = max(g["last"] for g in got)
    result["groups"].append(dict(name=name, requests=got))
    return [g["text"] for g in got]


def note():
    """Work out the groups since the last call, and print them."""
    before, metrics[0] = metrics[0], counters()
    fresh = [g for g in result["groups"] if "ttft" not in g]
    for g in fresh:
        got, i = g["requests"], result["groups"].index(g)
        t0, first, last = min(r["t0"] for r in got), max(r["first"] for r in got), max(r["last"] for r in got)
        idle = result["groups"][i - 1]["last"] if i else t0
        g.update(last=last, paused=round(t0 - idle, 3), ttft=round(first - t0, 3),
                 tps=round(sum(r["out"] - 1 for r in got) / (last - min(r["first"] for r in got)), 2),
                 gb_idle=round((read_by(t0) - read_by(idle)) / 1e9, 2), gb_first=round((read_by(first) - read_by(t0)) / 1e9, 2),
                 gb_decode=round((read_by(last) - read_by(first)) / 1e9, 2))
        [r.pop("text") for r in got]
        print(g["name"], {k: g[k] for k in ("paused", "ttft", "tps", "gb_idle", "gb_first", "gb_decode")}, flush=True)
    fresh[-1].update(available_gib=round(available(), 2), groups_counted=len(fresh),
                     counters={k: v - before.get(k, 0) for k, v in metrics[0].items() if v != before.get(k, 0)})
    json.dump(result, open(OUT, "w"), indent=1)


threading.Thread(target=watch, daemon=True).start()
time.sleep(0.2)
for text in WARM:
    group("warm", [text], 0)
for turn, pause in enumerate((4, 0, 0.3, 0.1, 1)):  # every pause sees each kind of question, and no question twice in a row
    for i in range(3):
        k = (3 * turn + i) % 8
        group(f"pause-{pause}", [PROSE[k]], pause)
        group(f"pause-{pause}", [CODE[k]], pause)
for name, texts in (("prose", PROSE), ("code", CODE)):
    group(f"four-{name}", texts[:4], 4)
    group(f"four-{name}", texts[4:], 4)
source = "".join(open(f"docs/{name}.md").read() for name in ("methodology", "setup", "switchless-topology"))
for i, size in enumerate((400, 800, 1200, 1800, 2600, 3500)):
    part = source[i * 14000:][: size * 4]
    group("mid", [f"Say in a few sentences what this text is about.\n\n{part}"], 4, tokens=64)
for pause, first, then in ((0.5, PROSE[0], "Which places have the largest tides, and why there?"),
                           (0.5, CODE[0], "Now make it safe to use from several threads."),
                           (4, PROSE[1], "How did the city's new rulers treat its people?"),
                           (4, CODE[1], "Now add a test for two clients at once.")):
    salt = uuid.uuid4().hex
    answer, = group("next-first", [first], 0, cache_salt=salt)
    turns = [dict(role="user", content=first), dict(role="assistant", content=answer), dict(role="user", content=then)]
    group(f"next-{pause}", [turns], pause, tokens=128, cache_salt=salt)
time.sleep(0.5)
note()
print("ok")
