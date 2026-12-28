"""usage: client.py URL OUT.json GROUPS   (GROUPS: comma-separated of straight, four, kinds, sampled, mid, long)

Prose and code at temperature 0: one request at a time (straight), four at once with a pause before
(four), four other kinds of text, one at a time (kinds), four at temperature 0.8 with fixed seeds, one at a time
(sampled), prompts of 400 to 3,500 tokens after a pause (mid) and one of about 30,000 (long). Each group
records its first-token time, token rate and the drive's reads before the first token, after it
and while nothing ran, and a hash of every answer. Runs on the serving node.
No prompt here is one of capture_client.py's: the head's directions were fitted on those."""
import hashlib, json, re, sys, threading, time, urllib.request, uuid

URL, OUT, GROUPS = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3].split(",")
PROSE = ["Explain how glaciers carve valleys and what they leave behind when they melt.",
         "Describe the causes and consequences of the fall of Constantinople in 1453.",
         "Explain how the human ear turns sound into nerve signals, step by step.",
         "Write an essay on what the invention of refrigeration did to diets and cities.",
         "Explain why the sky is blue and sunsets are red, for a curious twelve-year-old.",
         "Describe how the spice trade shaped the cities around the Indian Ocean.",
         "Explain how bees choose a new nest site, and what engineers have learned from it.",
         "Write a short story about a clockmaker who repairs a clock that runs backwards."]
CODE = ["Write a Python priority queue with changeable priorities using only the standard library, with type hints and tests.",
        "Write a Go worker pool that retries failed jobs with exponential backoff, with comments.",
        "Write a Rust function that merges overlapping intervals, and unit tests for the edge cases.",
        "Write a TypeScript React hook that fetches paginated data with caching and cancellation.",
        "Write a Python script that finds duplicate files in a folder tree by size and then by hash.",
        "Write a Java class that evaluates arithmetic expressions with parentheses, with tests.",
        "Write a C function that parses an IPv4 address without library calls, with tests.",
        "Write a Bash script that rotates log files by size and keeps the last five, with comments."]
KINDS = ["Prove that the square root of three is irrational, then generalise the proof to any prime.",
         "Return a JSON array of ten fictional employees with name, department, salary and start date, and nothing else.",
         "Écris un dialogue entre un boulanger et un client qui se plaint du prix du pain.",
         "Make a table that compares copper, aluminium and steel by density, conductivity, price and typical uses."]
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
    body = dict(dict(temperature=0), **body, model=MODEL, stream=True, stream_options={"include_usage": True})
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
        time.sleep(0.05)


def read_by(t):
    """The drive's byte count at time ``t``."""
    return next((b for s, b in reversed(samples) if s <= t), samples[0][1])


def group(name, texts, pause, tokens=256, **more):
    before_idle = result["groups"][-1]["last"] if result["groups"] else samples[0][0]
    time.sleep(pause)
    c0, got = counters(), [None] * len(texts)

    def one(i):
        got[i] = chat(texts[i], tokens, ignore_eos=True, **more)

    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(texts))]
    [t.start() for t in threads]; [t.join() for t in threads]
    c1 = counters()
    t0, first, last = min(g["t0"] for g in got), max(g["first"] for g in got), max(g["last"] for g in got)
    time.sleep(0.1)
    answers = [g.pop("text") for g in got]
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
if "sunk" in GROUPS:  # rows that collapse onto the BOS and are done again: greedy, with logprobs, drawn, and with relaxed acceptance
    counted, result["sunk"] = {}, []
    for system in (None, "You are helpful.", "Be brief.", "Reply politely and never use emoji."):
        for text in ("hi", "Hello", 'Return exactly {"ok":true}.', 'Output {"count":3}'):
            messages = ([dict(role="system", content=system)] if system else []) + [dict(role="user", content=text)]
            for mode, more in (("greedy", {}), ("logprobs", dict(logprobs=True, top_logprobs=10)), ("drawn", dict(temperature=1.0, seed=7)),
                               ("relaxed", dict(model=MODEL + "-lite"))):
                body = dict(dict(model=MODEL, temperature=0), messages=messages, max_tokens=16, cache_salt="sunk", return_tokens_as_token_ids=True,
                            chat_template_kwargs=dict(thinking=False, enable_thinking=False), **more)
                req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
                reply = json.loads(urllib.request.urlopen(req, timeout=300).read())
                choice, sunk = reply["choices"][0], reply["usage"].get("sink_rejection") or {}
                whole = json.dumps([choice["message"].get("content"), choice.get("logprobs"), choice.get("finish_reason"), reply["usage"]["completion_tokens"]], sort_keys=True)
                result["sunk"].append(dict(mode=mode, sha=hashlib.sha256(whole.encode()).hexdigest()[:12], sink=sunk))
                for k, v in sunk.items():
                    if isinstance(v, (int, float)):
                        counted[mode, k] = counted.get((mode, k), 0) + v
    json.dump(result, open(OUT, "w"), indent=1)
    print("sunk", len(result["sunk"]), {" ".join(k): v for k, v in counted.items()}, flush=True)
if "kinds" in GROUPS:
    for text in KINDS:
        group("kinds", [text], 0)
if "sampled" in GROUPS:
    for i, text in enumerate((PROSE[0], CODE[0], PROSE[3], CODE[3])):
        group("sampled", [text], 0, temperature=0.8, seed=1000 + i)
if "mid" in GROUPS:
    source = "".join(open(f"docs/{name}.md").read() for name in ("methodology", "setup", "switchless-topology"))
    for i, size in enumerate((400, 800, 1200, 1800, 2600, 3500)):
        part = source[i * 14000:][: size * 4]
        group("mid", [f"Say in a few sentences what this text is about.\n\n{part}"], 4, tokens=64)
if "long" in GROUPS:
    source = "".join(open(f"docs/{name}.md").read() for name in ("methodology", "setup", "switchless-topology", "testing", "upstreams"))
    for i in range(2):
        group("long", [f"Part {i}. Say in a few sentences what this text is about.\n\n{source[i * 1000:][:120000]}"], 4, tokens=64)
print("ok")
