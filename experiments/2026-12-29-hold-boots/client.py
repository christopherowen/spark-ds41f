"""usage: client.py URL OUT.json

The client of 2026-12-28-draft-price-boots with its own list of groups, for the hold of the step before: one, four and eight requests with prose and with code,
two, one and four that copy, two prompts of about 30,000 tokens, a short question right after each, and such a prompt beside three answers.
Temperature 0. Each group records its first-token time, token rate and the drive's reads before the first token, after it and while nothing
ran, and a hash of every answer. Runs on the serving node."""
import hashlib, json, pathlib, random, re, sys, sysconfig, threading, time, urllib.request, uuid

URL, OUT = sys.argv[1].rstrip("/"), sys.argv[2]
TEXTS = json.load(open(pathlib.Path(__file__).with_name("short-prompts.json")))
PROSE, CODE = TEXTS["prose"], TEXTS["code"]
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
        time.sleep(0.05)


def read_by(t):
    """The drive's byte count at time ``t``."""
    return next((b for s, b in reversed(samples) if s <= t), samples[0][1])


def group(name, texts, pause, tokens=256, **more):
    before_idle = result["groups"][-1]["last"] if result["groups"] else samples[0][0]
    time.sleep(pause)
    c0, got = counters(), [None] * len(texts)

    def one(i):
        got[i] = chat(texts[i], tokens if isinstance(tokens, int) else tokens[i], **{"ignore_eos": True, **more})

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
for prose, code in zip(PROSE[:4], CODE[:4]):
    group("one-prose", [prose], 0)
    group("one-code", [code], 0)
group("four-prose", PROSE[4:8], 4)
group("four-code", CODE[4:8], 4)
for i in (0, 8, 16):
    group("eight-code", CODE[i:][:8], 4)
    if i < 16:
        group("eight-prose", PROSE[i:][:8], 4)

library = pathlib.Path(sysconfig.get_paths()["stdlib"])
files = sorted(p for p in library.glob("*.py") if p.stat().st_size > 9000)


def repeat(seed, size):
    text = random.Random(seed).choice(files).read_text(encoding="utf-8", errors="replace")[: size * 4]
    return f"Repeat the following text exactly, from its first character to its last, and write nothing else.\n\n{text}"


for seeds in ((31, 32), (33, 34)):
    group("copy-two", [repeat(seed, 1000) for seed in seeds], 4, tokens=900, ignore_eos=False)
group("copy-one", [repeat(11, 1500)], 4, tokens=1400, ignore_eos=False)
group("copy-four", [repeat(seed, 1000) for seed in (21, 22, 23, 24)], 4, tokens=900, ignore_eos=False)

source = "".join(open(f"docs/{name}.md").read() for name in ("methodology", "setup", "switchless-topology", "testing", "upstreams"))
long = lambda i: f"Part {i}. Say in a few sentences what this text is about.\n\n{source[i * 1000:][:120000]}"
for i, (kind, text) in enumerate((("prose", PROSE[8]), ("code", CODE[8]))):
    group("long", [long(i)], 4, tokens=64)
    group(f"after-long-{kind}", [text], 0, tokens=128)
group("long-beside", [long(2), PROSE[9], CODE[9], PROSE[10]], 4, tokens=[64, 256, 256, 256])
print("ok")
