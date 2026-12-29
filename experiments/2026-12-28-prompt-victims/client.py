"""usage: client.py URL OUT.json [copies]

At temperature 0, on the serving node, about 22 minutes, or 8 with `copies` (only the warm-up and the last line):
  prose, code      four prompts each, one at a time, 256 tokens
  four-prose/code  the same four at once
  alone-N          a prompt of about N tokens after four seconds of rest, 64 tokens; once documentation, once Python source.
                   256 tokens after 3,000, 12,000 and 30,000, with the time and the drive's reads when 60 of them had come (`at_60`)
  beside-N         the same sizes while two answers run, with the speed of those two before, during and after it
  copy-four        four requests that repeat 1,000 tokens of source each; after-copies: the four prose prompts after them
  copying-1/2/3    the four requests of ../2026-12-28-pair-counts-by-row/client.py that repeat a file, 900 tokens each, three times in another
                   order: after four prose requests, after four code requests, and at once after the second time
Each group records its first-token time, its rate and the drive's reads; each request a hash of its answer."""
import hashlib, json, pathlib, random, re, sys, sysconfig, threading, time, urllib.request, uuid

URL, OUT, ONLY_COPIES = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3:] == ["copies"]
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
RUNNING = ["Write a long and detailed history of the city of Venice, from its founding to today.",
           "Write a complete text adventure game in Python with rooms, items, a parser and a save function."]
get = lambda p: urllib.request.urlopen(URL + p, timeout=30).read().decode()
MODEL = json.loads(get("/v1/models"))["data"][0]["id"]
result, samples = dict(started=time.strftime("%FT%TZ", time.gmtime()), groups=[]), []


def disk():
    return next(int(l.split()[5]) * 512 for l in open("/proc/diskstats") if l.split()[2] == "nvme0n1")


def available():
    return next(int(l.split()[1]) / 2**20 for l in open("/proc/meminfo") if l.startswith("MemAvailable"))


def watch():
    while True:
        samples.append((time.perf_counter(), disk()))
        time.sleep(0.05)


def read_by(t):
    """The drive's byte count at time ``t``."""
    return next((b for s, b in reversed(samples) if s <= t), samples[0][1])


def counters():
    c = {}
    for line in get("/metrics").splitlines():
        m = re.match(r"([\w:]+)(?:\{[^}]*\})? ([\d.eE+-]+)$", line)
        if m and re.search(r"spec_|steps_total|accepted|draft", m[1]) and "bucket" not in m[1]:
            c[m[1]] = c.get(m[1], 0) + float(m[2])
    return c


def ask(text, tokens, ignore_eos=True, end=None):
    """One request. ``marks``: when how many tokens had come. ``end``: an event that breaks it off."""
    body = dict(model=MODEL, messages=[dict(role="user", content=text)], max_tokens=tokens, ignore_eos=ignore_eos, temperature=0,
                chat_template_kwargs=dict(thinking=False, enable_thinking=False), cache_salt=uuid.uuid4().hex,
                stream=True, stream_options=dict(include_usage=True, continuous_usage_stats=True))
    request = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0, marks, usage, answer = time.perf_counter(), [], {}, ""
    with urllib.request.urlopen(request, timeout=1800) as reply:
        for raw in reply:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:]); usage = event.get("usage") or usage
            piece = "".join((c.get("delta") or {}).get("content") or "" for c in event.get("choices") or [])
            if piece:
                answer += piece
                marks.append((round(time.perf_counter(), 4), usage.get("completion_tokens")))
            if end is not None and end.is_set():
                break
    return dict(t0=t0, first=marks[0][0], last=marks[-1][0], prompt=usage.get("prompt_tokens"), out=usage.get("completion_tokens"),
                asked=hashlib.sha256(text.encode()).hexdigest()[:8], sha=hashlib.sha256(answer.encode()).hexdigest()[:12], marks=marks, answer=answer)


def together(jobs):
    got = [None] * len(jobs)

    def one(i):
        got[i] = ask(*jobs[i])

    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(jobs))]
    [t.start() for t in threads]; [t.join() for t in threads]
    return got


def group(name, jobs, pause=0):
    """``jobs``: (text, tokens) of the requests sent at once, and whether to go on after an answer's end."""
    time.sleep(pause)
    c0, got = counters(), together(jobs)
    c1, t0, first, last = counters(), min(g["t0"] for g in got), max(g["first"] for g in got), max(g["last"] for g in got)
    time.sleep(0.1)
    marks = got[0]["marks"]
    for g in got:
        g.pop("answer"); g.pop("marks")
    g = dict(name=name, t0=t0, first=first, last=last, gb_first=round((read_by(first) - read_by(t0)) / 1e9, 2),
             gb_decode=round((read_by(last) - read_by(first)) / 1e9, 2), available_gib=round(available(), 2),
             counters={k: v - c0.get(k, 0) for k, v in c1.items() if v != c0.get(k, 0)}, requests=got)
    if len(got) == 1 and got[0]["out"] > 200 and name.startswith("alone"):
        t, n = next((t, n) for t, n in marks if n >= 60)
        g["at_60"] = dict(t=t, tokens=n, first_tokens=marks[0][1], gb=round((read_by(t) - read_by(first)) / 1e9, 2))
    result["groups"].append(g)
    json.dump(result, open(OUT, "w"))
    tps = sum(r["out"] - 1 for r in got) / max(1e-9, last - min(r["first"] for r in got))
    print(time.strftime("%T"), name, "prompt", [r["prompt"] for r in got], f"first token {first - t0:.2f} s, {tps:.2f} tok/s, GB {g['gb_first']} {g['gb_decode']}", flush=True)


docs = "".join(open(f"docs/{name}.md").read() for name in ("methodology", "setup", "switchless-topology", "testing", "upstreams"))
files = sorted(p for p in pathlib.Path(sysconfig.get_paths()["stdlib"]).glob("*.py") if p.stat().st_size > 9000)


def source(seed, tokens):
    """About ``tokens`` tokens of Python source: whole files in an order that ``seed`` gives."""
    text = ""
    for path in random.Random(seed).sample(files, len(files)):
        text += path.read_text(encoding="utf-8", errors="replace")
        if len(text) >= 4 * tokens:
            break
    return text[: 4 * tokens]


def prompt(kind, seed, tokens):
    if kind == "docs":
        return f"Say in a few sentences what this text is about.\n\n{docs[seed * 9000:][: 4 * tokens]}"
    return f"Name three functions of this source and say what each does.\n\n{source(seed, tokens)}"


def copying():
    """The four copying requests three times. With `copies` the orders come the other way round."""
    texts = [random.Random(s).choice(files).read_text(encoding="utf-8", errors="replace")[:4000] for s in (21, 22, 23, 24)]
    jobs = [(f"Repeat the following text exactly, from its first character to its last, and write nothing else.\n\n{t}", 900, False) for t in texts]
    for i, first in enumerate((3, 2, 1) if ONLY_COPIES else (1, 2, 3)):
        if i == 1:
            group("between", [(t, 256) for t in CODE], 4)
        group(f"copying-{i + 1}", jobs[first:] + jobs[:first], 4)


threading.Thread(target=watch, daemon=True).start()
time.sleep(0.2)
for text in WARM:
    group("warm", [(text, 192)])
if ONLY_COPIES:
    group("four-prose", [(t, 256) for t in PROSE], 4)
    copying()
    print("ok")
    sys.exit()
for prose, code in zip(PROSE, CODE):
    group("prose", [(prose, 256)])
    group("code", [(code, 256)])
group("four-prose", [(t, 256) for t in PROSE], 4)
group("four-code", [(t, 256) for t in CODE], 4)
sizes = (1500, 2000, 3000, 4000)
for i, size in enumerate((*sizes, 12000, 30000)):
    tokens = 256 if size in (3000, 12000, 30000) else 64
    group(f"alone-{size}", [(prompt("docs", i if size < 12000 else 0, size), tokens)], 4)
    group(f"alone-{size}", [(prompt("source", 40 + i, size), tokens)], 4)

# Two answers that run on until all the prompts beside them are through.
end, held = threading.Event(), [None, None]


def run(i):
    held[i] = ask(RUNNING[i], 6000, end=end)


threads = [threading.Thread(target=run, args=(i,)) for i in range(2)]
[t.start() for t in threads]
time.sleep(12)
for kind in ("docs", "source"):
    for i, size in enumerate(sizes):
        group(f"beside-{size}", [(prompt(kind, 6 + i if kind == "docs" else 50 + i, size), 64)], 5)
time.sleep(5)
end.set()
[t.join() for t in threads]
result["running"] = held
json.dump(result, open(OUT, "w"))

group("copy-four", [(f"Repeat the following text exactly, from its first character to its last, and write nothing else.\n\n{source(s, 1000)}",
                     600, False) for s in (21, 22, 23, 24)], 4)
group("after-copies", [(t, 256) for t in PROSE], 0)
copying()
print("ok")
