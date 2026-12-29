"""usage: client.py URL OUT.json [plain]

At temperature 0, on the serving node, about 12 minutes; `plain` leaves the copying out, about 6 minutes:
  four-code, four-prose    before any copying
  copy                     three times one request that repeats 1,400 tokens of Python source
  code-after, one-after    the four code requests directly after it, then one prose and one code request
  copy-four                four requests at once that repeat 900 tokens each
  code-after-four          the four code requests directly after that; prose-after the four prose ones
  edit                     twice one request that repeats 1,000 tokens of source with one name changed: a copy that breaks off often
  edit-docs                one request that repeats 1,000 tokens of documentation with one word changed
  one-later, code-later    one prose and one code request, then the four code requests once more
Each group records its first-token time, its rate and the drive's reads; each request a hash of its answer."""
import hashlib, json, pathlib, random, re, sys, sysconfig, threading, time, urllib.request, uuid

URL, OUT, PLAIN = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3:] == ["plain"]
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
result, samples = dict(started=time.strftime("%FT%TZ", time.gmtime()), plain=PLAIN, groups=[]), []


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


def ask(text, tokens, ignore_eos=True):
    body = dict(model=MODEL, messages=[dict(role="user", content=text)], max_tokens=tokens, ignore_eos=ignore_eos, temperature=0,
                chat_template_kwargs=dict(thinking=False, enable_thinking=False), cache_salt=uuid.uuid4().hex,
                stream=True, stream_options=dict(include_usage=True))
    request = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0, first, last, usage, answer = time.perf_counter(), None, None, {}, ""
    with urllib.request.urlopen(request, timeout=1800) as reply:
        for raw in reply:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:]); usage = event.get("usage") or usage
            piece = "".join((c.get("delta") or {}).get("content") or "" for c in event.get("choices") or [])
            if piece:
                answer += piece; last = time.perf_counter(); first = first or last
    return dict(t0=t0, first=first, last=last, prompt=usage.get("prompt_tokens"), out=usage.get("completion_tokens"),
                sha=hashlib.sha256(answer.encode()).hexdigest()[:12])


def group(name, jobs):
    """``jobs``: (text, tokens[, whether to go on after an answer's end]) of the requests sent at once."""
    c0, got = counters(), [None] * len(jobs)

    def one(i):
        got[i] = ask(*jobs[i])

    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(jobs))]
    [t.start() for t in threads]; [t.join() for t in threads]
    c1, t0, first, last = counters(), min(g["t0"] for g in got), max(g["first"] for g in got), max(g["last"] for g in got)
    time.sleep(0.1)
    g = dict(name=name, t0=t0, first=first, last=last, gb_first=round((read_by(first) - read_by(t0)) / 1e9, 2),
             gb_decode=round((read_by(last) - read_by(first)) / 1e9, 2), available_gib=round(available(), 2),
             counters={k: v - c0.get(k, 0) for k, v in c1.items() if v != c0.get(k, 0)}, requests=got)
    result["groups"].append(g)
    json.dump(result, open(OUT, "w"))
    tps = sum(r["out"] - 1 for r in got) / max(1e-9, last - min(r["first"] for r in got))
    print(time.strftime("%T"), name, "prompt", [r["prompt"] for r in got], f"first token {first - t0:.2f} s, {tps:.2f} tok/s, GB {g['gb_first']} {g['gb_decode']}", flush=True)


files = sorted(p for p in pathlib.Path(sysconfig.get_paths()["stdlib"]).glob("*.py") if p.stat().st_size > 9000)


def source(seed, tokens):
    """About ``tokens`` tokens from the middle of a Python file that ``seed`` picks, whole lines."""
    text = random.Random(seed).choice(files).read_text(encoding="utf-8", errors="replace")
    lines, out = text[len(text) // 4:].split("\n")[1:], ""
    for line in lines:
        if len(out) >= 4 * tokens:
            break
        out += line + "\n"
    return out


def repeat(seed, tokens):
    return ("Repeat the following text exactly, from its first character to its last, and write nothing else.\n\n" + source(seed, tokens), tokens - 100, False)


def edit(seed, tokens):
    return ("Write the following Python code again in full with the name `self` replaced by `this` everywhere. Write nothing else.\n\n"
            + source(seed, tokens), tokens - 100, False)


def edit_docs(tokens):
    text = open("docs/setup.md").read()[6000:][: 4 * tokens]
    return ("Write the following text again in full with the word `node` replaced by `machine` everywhere. Write nothing else.\n\n" + text, tokens - 100, False)


threading.Thread(target=watch, daemon=True).start()
time.sleep(0.2)
prose, code = [(t, 256) for t in PROSE], [(t, 256) for t in CODE]
for text in WARM:
    group("warm", [(text, 192)])
group("four-code", code)
group("four-prose", prose)
if not PLAIN:
    for seed in (11, 12, 13):
        group("copy", [repeat(seed, 1500)])
group("code-after", code)
group("one-after", [prose[0]])
group("one-after", [code[0]])
if not PLAIN:
    group("copy-four", [repeat(seed, 1000) for seed in (21, 22, 23, 24)])
group("code-after-four", code)
group("prose-after", prose)
if not PLAIN:
    for seed in (31, 32):
        group("edit", [edit(seed, 1100)])
    group("edit-docs", [edit_docs(1100)])
group("one-later", [prose[1]])
group("one-later", [code[1]])
group("code-later", code)
print("ok")
