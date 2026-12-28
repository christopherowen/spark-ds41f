"""usage: client.py URL OUT.json GROUPS   (GROUPS: comma-separated of c1, c4, copy, short, prefill, long, again, mid)

Decode of prose and code, copied text, and prompts of ordinary source text, at temperature 0.
Each group records its token rate, the drive's reads, the engine's draft counters and a hash of
every answer. Runs on the serving node with Sonar's checkout on PYTHONPATH."""
import hashlib, json, re, sys, threading, time, urllib.request, uuid
from sonar.matrix import source_text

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
        tokens, span = sum(o["out"] - 1 for o in ok), max(o["last"] for o in ok) - min(o["first"] for o in ok)
        g["decode_tps"] = round(tokens / span, 2) if span > 0.01 and tokens else None
    result["groups"].append(g); json.dump(result, open(OUT, "w"), indent=1)
    print(time.strftime("%T"), name, "ttft", g.get("ttft_s"), "decode", g.get("decode_tps"), "prompt", [o.get("prompt") for o in out],
          "out", [o.get("out") for o in out], "sha", [o.get("sha") for o in out], "GB", g["disk_gb"], "low GiB", g["lowest_available_gib"],
          "errors", [o["error"] for o in out if "error" in o], flush=True)


def copy_job(seed, tokens):
    text = source_text(tokens, seed)
    return lambda: chat("Repeat the following text exactly, from its first character to its last, and write nothing else.\n\n" + text, tokens - 100)


def prompt_job(tokens, seed):
    text = source_text(tokens, seed) + "\n\nName three functions from the text above and say what each one does."
    return lambda: chat(text, 48, ignore_eos=True)


for text in WARM:
    group("warm", [lambda: chat(text, 192, ignore_eos=True)])
if "copy" in GROUPS:
    for seed in (11, 12, 13):
        group("copy-c1", [copy_job(seed, 1500)])
    group("copy-c4", [copy_job(seed, 900) for seed in (21, 22, 23, 24)])
if "c1" in GROUPS:
    for a, b in zip(PROSE, CODE):
        group("prose-c1", [lambda: chat(a, 256, ignore_eos=True)]); group("code-c1", [lambda: chat(b, 256, ignore_eos=True)])
if "c4" in GROUPS:
    for name, texts in (("prose-c4", PROSE), ("code-c4", CODE)):
        group(name, [lambda t=t: chat(t, 256, ignore_eos=True) for t in texts])
if "short" in GROUPS:  # what a short prompt alone reads
    for text in PROSE + CODE:
        group("short-1", [lambda: chat(text, 1)])
if "prefill" in GROUPS:
    for seed in (31, 32):
        group("prompt-30k", [prompt_job(30000, seed)]); group("prompt-120k", [prompt_job(120000, seed)])
if "long" in GROUPS:
    group("prompt-120k", [prompt_job(120000, 33)]); group("prompt-400k", [prompt_job(400000, 34)])
if "again" in GROUPS:  # one stream after the long prompts
    for a, b in zip(PROSE, CODE):
        group("prose-again", [lambda: chat(a, 256, ignore_eos=True)]); group("code-again", [lambda: chat(b, 256, ignore_eos=True)])
if "mid" in GROUPS:  # around the 1,024 rows that the buffers always keep, before and after a long prompt
    def mid_job(tokens, seed):
        text = source_text(tokens, seed) + "\n\nWhat does the text above do?"
        return lambda: chat(text, 64, ignore_eos=True)

    for turn in ("before", "after"):
        for i, tokens in enumerate((400, 600, 800, 950, 1000, 1050, 1200, 1600, 2400, 3600)):
            group(f"mid-{turn}", [mid_job(tokens, 50 + i)])
        for i in range(2):
            group(f"mid-c4-{turn}", [mid_job(tokens, 70 + 4 * i + j) for j, tokens in enumerate((300, 900, 1500, 2600))])
        if turn == "before":
            group("prompt-30k", [prompt_job(30000, 31)])
print("done", time.strftime("%T"))
