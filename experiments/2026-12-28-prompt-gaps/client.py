"""usage: client.py URL OUT.json GROUPS   (GROUPS: comma-separated of sizes, marks, several, mid, small, prompts, long, c1, c4, arrive, arrive1, nowarm, pieces, code4)

Prompts of ordinary source text and decode of prose and code, at temperature 0. Each group records
its first-token time, token rate, the drive's reads (all, and up to the first token), the lowest
memory available and a hash of every answer. ``arrive`` sends a request while a long prompt runs.
Runs on the serving node with Sonar's checkout on PYTHONPATH."""
import hashlib, json, os, re, sys, threading, time, urllib.request, uuid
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
        if m and re.search(r"spec_|steps_total|accepted|draft|iteration_tokens", m[1]) and "bucket" not in m[1]:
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


samples = [(time.perf_counter(), disk())]


def watch():
    while True:
        time.sleep(0.05)
        samples.append((time.perf_counter(), disk()))


def read_by(t):
    """The drive's byte count at time ``t``."""
    return next((b for s, b in reversed(samples) if s <= t), samples[0][1])


threading.Thread(target=watch, daemon=True).start()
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
        g["gb_first"] = round((read_by(max(o["first"] for o in ok)) - d0) / 1e9, 1)
        g["ttft_s"] = [round(o["first"] - o["t0"], 2) for o in ok]
        tokens, span = sum(o["out"] - 1 for o in ok), max(o["last"] for o in ok) - min(o["first"] for o in ok)
        g["decode_tps"] = round(tokens / span, 2) if span > 0.01 and tokens else None
    result["groups"].append(g); json.dump(result, open(OUT, "w"), indent=1)
    print(time.strftime("%T"), name, "ttft", g.get("ttft_s"), "decode", g.get("decode_tps"), "prompt", [o.get("prompt") for o in out],
          "out", [o.get("out") for o in out], "sha", [o.get("sha") for o in out], "GB", g["disk_gb"], g.get("gb_first"), "low GiB", g["lowest_available_gib"],
          "errors", [o["error"] for o in out if "error" in o], flush=True)


def prompt_job(tokens, seed, wait=0.0, out=48):
    text = source_text(tokens, seed) + "\n\nName three functions from the text above and say what each one does."

    def job():
        time.sleep(wait)
        return chat(text, out, ignore_eos=True)

    return job


def chat_job(text, out=256, wait=0.0):
    def job():
        time.sleep(wait)
        return chat(text, out, ignore_eos=True)

    return job


for text in WARM if not {"nowarm", "code4"} & set(GROUPS) else ():
    group("warm", [chat_job(text, 192)])
if "sizes" in GROUPS:
    # The second prompts of 30K and 110K tokens and the one of 50K are answered at length: decode right after a prompt.
    for i, (tokens, out) in enumerate(((2000, 48), (4000, 48), (8000, 48), (12000, 48), (30000, 48), (30000, 192), (50000, 192),
                                       (110000, 48), (110000, 192), (380000, 48))):
        group(f"prompt-{tokens // 1000}k" + ("-long-answer" if out > 48 else ""), [prompt_job(tokens, 80 + i, out=out)])
if "marks" in GROUPS:  # for the boots with marks: a chunk alone, a few chunks, many
    for i, tokens in enumerate((12000, 30000, 110000, 110000)):
        group(f"prompt-{tokens // 1000}k", [prompt_job(tokens, 120 + i)])
if "code4" in GROUPS:  # the four code requests alone after the start, then after the same prompts in every boot
    CODE4 = lambda name: group(name, [chat_job(t) for t in CODE])
    [CODE4("code-c4-start") for _ in range(2)]
    for text in WARM:
        group("warm", [chat_job(text, 192)])
    for i in range(int(os.environ.get("LONG_PROMPTS", 2))):
        group("prompt-110k", [prompt_job(110000, 140 + i)])
        [CODE4(f"code-c4-after-{i}") for _ in range(4 if i == 0 else 2)]
if "pieces" in GROUPS:  # 2026-12-29-late-copies: each prompt with another variant
    folder = os.environ["PIECES"]
    for i, variant in enumerate(int(v) for v in os.environ.get("VARIANTS", "0 1 4 2 7 0").split()):
        open(folder + "/variant", "w").write(str(variant))
        group(f"variant-{variant}", [prompt_job(110000, 130 + i, out=8)])
if "several" in GROUPS:  # at once
    group("three-40k", [prompt_job(40000, 101 + i) for i in range(3)])
    group("four-10k", [prompt_job(10000, 105 + i) for i in range(4)])
if "small" in GROUPS:
    for i, tokens in enumerate((900, 1800, 3600, 7000, 14000)):
        group(f"prompt-{tokens}", [prompt_job(tokens, 50 + i)])
    for i in range(2):
        group("mid-c4", [prompt_job(tokens, 70 + 4 * i + j, out=64) for j, tokens in enumerate((300, 900, 1500, 2600))])
if "prompts" in GROUPS:
    for i, seed in enumerate((31, 32)):
        group("prompt-30k", [prompt_job(30000, seed)]); group("prompt-120k", [prompt_job(120000, seed)])
    for i, tokens in enumerate((38000, 50000, 64000, 80000)):
        group(f"prompt-{tokens // 1000}k", [prompt_job(tokens, 35 + i)])
if "long" in GROUPS:
    group("prompt-400k", [prompt_job(400000, 34)])
if "c1" in GROUPS:
    for a, b in zip(PROSE, CODE):
        group("prose-c1", [chat_job(a)]); group("code-c1", [chat_job(b)])
if "c4" in GROUPS:
    for name, texts in (("prose-c4", PROSE), ("code-c4", CODE)):
        group(name, [chat_job(t) for t in texts])
if "mid" in GROUPS:
    group("mid-c4", [prompt_job(tokens, 70 + j, out=64) for j, tokens in enumerate((300, 900, 1500, 2600))])
if "arrive1" in GROUPS:
    group("arrive-short", [prompt_job(110000, 41), chat_job(PROSE[0], 64, 14)])
if "arrive" in GROUPS:  # the second request comes while the first one's prompt runs
    for i, wait in enumerate((4, 12, 20)):
        group("arrive-short", [prompt_job(120000, 41 + i), chat_job(PROSE[i], 64, wait)])
    for i, wait in enumerate((7, 17)):
        group("arrive-10k", [prompt_job(120000, 44 + i), prompt_job(10000, 47 + i, wait)])
    group("arrive-30k", [prompt_job(120000, 49), prompt_job(30000, 60, 7)])
print("done", time.strftime("%T"))
