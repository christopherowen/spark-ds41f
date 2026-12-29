"""usage: cuts.py URL CONTAINER OUT.json SECONDS [ORDER]   In a checkout of the documents (docs/). One engine with switch.patch.

The same prompts, given as token numbers, with a last chunk of its own (off) and with one that takes the rest along (on), in the order off on on off (ORDER 2: on off
off on). Printed for each: the first token, the 60 tokens after it, the 67 after those, what the drive read before the first token, the lowest memory available.
Between them: one short request, and four, that arrive 3 or 9 s after a prompt of 40,000 or 60,000 tokens, and four that are already answering when it comes.
Printed for these: the longest wait for a first token, and the longest gap between two tokens of the short ones until the long one answers.
The next group starts only if it fits into SECONDS."""
import glob, hashlib, json, subprocess, sys, threading, time, urllib.request, uuid

URL, CONTAINER, OUT, SECONDS = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
ORDER = ("on", "off", "off", "on") if sys.argv[5:] == ["2"] else ("off", "on", "on", "off")
WHOLE = 32768
GROUPS = [WHOLE + 4000, 3 * WHOLE + 1000, WHOLE + 28000, "one, 3 s", "one, 9 s", "four, 3 s", "four before", WHOLE + 8192, WHOLE + 256, WHOLE + 1000, "four, 9 s", 4 * WHOLE + 7328, WHOLE + 16384, WHOLE]
LENGTHS = [g for g in GROUPS if isinstance(g, int)]
began = time.time()


def post(path, body, timeout=900):
    return urllib.request.urlopen(urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=timeout)


MODEL = json.load(urllib.request.urlopen(URL + "/v1/models", timeout=30))["data"][0]["id"]
TOKENS = json.load(post("/tokenize", dict(model=MODEL, prompt="".join(open(p).read() for p in sorted(glob.glob("docs/**/*.md", recursive=True))), add_special_tokens=False)))["tokens"]
samples = []
text = lambda at, count: (TOKENS[at % len(TOKENS):] + TOKENS)[:count]


def watch():
    while True:
        read = next(int(l.split()[5]) * 512 for l in open("/proc/diskstats") if l.split()[2] == "nvme0n1")
        free = next(int(l.split()[1]) / 2**20 for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
        samples.append((time.perf_counter(), read, free)); time.sleep(0.05)


threading.Thread(target=watch, daemon=True).start()


def ask(tokens, n, marks=None):
    body = dict(model=MODEL, prompt=tokens, max_tokens=n, temperature=0, ignore_eos=True, stream=True, stream_options=dict(include_usage=True, continuous_usage_stats=True), cache_salt=uuid.uuid4().hex)
    start, times, words = time.perf_counter(), [], ""
    with post("/v1/completions", body) as answer:
        for line in answer:
            if line.startswith(b"data: {"):
                event = json.loads(line[6:])
                if event.get("choices"):
                    words += event["choices"][0].get("text") or ""
                    times.append((time.perf_counter(), event["usage"]["completion_tokens"]))
    at = lambda count: next(t for t, c in times if c >= count)
    first = times[0][0]
    if marks is not None:
        marks += [t for t, _ in times]
    got = dict(tokens=len(tokens), first=round(first - start, 3), answer=hashlib.sha256(words.encode()).hexdigest()[:12])
    if n >= 128:
        got |= dict(to_60=round(at(60) - first, 3), to_127=round(at(127) - at(60), 3))
    before = [s for s in samples if start <= s[0] <= first]
    return got | dict(gb=round((before[-1][1] - before[0][1]) / 1e9, 1), lowest=round(min(s[2] for s in samples if s[0] >= start), 2))


def cut(which):
    subprocess.run(["docker", "exec", "-u", "0", CONTAINER, "sh", "-c", f"echo {which} > /tmp/long"], check=True)


rows, longest = [], 60
def keep(kind, which, got):
    rows.append(dict(kind=kind, cut=which, at=time.strftime("%T", time.gmtime()), **got)); json.dump(rows, open(OUT, "w"), indent=1)
    print(kind, which, {k: v for k, v in got.items()}, flush=True)


for words in ("Explain how a heat pump works.", "Write a Python script that renames photos by date."):
    ask(json.load(post("/tokenize", dict(model=MODEL, prompt=words)))["tokens"], 128)


def beside(which, group):
    """Short requests beside a long prompt. Its last chunk runs from about 10 s on with a cut of its own, from the start with the longer one."""
    count, before = 1 if group.startswith("one") else 4, group == "four before"
    marks, short, long = [[] for _ in range(count)], [None] * count, {}

    def one(i):
        short[i] = ask(text(150_000 + 1000 * i, 100), 160 if count > 1 else 32, marks[i])

    others = [threading.Thread(target=one, args=(i,)) for i in range(count)]
    main = threading.Thread(target=lambda: long.update(ask(text(100_000, 40_000 if count == 1 else 60_000), 32)))
    if before:
        [t.start() for t in others]; time.sleep(4); start = time.perf_counter(); main.start()
    else:
        start = time.perf_counter(); main.start(); time.sleep(int(group.split()[1])); [t.start() for t in others]
    main.join(); end = start + long["first"]; [t.join() for t in others]
    gaps = [b - a for m in marks for a, b in zip(m, m[1:]) if b > start and a < end]
    return dict(wait=max(s["first"] for s in short), gap=round(max(gaps, default=0), 3), long=long["first"], gaps_above_1s=sum(g > 1 for g in gaps),
                answer=long["answer"] + "".join(s["answer"] for s in short))


for i, group in enumerate(GROUPS):
    need = longest * group / 60000 if isinstance(group, int) else 170
    if time.time() - began + need > SECONDS:
        print(f"no time for {group}"); continue
    start = time.time()
    for which in ORDER:
        cut(which); keep(group if isinstance(group, str) else "prompt", which, beside(which, group) if isinstance(group, str) else ask(text(i * 9000, group), 128))
    if isinstance(group, int):
        longest = max(longest, (time.time() - start) * 60000 / group)
print()
mean = lambda values: sum(values) / len(values)
for length in LENGTHS:
    got = {w: [r for r in rows if r["kind"] == "prompt" and r["tokens"] == length and r["cut"] == w] for w in ("off", "on")}
    if all(got.values()):
        part = lambda key: "  ".join(f"{mean([r[key] for r in got[w]]):6.2f}" for w in ("off", "on"))
        print(f"{length:7} tokens, rest {length % WHOLE:5}: first token {part('first')} s ({100 * (mean([r['first'] for r in got['on']]) / mean([r['first'] for r in got['off']]) - 1):+.1f}%), "
              f"next 60 {part('to_60')} s, next 67 {part('to_127')} s, read {part('gb')} GB, answers {'the same' if len({r['answer'] for w in got.values() for r in w}) == 1 else 'DIFFERENT'}")
for group in GROUPS:
    got = {w: [r for r in rows if r["kind"] == group and r["cut"] == w] for w in ("off", "on")}
    if isinstance(group, str) and all(got.values()):
        print(f"{group:12}: " + "; ".join(f"{name} " + ", ".join(f"{w} {[r[key] for r in got[w]]}" for w in got) for name, key in (("longest wait", "wait"), ("longest gap", "gap"), ("the long one's first token", "long")))
              + f"; answers {'the same' if len({r['answer'] for w in got.values() for r in w}) == 1 else 'DIFFERENT'}")
print("lowest memory available", min(s[2] for s in samples).__round__(2), "GiB")
