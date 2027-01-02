#!/usr/bin/env python3
"""settings.py URL CONTROL OUT.json TEXTS [ARM ...]: PyTorch's allocator settings in turns on one running engine, whose overlay/cache.py reads CONTROL. About 12 minutes on one Spark.

First 25 short, ten middle and four long prompts under today's setting with every allocation recorded (CONTROL.trace, for replay.py). Then each arm twice, in the order given and
then backwards: the same 25 short prompts of 30 to 1,000 tokens, each new to the cache, 8 tokens each, after PyTorch gave everything back. For every arm: the first tokens, what
PyTorch kept at the end beside what it uses, the most that was in use, and how often it asked the driver. Last, stream_interval 1, 4 and 16 in turns with eight answers of 200 tokens.
With `start` as the only arm: what the start left unused, by pool, and stream_interval. The engine keeps the settings of its profile."""
import glob, hashlib, json, os, statistics, sys, threading, time, urllib.request, uuid

URL, CONTROL, OUT, TEXTS = sys.argv[1:5]
TODAY = "garbage_collection_threshold:0.6"
ARMS = {  # settings, and the limit in MiB above what is in use when the arm begins
    "today": (TODAY, None), "nothing": ("", None), "round4": ("roundup_power2_divisions:4", None), "round8": ("roundup_power2_divisions:8", None),
    "split32": ("max_split_size_mb:32", None), "segment128": ("large_segment_size_mb:128", None), "limit400": ("", 400), "limit400gc": ("garbage_collection_threshold:0.98", 400),
    "limit400round4": ("roundup_power2_divisions:4", 400)}
SOURCE = "\n\n".join(open(p, encoding="utf-8").read() for p in sorted(glob.glob(f"{TEXTS}/**/*.md", recursive=True)))
assert len(SOURCE) > 300_000, f"only {len(SOURCE)} characters of text in {TEXTS}"
MODEL = json.load(urllib.request.urlopen(URL + "/v1/models"))["data"][0]["id"]
number, place = int(time.time()), 0
result = {"arms": [], "streams": []}


def ask(prompt, tokens, **more):
    body = {"model": MODEL, "prompt": prompt, "max_tokens": tokens, "temperature": 0, "ignore_eos": True, "stream": True, "cache_salt": uuid.uuid4().hex, "stream_options": {"include_usage": True}, **more}
    request = urllib.request.Request(URL + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    began, times, text, usage = time.perf_counter(), [], "", None
    with urllib.request.urlopen(request, timeout=600) as answer:
        for line in answer:
            if line.startswith(b"data: {"):
                piece = json.loads(line[6:])
                usage = piece.get("usage") or usage
                if piece["choices"]:
                    times.append(time.perf_counter() - began)
                    text += piece["choices"][0]["text"]
    return dict(first=times[0], last=times[-1], pieces=len(times), gaps=[b - a for a, b in zip(times, times[1:])], prompt=usage["prompt_tokens"], out=usage["completion_tokens"], sha=hashlib.sha256(text.encode()).hexdigest()[:10])


def control(**wish):
    """The next step of the engine applies it."""
    global number
    number += 1
    with open(CONTROL + ".new", "w") as out:
        json.dump(dict(n=number, **wish), out)
    os.replace(CONTROL + ".new", CONTROL)
    ask("One.", 2)
    for _ in range(600):
        if os.path.exists(f"{CONTROL}.{number}"):
            time.sleep(0.05)
            return json.load(open(f"{CONTROL}.{number}"))
        time.sleep(0.1)
    raise SystemExit("the engine did not read " + CONTROL)


def text(tokens, k):
    at = (k * 104_729) % (len(SOURCE) - 5 * tokens)
    return f"Text {k}: {SOURCE[at:at + int(3.6 * tokens)]}"


SHORT = [text(n, k) for k, n in enumerate(sorted(range(30, 1000, 39), key=lambda n: n * 7919 % 101))]
M = 1 << 20
START = sys.argv[5:] == ["start"]  # only what the start left, and stream_interval
ask(text(600, 99), 16)
if START:
    for prompt in SHORT[:8]:
        ask(prompt, 24)
    control(empty=True, trace=True)
    control(dump=True)
    pools = {}
    for _, total, _, pool, blocks in json.load(open(CONTROL + ".trace"))["before"]:
        free = sum(b[1] for b in blocks if b[2] == "inactive")
        p = pools.setdefault(pool, [0, 0, 0, 0]); p[0] += total; p[1] += free; p[2] += free == total; p[3] = max(p[3], free)
    for pool, (total, free, whole, most) in sorted(pools.items()):
        print(f"after the start, pool {pool}: {total / M:6.0f} MiB from the driver, {free / M:5.0f} unused, the most in one segment {most / M:5.0f}; {whole} segments hold nothing", flush=True)
else:
    control(conf=TODAY, empty=True, trace=True)
for prompt in SHORT if not START else ():
    ask(prompt, 8)
for k, n in enumerate((1100, 5200, 1900, 7800, 2600, 6400, 3300, 4700, 4000, 7100, 12_000, 40_000, 20_000, 30_000) if not START else ()):
    ask(text(n, 200 + k), 24)
    if k == 9:
        for _ in range(3):
            ask(SHORT[k], 40)
show = lambda name, a: f"{name:15} kept {(a['reserved'] - a['allocated']) / M:6.0f} MiB, most in use {(a['peak_allocated'] - a['allocated']) / M:5.0f}, driver asked {a['driver_allocs']} gave {a['driver_frees']}, available {a['available'] / M:6.0f}"
if not START:
    print(show("recorded part", control(dump=True)), flush=True)
arms = [] if START else sys.argv[5:] or list(ARMS)
for name in arms + arms[::-1]:
    conf, limit = ARMS[name]
    before = control(conf=conf, cap_mib=limit, empty=True)
    runs = [ask(prompt, 8) for prompt in SHORT]
    after = control()
    after["asked"], after["gave"] = after["driver_allocs"] - before["driver_allocs"], after["driver_frees"] - before["driver_frees"]
    result["arms"].append(dict(name=name, conf=before.get("conf"), before=before, after=after, runs=runs))
    print(f"{name:15} first token mean {1e3 * statistics.mean(r['first'] for r in runs):7.1f} ms, the worst {1e3 * max(r['first'] for r in runs):6.0f}; kept {(after['reserved'] - after['allocated']) / M:5.0f} MiB (at the start {(before['after_reserved'] - before['after_allocated']) / M:4.0f}), most in use "
          f"{(after['peak_allocated'] - before['after_allocated']) / M:4.0f}; driver asked {after['asked']}, given back {after['gave']}, retries {after['retries'] - before['retries']}; answers {hashlib.sha256(''.join(r['sha'] for r in runs).encode()).hexdigest()[:10]}", flush=True)
    json.dump(result, open(OUT, "w"))
if not START:
    control(conf=TODAY, empty=True)
for interval in (1, 4, 16, 16, 4, 1):
    got = [None] * 8
    def one(i):
        got[i] = ask(f"Write a long story about harbour number {i}.", 200, stream_interval=interval)
    threads = [threading.Thread(target=one, args=(i,)) for i in range(8)]
    began = time.perf_counter(); [t.start() for t in threads]; [t.join() for t in threads]; took = time.perf_counter() - began
    gaps = sorted(g for r in got for g in r["gaps"])
    result["streams"].append(dict(interval=interval, took=took, runs=got))
    print(f"stream_interval {interval:2}: eight answers of 200 tokens in {took:6.2f} s, {sum(r['pieces'] for r in got)} pieces, first token {1e3 * statistics.mean(r['first'] for r in got):6.0f} ms, between pieces median {1e3 * gaps[len(gaps) // 2]:5.0f} ms, one in a hundred {1e3 * gaps[int(0.99 * len(gaps))]:5.0f}; answers {hashlib.sha256(''.join(r['sha'] for r in got).encode()).hexdigest()[:10]}", flush=True)
json.dump(result, open(OUT, "w"))
