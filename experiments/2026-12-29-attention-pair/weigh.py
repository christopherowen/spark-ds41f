"""What a kernel of runs/ is worth in a step, weighed by the live rows of recorded answers.   weigh.py [FILE...]

A step holds n requests of six rows. How many of a request's rows are live is drawn from the recorded distribution, shifted to the mean of the case (as in estimate.py), each request
on its own. The layer times between the timed numbers of live rows are read on a straight line. 38 layers a step launch the kernel. Positive is faster than the served kernel.
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).parent
source = (HERE / "estimate.py").read_text()
scope = {}
exec(source[: source.index("def at(")] if "def at(" in source else source, scope)  # base and tilt
tilt = scope["tilt"]
CASES = [("One, 2 requests, prose", 64, 12, 2.76, 119.6), ("One, 2 requests, code", 64, 12, 3.16, 144.4), ("Two, 4 requests, prose", 32, 24, 2.42, 55.7), ("Two, 4 requests, code", 32, 24, 2.69, 56.3),
         ("Three, 5 requests, prose", 24, 30, 2.59, 33.0), ("Three, 5 requests, code", 24, 30, 3.16, 35.8), ("Three, 6 requests, prose", 24, 36, 2.59, 34.0), ("Three, 6 requests, code", 24, 36, 3.16, 36.8),
         ("Three, 8 requests, prose", 24, 48, 2.59, 35.8), ("Three, 8 requests, code", 24, 48, 3.16, 38.8), ("Four, 6 requests, prose", 16, 36, 2.97, 28.5), ("Four, 6 requests, code", 16, 36, 5.21, 38.2),
         ("Four, 7 requests, prose", 16, 42, 3.00, 29.8), ("Four, 7 requests, code", 16, 42, 5.20, 39.8), ("Four, 8 requests, prose", 16, 48, 3.03, 31.0), ("Four, 8 requests, code", 16, 48, 5.20, 41.3)]


def weighed(times, rows, mean):
    one, n, chance = tilt(mean), rows // 6, [1.0]
    for _ in range(n):
        chance = [sum(chance[j] * one[i - j] for j in range(max(0, i - 5), min(len(chance), i + 1))) for i in range(len(chance) + 5)]
    at = lambda live: times[min(int(live), 5) - 1] + (live - min(int(live), 5)) * (times[min(int(live), 5)] - times[min(int(live), 5) - 1])
    return sum(w * at((i + n) / n) for i, w in enumerate(chance))


found = {}
for path in sys.argv[1:] or sorted((HERE / "runs").glob("heads-*.jsonl")):
    for line in open(path):
        r = json.loads(line)
        for arm, times in r["arms"].items():
            found[r["heads"], r["rows"], r["indexed"], arm, r["live"]] = times["cold"]["base_us"] - times["cold"]["with_us"]
print("| Sparks and load | Live rows a request | Arm | 512 keys, us a layer | of a step | 100 keys, us a layer | of a step |\n|---|---:|---|---:|---:|---:|---:|")
for name, heads, rows, mean, step in CASES:
    for arm in ("pair", "decode"):
        if (heads, rows, 512, arm, 1) not in found:
            continue
        cells = [weighed([found[heads, rows, keys, arm, live] for live in range(1, 7)], rows, mean) for keys in (512, 100)]
        print(f"| {name} | {mean} | `{arm}` | " + " | ".join(f"{us:+.1f} | {us * 3.8 / step:+.2f}%" for us in cells) + " |")
