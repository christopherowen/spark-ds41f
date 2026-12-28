"""usage: compare.py answers FIRST.json OTHER.json    exit 1 if an answer differs
       compare.py times OUTDIR                      without-1, without-2 against with-1, with-2: by group and band, and request by request"""
import json, statistics, sys
from collections import defaultdict
from pathlib import Path

ARMS = ("without-1", "without-2", "with-1", "with-2")


def rows(path):
    return json.load(open(path))["groups"]


if sys.argv[1] == "answers":
    a, b = ([(g["group"], g["band"], r["prompt"], r["out"], r["sha"]) for g in rows(p) for r in g["requests"]] for p in sys.argv[2:4])
    other = [f"{x[0]} {x[1] or ''}[{i}]" for i, (x, y) in enumerate(zip(a, b)) if x != y]
    print(f"answers of {Path(sys.argv[3]).parent.name}: {len(b) - len(other)} of {len(a)} the same, different: {', '.join(other) or 'none'}")
    sys.exit(bool(other) or len(a) != len(b))

runs = {arm: rows(Path(sys.argv[2]) / arm / "client.json") for arm in ARMS}


def line(name, values, higher):
    """Better or worse only if both boots with the change are on the same side of both without."""
    without, with_ = values[:2], values[2:]
    change = 100 * (statistics.mean(with_) / statistics.mean(without) - 1)
    sign = 1 if higher else -1
    verdict = "better" if min(sign * v for v in with_) > max(sign * v for v in without) else "worse" if max(sign * v for v in with_) < min(sign * v for v in without) else "within the spread"
    print(f"{name:26}" + "".join(f"{v:11.3f}" for v in values) + f"  {statistics.mean(with_) - statistics.mean(without):+8.3f} {change:+6.1f}%  {verdict}")


for key, title, higher in (("ttft", "seconds to the first token, mean of the requests", False), ("gb_first", "GB read before the first token", False), ("tps", "tokens per second after the first token", True)):
    print(f"\n{title}\n{'':26}" + "".join(f"{arm:>11}" for arm in ARMS) + "      change")
    names = list(dict.fromkeys((g["group"], g["band"]) for g in runs[ARMS[0]] if (g["band"] is None) == (key == "tps") or key == "ttft"))
    for name in names:
        mean = statistics.harmonic_mean if key == "tps" else statistics.mean
        line(" ".join(n for n in name if n), [mean([g[key] for g in runs[arm] if (g["group"], g["band"]) == name]) for arm in ARMS], higher)

print("\nrequest by request: rows, seconds to the first token")
for i, g in enumerate(runs[ARMS[0]]):
    if g["band"]:
        line(f"{g['group']} {g['rows']}", [runs[arm][i]["ttft"] for arm in ARMS], False)
print("\nlowest GiB available:", {arm: min(g["available_gib"] for g in runs[arm]) for arm in ARMS})
