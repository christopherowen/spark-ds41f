"""usage: compare.py OUTDIR   The boots base-1, shared-1, shared-2, base-2 side by side: every group's speed, first token and
whole turn, whether the boots with the change are on one side of those without, the answers, and next turns in full."""
import json, statistics, sys
from pathlib import Path

ARMS = ("base-1", "base-2", "shared-1", "shared-2")
runs = {}
for arm in ARMS:
    path = Path(sys.argv[1]) / arm / "client.json"
    if path.exists():
        runs[arm] = json.loads(path.read_text())
groups = {arm: {} for arm in runs}
for arm, run in runs.items():
    for g in run["groups"]:
        groups[arm].setdefault(g["name"], []).append(g)
names = list(dict.fromkeys(name for arm in runs for name in groups[arm]))


def value(rows, key):
    if key == "tps":  # tokens by total time
        spans = [max(r["last"] for r in g["requests"]) - min(r["first"] for r in g["requests"]) for g in rows]
        return sum(r["out"] - 1 for g in rows for r in g["requests"]) / sum(spans)
    if key == "whole":
        return statistics.mean(max(r["last"] for r in g["requests"]) - min(r["t0"] for r in g["requests"]) for g in rows)
    return (min if key == "low_gib" else statistics.mean)(g[key] for g in rows)


def verdict(base, change, higher):
    if len(base) < 2 or len(change) < 2:
        return "one boot each" if base and change else ""
    if not higher:
        base, change = [-v for v in base], [-v for v in change]
    return "better" if min(change) > max(base) else "worse" if max(change) < min(base) else "within the spread"


for key, unit, higher in (("tps", "tok/s from the first token", True), ("ttft", "s to the first token", False),
                          ("whole", "s for the whole answer", False), ("low_gib", "GiB available at the lowest", True)):
    print(f"\n{unit}\n{'':14}" + "".join(f"{arm:>10}" for arm in runs) + "    change")
    for name in names:
        got = {arm: value(groups[arm][name], key) for arm in runs if name in groups[arm]}
        base, change = ([v for arm, v in got.items() if arm.startswith(kind)] for kind in ("base", "shared"))
        text = f"{(statistics.mean(change) / statistics.mean(base) - 1) * 100:+7.1f}%" if base and change else "       –"
        print(f"{name:14}" + "".join(f"{got[arm]:10.3f}" if arm in got else f"{'–':>10}" for arm in runs)
              + f"  {text}  {verdict(base, change, higher)}")

print("\nnext turns, one by one: prompt and cached tokens, s to the first token + s for the other tokens = whole turn, answer")
for name in names:
    if not name.startswith(("back", "once", "full-next", "chat-next", "same-memory", "same-fresh")):
        continue
    for i in range(max(len(groups[arm].get(name, ())) for arm in runs)):
        for arm in runs:
            if i < len(groups[arm].get(name, ())):
                r = groups[arm][name][i]["requests"][0]
                print(f"{name}[{i}] {arm:9} {r['prompt']:>8} {r['cached']:>8}  {r['first'] - r['t0']:6.3f} + {r['last'] - r['first']:6.3f} = "
                      f"{r['last'] - r['t0']:6.3f}  {r['sha']}")

print("\nanswers")
arms = list(runs)
for i, one in enumerate(arms):
    for other in arms[i + 1:]:
        same, bad = 0, []
        for name in names:
            for n, (a, b) in enumerate(zip(groups[one].get(name, ()), groups[other].get(name, ()))):
                for a, b in zip(a["requests"], b["requests"]):
                    if (a["prompt"], a["out"], a["sha"]) == (b["prompt"], b["out"], b["sha"]):
                        same += 1
                    else:
                        bad.append(f"{name}[{n}] from {a['cached']} and {b['cached']} cached tokens")
        print(f"{one} and {other}: {same} the same, {len(bad)} different{': ' if bad else ''}{'; '.join(bad)}")
for arm in arms:
    pairs = list(zip(groups[arm].get("same-memory", ()), groups[arm].get("same-fresh", ())))
    if pairs:
        print(f"{arm}, from memory and without a cache: {sum(a['requests'][0]['sha'] == b['requests'][0]['sha'] for a, b in pairs)} of {len(pairs)} the same")
for arm, run in runs.items():
    if run.get("again"):
        rows = run["again"]
        print(f"{arm}, next turns sent again: {sum(r['same'] for r in rows)} of {len(rows)} the same; from the same number of cached tokens "
              f"{sum(r['same'] for r in rows if r['cached'][0] == r['cached'][1])} of {sum(r['cached'][0] == r['cached'][1] for r in rows)}; "
              f"with 5 MB or more read for conversations and experts {sum(r['same'] for r in rows if r['gb'] >= 0.005)} of {sum(r['gb'] >= 0.005 for r in rows)}")
print("\nwritten to the drive, GB:", {arm: run.get("written_gb") for arm, run in runs.items()}, " left out for lack of time:",
      {arm: run["skipped"] for arm, run in runs.items() if run.get("skipped")})
