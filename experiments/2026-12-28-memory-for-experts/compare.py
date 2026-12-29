"""usage: compare.py OUTDIR [ARMS]   Compares base-1, base-2 with slots-1, slots-2 (or other four, as base-1,base-2,set-1,set-2): every group's boots side by side,
whether both boots with the change beat both without, and whether all answers are the same."""
import json, statistics, sys
from pathlib import Path

ARMS = sys.argv[2].split(",") if len(sys.argv) > 2 else ("base-1", "base-2", "slots-1", "slots-2")
folder = Path(sys.argv[1])  # as arm.sh writes it, or results/
files = {arm: folder / f"{arm}.json" if (folder / f"{arm}.json").exists() else folder / arm / "client.json" for arm in ARMS}
runs = {arm: json.loads(files[arm].read_text())["groups"] for arm in ARMS}
for groups in runs.values():  # with and without the first request after the start
    groups += [dict(g, name="warm, not first") for g in [g for g in groups if g["name"] == "warm"][1:]]
names = list(dict.fromkeys(g["name"] for g in runs[ARMS[0]]))


def verdict(values, higher_is_better):
    base, slots = values[:2], values[2:]
    if not higher_is_better:
        base, slots = [-v for v in base], [-v for v in slots]
    return "better" if min(slots) > max(base) else "worse" if max(slots) < min(base) else "within the spread"


for key, unit, higher in (("tps", "tok/s from the first token", True), ("ttft", "s to the first token", False),
                          ("gb_first", "GB read before the first token", False),
                          ("gb_decode", "GB read after it", False), ("available_gib", "GiB available at the lowest", True)):
    print(f"\n{unit}\n{'':16}" + "".join(f"{arm:>10}" for arm in ARMS) + "    change")
    for name in names:
        # Rates of equal token counts: the harmonic mean is tokens by total time.
        mean = min if key == "available_gib" else statistics.harmonic_mean if key == "tps" else statistics.mean
        values = [mean([g[key] for g in runs[arm] if g["name"] == name]) for arm in ARMS]
        base, slots = statistics.mean(values[:2]), statistics.mean(values[2:])
        change = f"{(slots / base - 1) * 100:+7.1f}%" if base else "      –"
        print(f"{name:16}" + "".join(f"{v:10.2f}" for v in values) + f"  {change}  {verdict(values, higher)}")

print("\nanswers")
hashes = {arm: [(g["name"], i, r["sha"], r["out"]) for g in runs[arm] if g["name"] != "warm, not first" for i, r in enumerate(g["requests"])] for arm in ARMS}
for arm in ARMS[1:]:
    if len(hashes[arm]) != len(hashes[ARMS[0]]):
        print(f"{arm}: {len(hashes[arm])} answers against {len(hashes[ARMS[0]])}")
    other = [f"{a[0]}[{n}]" for n, (a, b) in enumerate(zip(hashes[ARMS[0]], hashes[arm])) if a != b]
    print(f"{arm} against {ARMS[0]}: {len(hashes[arm]) - len(other)} the same, different: {', '.join(other) or 'none'}")
