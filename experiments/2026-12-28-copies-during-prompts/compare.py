"""usage: compare.py RUNS BASE,BASE CHANGE,CHANGE   (names of arms under RUNS)

One line for each group: first-token time, decode rate and bytes read before the first token in every
arm, the change of the means, and whether all answers are the same. ``arrive`` groups have one line
for each request."""
import json, sys
from pathlib import Path

runs, base, change = Path(sys.argv[1]), sys.argv[2].split(","), sys.argv[3].split(",")
arms = {n: json.loads((runs / n / "client.json").read_text())["groups"] for n in base + change}


def rows(groups):
    for i, g in enumerate(groups):
        ok = [r for r in g["requests"] if "error" not in r]
        if len(ok) < len(g["requests"]):
            print("ERROR", g["name"], g["requests"])
        sha = " ".join(r["sha"] for r in ok)
        if g["name"].startswith("arrive"):
            for j, r in enumerate(ok):
                rate = (r["out"] - 1) / max(1e-9, r["last"] - r["first"])
                yield (i, j), g["name"] + ("/long" if j == 0 else "/other"), r["prompt"], r["first"] - r["t0"], rate, g["gb_first"], r["sha"], g["lowest_available_gib"]
        else:
            yield (i, 0), g["name"], sum(r["prompt"] for r in ok), max(g["ttft_s"]), g["decode_tps"] or 0, g["gb_first"], sha, g["lowest_available_gib"]


table = {n: {r[0]: r[1:] for r in rows(g)} for n, g in arms.items()}
mean = lambda v: sum(v) / len(v)
print("| Group | Prompt | First token, s | | Decode, tok/s | | GB before it | Same answers |")
print("|---|---:|---:|---:|---:|---:|---:|---|")
for key in table[base[0]]:
    if any(key not in table[n] for n in arms):
        continue
    cell = {n: table[n][key] for n in arms}
    name, prompt = cell[base[0]][:2]
    out = []
    for column, digits in ((2, 2), (3, 1)):
        a, b = [cell[n][column] for n in base], [cell[n][column] for n in change]
        out += [" ".join(f"{v:.{digits}f}" for v in a) + " → " + " ".join(f"{v:.{digits}f}" for v in b),
                f"{(mean(b) / mean(a) - 1) * 100:+.1f}%" if mean(a) else ""]
    gb = " ".join(f"{cell[n][4]:.0f}" for n in base) + " → " + " ".join(f"{cell[n][4]:.0f}" for n in change)
    same = len({cell[n][5] for n in arms}) == 1
    print(f"| {name} | {prompt} | {out[0]} | {out[1]} | {out[2]} | {out[3]} | {gb} | {'yes' if same else 'NO'} |")
for n in arms:
    print(n, "lowest available GiB", min(v[6] for v in table[n].values()))
