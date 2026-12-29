#!/usr/bin/env python3
"""third.py RUNS_DIR ARM: whether ARM, which two comparisons share, needs a third boot. The rule was written before the first boot.
Exit status 0: it does; 3: it does not; anything else is a fault of this script. A third boot is added if one of these holds:

1. The two boots of ARM differ by more than the pair of every other arm: in the mean over the groups that all arms have, or in the
   group in which a pair differs most. A pair's difference in a group is that of its two decode rates over their mean; groups of
   fewer than 200 tokens do not count.
2. In a boot of ARM the drive throttled: a thermal management count is higher after it than before.
3. In a boot of ARM another container ran or was started while the client ran.
4. A boot of ARM was ended by the memory guard.

With a third boot all three count in both comparisons; none is left out."""
import json, re, sys
from pathlib import Path

runs, shared = Path(sys.argv[1]), sys.argv[2]
boots = sorted(path.name for path in runs.iterdir() if re.fullmatch(r"[a-z]+-[12]", path.name))
arms = {arm: [b for b in boots if b.rsplit("-", 1)[0] == arm] for arm in dict.fromkeys(b.rsplit("-", 1)[0] for b in boots)}
assert len(arms) > 1 and all(len(pair) == 2 for pair in arms.values()), arms
reasons = []
for boot in arms[shared]:
    summary = (runs / boot / "summary.txt").read_text()
    counts = [[int(n) for n in re.findall(r"Thermal Management T\d Trans Count ?: ?(\d+)", line)] for line in summary.splitlines() if "Trans Count" in line]
    if len(counts) != 2 or not counts[0]:
        reasons.append(f"{boot}: the drive's counters were not read before and after it")
    elif counts[0] != counts[1]:
        reasons.append(f"{boot}: the drive throttled, thermal management counts {counts[0]} before and {counts[1]} after")
    others = re.findall(r"^other containers: (.+)$", summary, re.M)
    if others != ["none"]:
        reasons.append(f"{boot}: other containers: {others}")
    if "guard: killed" in summary:
        reasons.append(f"{boot}: ended by the memory guard")
if not any("memory guard" in reason for reason in reasons):
    rates = {}
    for boot in boots:
        groups = {}
        for g in json.loads((runs / boot / "client.json").read_text())["groups"]:
            total = groups.setdefault(g["name"], [0, 0])
            total[0] += sum(r["out"] - 1 for r in g["requests"])
            total[1] += max(r["last"] for r in g["requests"]) - min(r["first"] for r in g["requests"])
        rates[boot] = {name: tokens / seconds for name, (tokens, seconds) in groups.items() if tokens >= 200}
    common = [name for name in rates[boots[0]] if all(rates[boot].get(name, 0) for boot in boots)]
    apart = {arm: [200 * abs(rates[a][n] - rates[b][n]) / (rates[a][n] + rates[b][n]) for n in common] for arm, (a, b) in arms.items()}
    mean = {arm: sum(v) / len(v) for arm, v in apart.items()}
    most = {arm: max(v) for arm, v in apart.items()}
    print(f"two boots of an arm differ, over {len(common)} groups: "
          + "; ".join(f"{arm} {mean[arm]:.2f}% in the mean, {most[arm]:.2f}% at most ({common[apart[arm].index(most[arm])]})" for arm in arms))
    for title, value in (("in the mean", mean), ("in one group", most)):
        if value[shared] > max(v for arm, v in value.items() if arm != shared):
            reasons.append(f"the two boots of {shared} differ more than those of every other arm {title}")
print("\n".join(reasons) or f"no third boot of {shared}")
sys.exit(0 if reasons else 3)
