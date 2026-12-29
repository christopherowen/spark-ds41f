"""usage: step_ms.py FILE.jsonl...   Milliseconds that index selection takes in a decode step: layers 2, 8 and 14 (524,288 positions) and layer 20 (1,048,576), cold, mean of the runs.

old = candidate-91 r15, four = block maxima repaired with four blocks an SM, requests4 = groups of up to four rows that begin with each request, all = all positions.
Then every case where all positions are more than 1% slower than another way, and the saving as a share of recorded decode steps."""
import json, sys
from collections import defaultdict

STEPS = {"one Spark": {2: (120.0, 143.9), 4: (129.6, 150.5)}, "two": {2: (52.0, 53.9), 4: (55.8, 55.5)}, "three": {2: (29.8, 32.4), 4: (30.8, 34.3), 8: (35.3, 38.7)},
         "four": {2: (25.3, 27.7), 4: (26.6, 29.9), 8: (30.7, 35.5)}}  # median ms with 2, 4 and 8 requests, prose and code: the recorded benchmark of release 1209
times = defaultdict(list)
for path in sys.argv[1:]:
    for row in map(json.loads, open(path)):
        if row["what"] == "select":
            for arm, got in row["arms"].items():
                times[row["step"], row["context"] >> 10, row["width"] >> 19, "old" if arm == "control" else arm].append(got["cold"]["base_us" if arm == "control" else "with_us"])
us = {key: sum(v) / len(v) for key, v in times.items()}
steps = list(dict.fromkeys(key[0] for key in us))


def ms(step, context, arm):
    parts = us.get((step, context, 1, arm)), us.get((step, context, 2, arm))
    return None if None in parts else (3 * parts[0] + parts[1]) / 1000


print("requests x launched/live rows: old four requests4 all")
for step in steps:
    cells = [(c, [ms(step, c, arm) for arm in ("old", "four", "requests4", "all")]) for c in (4, 16, 32, 64, 128, 256)]
    print(f"{step:16}", " | ".join(f"{c}K " + " ".join(f"{v:.2f}" for v in row) for c, row in cells if None not in row))
print("\nall positions slower by more than 1%, one layer, us")
for step, context, width, arm in sorted(us, key=lambda k: (k[3], k[0], k[1])):
    if arm in ("old", "four") and (step, context, width, "all") in us:
        a, b = us[step, context, width, arm], us[step, context, width, "all"]
        if b > 1.01 * a:
            print(f"than {arm:5} {step:16} {context:3}K {'layer 20' if width == 2 else '2, 8, 14':9} {a:7.1f} > {b:7.1f}  {100 * (a / b - 1):+.0f}%")
print("\nsaving against old, % of a decode step (prose, code)")
for sparks, by in STEPS.items():
    for requests, (prose, code) in by.items():
        print(f"{sparks:9} {requests} requests", " | ".join(
            f"{c}K, {live} live: {saved:.2f} ms {100 * saved / prose:.1f} {100 * saved / code:.1f}" for c in (4, 32, 128) for live in (6, 2)
            for saved in [ms(f"{requests}x6/{live}", c, "old") - ms(f"{requests}x6/{live}", c, "all")]))
