#!/usr/bin/env python3
"""beside.py RUNS_DIR BOOT...: two answers and a long prompt that comes while they run (`beside`): the prompt's first token, how long the
answers' steps took before it, during it and in the 24 steps after it. A step is a time at which an answer's text arrives; the
first arrivals after the prompt's first token are the steps after it."""
import json, sys
from statistics import mean, median

rows = {}
for boot in sys.argv[2:]:
    out = []
    for g in json.load(open(f"{sys.argv[1]}/{boot}/client.json"))["groups"]:
        if g["name"] != "beside":
            continue
        *answers, prompt = g["requests"]
        start, end = prompt["t0"], prompt["first"]
        before, during, after = [], [], []
        for a in answers:
            gaps = [(y, y - x) for x, y in zip(a["times"], a["times"][1:])]
            before += [d for t, d in gaps if t <= start]
            during += [d for t, d in gaps if start < t <= end]
            after += [d for t, d in gaps if t > end][:24]
        ms = lambda x: 1000 * mean(x) if x else float("nan")
        out.append((end - start, ms(before), ms(during), 1000 * median(during) if during else float("nan"), ms(after), len(during)))
    rows[boot] = [mean(c) for c in zip(*out)]
print(f"{'':22s}" + "".join(f"{b:>11s}" for b in rows))
for i, name in enumerate(("prompt, first token s", "step before, ms", "step during, ms", "  its median, ms", "24 steps after, ms", "steps during")):
    print(f"{name:22s}" + "".join(f"{v[i]:11.2f}" for v in rows.values()))
