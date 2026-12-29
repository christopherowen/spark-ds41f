#!/usr/bin/env python3
"""apart.py RUNS_DIR BOOT BOOT: the decode rate of two boots of one build by kind of answer. Exit 0 if a kind differs by more than 2%, 1 if none does."""
import json, sys

runs, *boots = sys.argv[1:]
rates = []
for boot in boots:
    kinds = {}
    for g in json.load(open(f"{runs}/{boot}/client.json"))["groups"]:
        if g["name"] in ("one prose", "one code", "four prose", "four code", "eight", "mix"):
            r, k = g["requests"], kinds.setdefault(g["name"], [0, 0])
            k[0] += sum(x["out"] - 1 for x in r); k[1] += max(x["last"] for x in r) - min(x["first"] for x in r)
    rates.append({name: tokens / seconds for name, (tokens, seconds) in kinds.items()})
off = {name: 100 * (rates[1][name] / rate - 1) for name, rate in rates[0].items()}
print(f"{boots[1]} against {boots[0]}, tok/s: " + ", ".join(f"{name} {x:+.1f}%" for name, x in off.items()))
sys.exit(0 if max(map(abs, off.values())) > 2 else 1)
