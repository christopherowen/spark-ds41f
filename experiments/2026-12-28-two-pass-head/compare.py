#!/usr/bin/env python3
"""compare.py RUNS_DIR BOOT...: first token and decode by kind of request, and whether the answers are the same."""
import json, statistics as st, sys

E, arms = sys.argv[1], sys.argv[2:]
d = {a: json.load(open(f"{E}/{a}/client.json"))["groups"] for a in arms}
names = list(dict.fromkeys(g["name"] for g in d[arms[0]]))


def tps(groups):
    return (sum(r["out"] - 1 for g in groups for r in g["requests"])
            / sum(g["last"] - min(r["first"] for r in g["requests"]) for g in groups))


print(f"{'':16s}" + "".join(f"{a:>22s}" for a in arms))
for n in names + ["straight (both)", "four (both)"]:
    pick = lambda a: [g for g in d[a] if (g["name"].startswith(n.split()[0]) if "(" in n else g["name"] == n)]
    print(f"{n:16s}" + "".join(f"{st.mean(g['ttft'] for g in pick(a)):9.3f}s {tps(pick(a)):8.3f}/s " for a in arms), len(pick(arms[0])))
for a in arms:
    print(a, "lowest free memory", min(g["available_gib"] for g in d[a]), "GiB, read while decoding one request",
          round(sum(g["gb_decode"] for g in d[a] if g["name"].startswith("straight")), 1), "GB")
for a in arms:  # the head's own time, from timing/sitecustomize.py
    total = {}
    for line in open(f"{E}/{a}/head-times.jsonl"):
        for r in json.loads(line):
            t = total.setdefault((r["call"], r["best"], r["band"]), [0, 0.0]); t[0] += r["steps"]; t[1] += r["ms"]
    print(a, "head, ms a step:", "; ".join(f"{k[0]} best {k[1]} rows {k[2]}: {ms / n:.3f} ({n})" for k, (n, ms) in sorted(total.items(), key=str) if n >= 20))
ref = [r["sha"] for g in d[arms[0]] for r in g["requests"]]
for a in arms[1:]:
    print(a, "same answers", sum(x == r["sha"] for x, r in zip(ref, (r for g in d[a] for r in g["requests"]))), "of", len(ref))
