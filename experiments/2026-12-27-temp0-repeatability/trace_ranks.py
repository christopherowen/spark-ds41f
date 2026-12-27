#!/usr/bin/env python3
"""List the steps where the ranks verified different tokens, committed different tokens or stood at different positions.

    trace_ranks.py RANK0.jsonl RANK1.jsonl [--show N]
"""
import argparse, collections, json

p = argparse.ArgumentParser()
p.add_argument("ranks", nargs=2); p.add_argument("--show", type=int, default=20)
a = p.parse_args()
count, shown = collections.Counter(), 0
for x, y in zip(*[(l for l in map(json.loads, open(f)) if "step" in l) for f in a.ranks]):
    if x["step"] != y["step"]: raise SystemExit("ranks are not at the same step")
    if "ids" not in x or any(r.startswith("_warmup") for r in x["reqs"]): continue
    count["steps"] += 1
    for i, rid in enumerate(x["reqs"]):
        count["request steps"] += 1
        q = slice(x["qsl"][i], x["qsl"][i + 1])
        diff = [k for k in ("spec", "sched") if x[k][i] != y[k][i]]
        if x["qsl"] != y["qsl"]: diff.append("offsets")
        n = x["num_sampled"][i], y["num_sampled"][i]
        if n[0] != n[1]: diff.append("number committed")
        if x["sampled"][i][: min(n)] != y["sampled"][i][: min(n)]: diff.append("tokens committed")
        if x["ids"][q] != y["ids"][q]: diff.append("ids")
        if x["pos"][q] != y["pos"][q]: diff.append("positions")
        if not diff: continue
        count["request steps with a difference"] += 1
        count.update("differs: " + k for k in diff)
        shown += 1
        if shown <= a.show:
            print("step", x["step"], rid[-8:], "batch", len(x["reqs"]), "spec", x["spec"][i], x["steps"], "cut", x["cut"] and x["cut"][i], y["cut"] and y["cut"][i], "n", n, diff)
            for l in (x, y): print("     pos", l["pos"][q][0], "ids", l["ids"][q][:26], "commit", l["sampled"][i][: l["num_sampled"][i]])
print(json.dumps(count, indent=1))
