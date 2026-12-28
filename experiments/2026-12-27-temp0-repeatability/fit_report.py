#!/usr/bin/env python3
"""Compare what the ranks' copy proposals decided from (the "after" lines of trace.patch).

    fit_report.py RANK0.jsonl RANK1.jsonl [--show N]
"""
import argparse, collections, itertools, json

p = argparse.ArgumentParser()
p.add_argument("ranks", nargs=2); p.add_argument("--show", type=int, default=6)
a = p.parse_args()
count, shown, first = collections.Counter(), collections.Counter(), {}
batch = {}
for x, y in zip(*[map(json.loads, open(f)) for f in a.ranks]):
    if "step" in x:
        batch[x["step"]] = len(x["reqs"]), any(r.startswith("_warmup") for r in x["reqs"])
        continue
    n, warm = batch.get(x["after"], (0, True))
    if warm: continue
    count["proposals"] += 1
    for key in ("fit", "shift", "drafts", "conf", "chosen", "estimates", "out"):
        if x[key] != y[key]:
            count["differs: " + key] += 1
            first.setdefault(key, x["after"])
    if x["out"] != y["out"]:
        shown["out"] += 1
        if shown["out"] <= a.show:
            for i in range(len(x["slots"])):
                if x["out"][i] != y["out"][i]:
                    print("after step", x["after"], "batch", n, "row", i)
                    for l in (x, y): print("   drafter", l["drafts"][i], "conf", [round(c, 5) for c in l["conf"][i]], "chosen", l["chosen"][i], "proposed", l["out"][i][:8])
print(json.dumps(dict(count, first_step=first), indent=1))
