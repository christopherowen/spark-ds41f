#!/usr/bin/env python3
"""Find the step where two requests with the same tokens part.

    trace_split.py RANK0.jsonl RANK1.jsonl... [--length 67] [--show N]

Every row is keyed by its request's token history (what the trace saw, from the last prompt tokens on) and its position. Two
rows with one key must have the same best token and nearly the same logit. Prints each key with more than one best token.
"""
import argparse, collections, json

p = argparse.ArgumentParser()
p.add_argument("ranks", nargs="+"); p.add_argument("--length", type=int); p.add_argument("--show", type=int, default=10)
a = p.parse_args()
steps = [list(x) for x in zip(*[[l for l in map(json.loads, open(f)) if "step" in l] for f in a.ranks])]
seen, req = collections.defaultdict(list), {}
for lines in steps:
    s = lines[0]
    if "ids" not in s: continue
    best = [max((v, t) for l in lines for v, t in zip(l["val"][r], l["top"][r])) for r in range(len(s["top"]))]
    for i, rid in enumerate(s["reqs"]):
        q0, q1, c0, c1 = s["qsl"][i], s["qsl"][i + 1], s["cu"][i], s["cu"][i + 1]
        ids, pos = s["ids"][q0:q1], s["pos"][q0:q1]
        r = req.setdefault(rid, dict(tokens={}, out=[], steps=0))
        r["steps"] += 1
        # What the step computes for real: the rows up to the last one it accepts.
        for t, at in zip(ids, pos): r["tokens"][at] = t
        n = s["num_sampled"][i]
        if n == 0: continue
        if not r["out"]: r["start"] = pos[-1] + 1
        used = n if c1 - c0 > 1 else 1
        for j in range(min(used, c1 - c0)):
            at = s["pos"][s["logits_indices"][c0 + j]]
            tail = tuple(r["tokens"].get(k) for k in range(max(0, at - 7), at + 1))
            seen[(r["start"], at, tuple(r["out"]) + tuple(s["sampled"][i][:j]), tail)].append(
                dict(req=rid, step=s["step"], row=j, best=best[c0 + j], batch=len(s["reqs"]), drafts=s["spec"][i], steps=s["steps"], rows=s["rows"], cut=s["cut"][i] if s["cut"] else None))
        r["out"] += s["sampled"][i][:n]
shown = 0
for key, rows in seen.items():
    tops = collections.Counter(r["best"][1] for r in rows)
    if len(tops) < 2 or (a.length and key[0] != a.length): continue
    shown += 1
    if shown > a.show: continue
    print("start", key[0], "position", key[1], "tail", key[3], "answers so far", len(key[2]), dict(tops))
    for r in rows: print("   ", r["req"][-8:], "step", r["step"], "row", r["row"], "best", r["best"], "batch", r["batch"], "spec", r["drafts"], r["steps"], "rows", r["rows"], "cut", r["cut"])
print(json.dumps(dict(keys=len(seen), split=shown, requests=len(req))))

# For every request with a departing row: where its values first leave the usual ones, and the steps around it.
usual = {k: collections.Counter(r["best"] for r in rows).most_common(1)[0] for k, rows in seen.items()}
where = collections.defaultdict(list)
for key, rows in seen.items():
    if len(rows) > 1:
        for r in rows: where[r["req"]].append((r["step"], r["row"], key[1], key[3][-1], r["best"], usual[key][0], r["best"] != usual[key][0], len(rows), r["batch"], r["drafts"], r["cut"]))
bad = {k: sorted(v) for k, v in where.items() if any(x[6] for x in v)}
print(len(bad), "requests with a value unlike the usual one, of", len(where), "compared")
for rid, rows in list(bad.items())[: a.show]:
    first = next(i for i, x in enumerate(rows) if x[6])
    print(rid[-8:], "start", req[rid]["start"], "rows compared", len(rows), "unlike", sum(x[6] for x in rows))
    for x in rows[max(0, first - 3): first + 6]:
        print("   step %d row %d position %d input %s best %s usual %s %s (%d alike) batch %d spec %d cut %s" % (*x[:6], "<--" if x[6] else "", *x[7:]))
