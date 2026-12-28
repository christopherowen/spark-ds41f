#!/usr/bin/env python3
"""Check a step trace (trace.patch) for the pull request's condition and for wrong commits.

    trace_report.py RANK0.jsonl [RANK1.jsonl] [--show N]

Per request and step: non-draft rows against the bonus row, the two offset ranges, whether the committed tokens are
the ones the rows' own best logits give, and whether each step's rows continue the tokens committed before it.
"""
import argparse, collections, json

p = argparse.ArgumentParser()
p.add_argument("ranks", nargs="+"); p.add_argument("--show", type=int, default=12)
a = p.parse_args()
ranks = [[l for l in map(json.loads, open(f)) if "step" in l] for f in a.ranks]
count, shown, history, first_pos = collections.Counter(), collections.Counter(), {}, {}


def show(kind, *what):
    count[kind] += 1
    if shown[kind] < a.show:
        shown[kind] += 1
        print(kind, *what)


for lines in zip(*ranks):
    s = lines[0]
    if any(l["step"] != s["step"] for l in lines):
        raise SystemExit("ranks are not at the same step")
    for key in ("reqs", "sched", "spec", "qsl", "cu", "cut", "num_sampled", "ids", "dead"):
        if any(l.get(key) != s.get(key) for l in lines):
            show("ranks differ", s["step"], key, [l.get(key) for l in lines])
    # The best token of each row over the ranks' vocabulary shards.
    best = [max(zip([l["val"][r][0] for l in lines], [l["top"][r][0] for l in lines]), key=lambda x: x[0])[1] for r in range(len(s["top"]))]
    count["steps"] += 1
    for i, rid in enumerate(s["reqs"]):
        drafts = s["spec"][i] - s["zero"][i]
        non_draft = s["sched"][i] - drafts
        q, c = s["qsl"][i + 1] - s["qsl"][i], s["cu"][i + 1] - s["cu"][i]
        count["request steps"] += 1
        count[f"non_draft {min(non_draft, 3)}{'+' if non_draft > 2 else ''}"] += 1
        if non_draft < 1: show("NON_DRAFT 0", s["step"], rid, s["sched"], s["spec"], s["zero"])
        if q < c: show("CU RANGE > QSL RANGE", s["step"], rid, s["qsl"], s["cu"])
        if s["logits_indices"][s["cu"][i]:s["cu"][i + 1]] != list(range(s["qsl"][i + 1] - c, s["qsl"][i + 1])):
            show("logits rows misplaced", s["step"], rid, s["logits_indices"], s["qsl"], s["cu"])
        n = s["num_sampled"][i]
        got = s["sampled"][i][:n]
        if n == 0: continue
        if "ids" in s:
            ids, pos = s["ids"][s["qsl"][i]:s["qsl"][i + 1]], s["pos"][s["qsl"][i]:s["qsl"][i + 1]]
            rows = best[s["cu"][i]:s["cu"][i + 1]]
            given = ids[len(ids) - (c - 1):] if c > 1 else []
            want = []
            for j, b in enumerate(rows):
                want.append(b)
                if j >= len(given) or given[j] != b: break
            cut = s["cut"][i] if s["cut"] else 10**9
            want = want[: cut + 1]
            sink = s.get("sink", [[0]] * (i + 1))[i]
            if got != want:
                show("COMMIT differs from the rows", s["step"], rid, "got", got, "rows give", want, "ids", ids, "cut", cut, "sink", sink)
            done = history.get(rid)
            if done is not None and non_draft == 1:
                if ids[0] != done[-1]: show("FIRST ROW is not the last token", s["step"], rid, ids[0], done[-3:])
                if pos[0] != first_pos[rid] + len(done) - 1: show("POSITION is off", s["step"], rid, pos[0], first_pos[rid] + len(done) - 1)
        if rid not in history: history[rid], first_pos[rid] = [], s["seq"][i]
        history[rid] += got
print(json.dumps(count, indent=1))
