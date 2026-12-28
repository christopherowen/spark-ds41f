#!/usr/bin/env python3
"""Rows with the same prompt length, answer so far and drafts before them must have the same two best logits.

    trace_same.py STEPS.jsonl [--show N] [--from STEP] [--to STEP]

A decode row is known by the prompt (its length and its last row's best tokens and logit), every token after it and its own
position. Rows known by the same key
are compared by their two best logits. Rows behind a refused draft are left out: the engine may skip their work. For each key with more than one value: the values, how often each came, and
for the rare ones the step, the rows in the batch, the row's place and the requests beside it.
"""
import argparse, collections, json

p = argparse.ArgumentParser()
p.add_argument("steps"); p.add_argument("--show", type=int, default=15)
p.add_argument("--from", dest="low", type=int, default=0); p.add_argument("--to", type=int, default=10**9)
a = p.parse_args()
history, start = {}, {}
seen = collections.defaultdict(lambda: collections.defaultdict(list))
rows = 0
for s in map(json.loads, open(a.steps)):
    if "step" not in s or "ids" not in s: continue
    for i, rid in enumerate(s["reqs"]):
        n = s["num_sampled"][i]
        got = s["sampled"][i][:n]
        if rid in history and a.low <= s["step"] <= a.to:
            ids = s["ids"][s["qsl"][i]:s["qsl"][i + 1]]
            pos = s["pos"][s["qsl"][i]:s["qsl"][i + 1]]
            c = s["cu"][i + 1] - s["cu"][i]
            if c == len(ids) and ids[0] == history[rid][-1]:
                text = history[rid][:-1]
                for j in range(min(c, n)):
                    text = text + [ids[j]]
                    r = s["cu"][i] + j
                    seen[start[rid], pos[j], hash(tuple(text))][tuple(s["val"][r]), tuple(s["top"][r])].append(
                        (s["step"], rid, len(s["ids"]), s["qsl"][i] + j, j, len(s["reqs"])))
                    rows += 1
        if n:
            if rid not in history: history[rid], start[rid] = [], (s["seq"][i], tuple(s["top"][s["cu"][i + 1] - 1]), round(s["val"][s["cu"][i + 1] - 1][0], 2))
            history[rid] = history[rid] + got
again = {k: v for k, v in seen.items() if sum(map(len, v.values())) > 1}
unlike = {k: v for k, v in again.items() if len(v) > 1}
print(json.dumps(dict(rows=rows, keys=len(seen), keys_seen_again=len(again), keys_with_different_logits=len(unlike))))
sizes = collections.Counter()
for shown, (key, values) in enumerate(sorted(unlike.items(), key=lambda kv: min(x[0] for v in kv[1].values() for x in v))):
    usual = max(values, key=lambda v: len(values[v]))
    for value, where in values.items():
        for w in where: sizes[w[2], "usual" if value == usual else "other"] += 1
    if shown < a.show:
        print("prompt", key[0], "position", key[1])
        for value, where in sorted(values.items(), key=lambda v: -len(v[1])):
            print("  ", len(where), "times", value, "(step, request, rows, place, draft place, requests)", where[:4])
print("rows in the batch, for those keys:", dict(sorted(sizes.items())))
