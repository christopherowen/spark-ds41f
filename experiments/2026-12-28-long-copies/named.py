#!/usr/bin/env python3
"""named.py RUN_DIR: how well a step's experts can be named before the step starts, from a recorded boot.

"source": the routes that the prompt's rows had where the copy comes from. "token": the routes that the same token had the
last times it was seen, whatever the text. One request at a time only, because there the rows' positions are known. For
each kind of request and block of ten layers: the experts a step uses, how many are named, how many of the named are used,
and how many of the experts missing at the step are named. Needs numpy."""
import collections, sys
from pathlib import Path
import numpy as np
from steps import records
import json

run = Path(sys.argv[1])
groups = json.load(open(run / "client.json"))["groups"]
spans = [(min(q["t0"] for q in g["requests"]), max(q["last"] for q in g["requests"]) + 0.05, g["name"], len(g["requests"])) for g in groups]
L, KEEP = 40, 3
by_token = [collections.defaultdict(lambda: collections.deque(maxlen=KEEP)) for _ in range(L)]
tally = collections.defaultdict(lambda: np.zeros(8))
resident = [None] * L
at = 0
tokens = drafts = chosen = None  # after the last step: the request's tokens, the drafts, the copy's source
prompt = {}
views = {}
pending = {}  # the prompt's layers, until its tokens are known


def note(l, ids, toks):
    for t, r in zip(toks, ids):
        by_token[l][int(t)].append(r)


for r in records(run / "steps.pkl"):
    while at < len(spans) and r[1] > spans[at][1]:
        at += 1; tokens = None; prompt = {}; pending = {}
    if at == len(spans):
        break
    if r[1] < spans[at][0] or spans[at][3] != 1:
        continue
    name = spans[at][2]
    if r[0] == "source":
        _, _, slots, chosen, drafts, toks = r
        if tokens is None:  # the prompt has run: its rows are the first ones
            for l, ids in (pending or {}).items():
                ids = ids[: len(toks[0]) - 1]  # a short prompt's first step may be followed by one more
                rows = np.arange(len(toks[0]) - 1)[-len(ids):]
                prompt[l] = (rows[0], ids)
                note(l, ids, toks[0][rows])
            pending = {}
        tokens, drafts, chosen = toks[0], drafts[0], chosen[0]
    elif r[0] == "layer":
        _, _, view, kind, ids, missing = r
        l = views.setdefault(view, len(views)) % L
        if ids.ndim != 2:
            continue
        if tokens is None:
            pending[l] = ids if l not in pending else np.concatenate([pending[l], ids])
            continue
        ids = ids[: 1 + len(drafts)]  # without the padding
        live = np.flatnonzero(ids[:, 0] >= 0)
        row_tokens = np.concatenate([tokens[-1:], drafts])[: len(ids)]
        used = np.unique(ids[live])
        is_copy = len(ids) > 8
        named = {}
        if chosen[1] > 0 and l in prompt:
            first, table = prompt[l]
            rows = chosen[0] - 1 + np.arange(len(ids)) - first
            rows = rows[(rows >= 0) & (rows < len(table))]
            named["source"] = np.unique(table[rows])
        told = [x for t in row_tokens for x in by_token[l][int(t)]]
        named["token"] = np.unique(np.concatenate(told)) if told else np.empty(0, int)
        for how, who in named.items():
            who = who[who >= 0]
            hit = np.isin(used, who).sum()
            k = (name + (" copying" if is_copy else ""), how, l // 10)
            tally[k] += (1, len(used), len(who), hit, len(missing), np.isin(missing, who).sum(), len(ids), 0)
        note(l, ids[live], row_tokens[live])
print(f"{'request':22s} {'from':7s} layers  steps  rows  used  named  used of named  named of used  missing  named of missing")
for k in sorted(tally):
    n, used, named, hit, miss, found, rows, _ = tally[k]
    print(f"{k[0]:22s} {k[1]:7s} {k[2] * 10:2d}-{k[2] * 10 + 9:2d} {n / 10:6.0f} {rows / n:5.1f} {used / n:5.1f} {named / n:6.1f} {hit / max(1, named):13.0%} {hit / used:14.0%} {miss / n:8.2f} {found / max(1, miss):17.0%}")
