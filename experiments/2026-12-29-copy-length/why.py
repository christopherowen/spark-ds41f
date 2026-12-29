#!/usr/bin/env python3
"""why.py RUNS_DIR BOOT...: from each boot's client.json and steps.pkl, group by group, where its time went. Needs numpy.

  rows, tokens     of a step; ms: the time from one step's first layer to the next one's
  missing          experts a step that were not in memory, and how they had been lost: evicted while a copying group ran, while this group
                   ran, or in another group, or never held since the start
  by copies        slots at the group's first step whose expert was last used by a copying group
  unexplained      ms a step beyond a + b rows + c missing + d layers that miss anything, fitted to the decode steps of all boots together"""
import json, pickle, sys
import numpy as np

L, E = 40, 384
runs, boots = sys.argv[1], sys.argv[2:]
bits = lambda x: np.unpackbits(x)[: L * E].reshape(L, E).astype(bool)


def records(path):
    with open(path, "rb") as f:
        while True:
            try:
                yield pickle.load(f)
            except (EOFError, pickle.UnpicklingError):
                return


def load(boot):
    groups = json.load(open(f"{runs}/{boot}/client.json"))["groups"]
    steps, plans = [], []
    for r in records(f"{runs}/{boot}/steps.pkl"):
        (steps if r[0] == "step" else plans).append(r[1:])
    out, before, lost, used_by = [], None, np.full((L, E), -2), np.full((L, E), -1)  # lost: the group that evicted it, -2 never held
    copying = [g["name"].startswith(("copy", "edit")) for g in groups]
    for i, (t, _, rows, prompt, used, held) in enumerate(steps):
        g = next((k for k, q in enumerate(groups) if q["t0"] <= t <= q["last"] + 0.02), None)
        used, held = bits(used), bits(held)
        if before is not None:
            lost[before & ~held] = -1 if g is None else g
        if g is not None:
            miss = used & ~held
            why = lost[miss]
            decode = not prompt and t >= groups[g]["first"] - 0.001
            copy = np.isin(why, [k for k, c in enumerate(copying) if c]) if len(why) else np.zeros(0, bool)
            out.append(dict(g=g, t=t, rows=rows, decode=decode, miss=int(miss.sum()), layers=int(miss.any(1).sum()), here=int((why == g).sum()),
                            copy=int((copy & (why != g)).sum()), never=int((why == -2).sum()), next=steps[i + 1][0] if i + 1 < len(steps) else None,
                            old=int((held & np.isin(used_by, [k for k, c in enumerate(copying) if c])).sum())))
            used_by[used] = g
        # what a step reads is held after it, unless the next record shows it gone
        before = held | used
    return groups, out, plans


data = {b: load(b) for b in boots}
rows = [(1, s["rows"], s["miss"], s["layers"], 1000 * (s["next"] - s["t"])) for g, st, _ in data.values() for s in st
        if s["decode"] and s["next"] and s["next"] <= g[s["g"]]["last"] and s["next"] - s["t"] < 3]
x = np.array(rows, float)
fit = np.linalg.lstsq(x[:, :4], x[:, 4], rcond=None)[0]
print(f"a decode step: {fit[0]:.1f} ms + {fit[1]:.2f} a row + {fit[2]:.2f} a missing expert + {fit[3]:.2f} a layer that misses any ({len(x)} steps)")
print(f"{'group':18s}{'boot':12s} steps   rows tokens     ms missing | lost while copying, here, elsewhere, never held | by copies | offered admitted cutoff | unexplained ms")
names = list(dict.fromkeys(g["name"] for groups, _, _ in data.values() for g in groups if g["name"] != "warm"))
for name in names:
    for b, (groups, steps, plans) in data.items():
        mine = [k for k, g in enumerate(groups) if g["name"] == name]
        s = [q for q in steps if q["g"] in mine and q["decode"] or (q["g"] in mine and name == "copy-four" and q["rows"] <= 128)]
        s = [q for q in s if q["next"] and q["next"] <= groups[q["g"]]["last"]]
        if not s:
            continue
        m = lambda k: np.mean([q[k] for q in s])
        ms = np.array([1000 * (q["next"] - q["t"]) for q in s])
        left = ms - np.array([(1, q["rows"], q["miss"], q["layers"]) for q in s]) @ fit
        tokens = sum(r["out"] - 1 for k in mine for r in groups[k]["requests"])
        p = [q for q in plans if any(groups[k]["first"] <= q[0] <= groups[k]["last"] for k in mine)]
        first = [next(q["old"] for q in steps if q["g"] == k) for k in mine]
        print(f"{name:18s}{b:12s}{len(s):6d}{m('rows'):7.1f}{tokens / len(s):7.2f}{ms.mean():7.1f}{m('miss'):8.1f} | {m('copy'):8.1f}{m('here'):8.1f}"
              f"{m('miss') - m('copy') - m('here') - m('never'):8.1f}{m('never'):8.1f} | {np.mean(first):8.0f} | "
              + (f"{np.mean([q[3].sum() for q in p]):7.1f}{np.mean([q[4] for q in p]):9.1f}{np.mean([q[5] for q in p]):7.2f}" if p else " " * 23) + f" | {left.mean():8.1f}")
