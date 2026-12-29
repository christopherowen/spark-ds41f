"""usage: visits.py steps.pkl client.json OUT.npz    Every decode step of a recorded boot: when it began, its rows (graph, live), the experts that each of its 40 layers did not have in memory, and its question group."""
import json, pickle, sys, collections
import numpy as np
G = json.load(open(sys.argv[2]))["groups"]; begin = [min(r["t0"] for r in g["requests"]) for g in G]; finish = [max(r["last"] for r in g["requests"]) for g in G]; first = [max(r["first"] for r in g["requests"]) for g in G]
S = []; cur = None; kinds = collections.Counter()
with open(sys.argv[1], "rb") as f:
    while True:
        try: x = pickle.load(f)
        except (EOFError, pickle.UnpicklingError): break
        if x[0] != "layer": continue
        _, t, l, kind, ids, missing = x
        if l == 0:
            if cur: S.append(cur)
            cur = dict(t=t, kind=kind, rows=0 if ids.ndim == 1 else len(ids), live=0 if ids.ndim == 1 else int((ids[:, 0] >= 0).sum()), miss=np.zeros(40, int), used=np.zeros(40, int), n=0); kinds[kind, ids.ndim] += 1
        if cur is None or l >= 40: continue
        cur["miss"][l] = len(missing); cur["used"][l] = len(np.unique(ids[ids >= 0])); cur["n"] += 1; cur["end"] = t
if cur: S.append(cur)
print(kinds, len(S), collections.Counter(s["n"] for s in S).most_common(5))

import bisect
t = np.array([s["t"] for s in S]); at = np.array([bisect.bisect_right(begin, x)-1 for x in t]); name = np.array([G[i]["name"] if i >= 0 and t[k] <= finish[i] else "-" for k, i in enumerate(at)]); after = np.array([i >= 0 and t[k] > first[i] for k, i in enumerate(at)])
np.savez(sys.argv[3], t=t, name=name, after=after, group=at, rows=[s["rows"] for s in S], live=[s["live"] for s in S], miss=[s["miss"] for s in S], used=[s["used"] for s in S], n=[s["n"] for s in S], decode=[s["kind"] == "decode" and s["rows"] > 0 for s in S])
M = np.array([s["miss"] for s in S]); live = np.array([s["live"] for s in S]); rows = np.array([s["rows"] for s in S]); dt = np.append(np.diff(t), 0)*1e3; ok = after & np.append(at[1:] == at[:-1], False) & np.array([s["n"] >= 40 and s["kind"] == "decode" and s["rows"] > 0 for s in S])
B = [(0,0),(1,1),(2,2),(3,3),(4,4),(5,5),(6,8),(9,12),(13,20),(21,384)]
for n in dict.fromkeys(name):
    p = ok & (name == n)
    if p.sum() < 10: continue
    m = M[p]; print(f"{n:10s} {p.sum():5d} steps {dt[p].mean():6.1f} ms, rows {rows[p].mean():.1f} live {live[p].mean():.1f}, missing {m.sum(1).mean():.1f} | layers of a step by missing experts: " + " | ".join(f"{a if a == b else f'{a}-{b}' if b < 384 else f'{a}+'}: {((m >= a) & (m <= b)).sum(1).mean():.1f}" for a, b in B))
    A = np.stack([np.ones(p.sum()), live[p], m.sum(1)], 1); c, *_ = np.linalg.lstsq(A, dt[p], rcond=None); print("            ms of a step = %.1f + %.2f a live row + %.2f a missing expert" % tuple(c))
