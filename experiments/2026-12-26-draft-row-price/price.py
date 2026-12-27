"""What a verification row costs, from the engine log of the boot with random drafts.
usage: price.py LOG"""
import re, sys
from statistics import mean, median
P = re.compile(r"\[price\] t=([\d.]+) reqs=(\d+) base=(\d+) drafts=(\d+) budget=(\d+) natural=(\d+) cutoff=([\d.]+) natural_cutoff=([\d.]+) price=([\d.]+) expected=([\d.]+)")
S = re.compile(r"\[step\] t=([\d.]+) rows=(\d+) live=(\d+) misses=(-?\d+) guesses=(-?\d+) guess_hits=(-?\d+) MiB=(-?\d+)")
steps, cur = [], None
for line in open(sys.argv[1], errors="replace"):
    if m := P.search(line): cur = [float(x) for x in m.groups()]
    elif (m := S.search(line)) and cur: steps.append((cur, [float(x) for x in m.groups()])); cur = None
print("joined steps", len(steps))
def solve(A, b):
    n = len(b); M = [r[:] + [b[i]] for i, r in enumerate(A)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i])); M[i], M[p] = M[p], M[i]
        for r in range(n):
            if r != i:
                f = M[r][i] / M[i][i]; M[r] = [x - f * y for x, y in zip(M[r], M[i])]
    return [M[i][n] / M[i][i] for i in range(n)]
def fit(y, X, names):
    rows = list(range(len(y))); k = len(X[0])
    for _ in range(3):
        A = [[sum(X[i][a] * X[i][b] for i in rows) for b in range(k)] for a in range(k)]
        b = solve(A, [sum(X[i][a] * y[i] for i in rows) for a in range(k)])
        res = [y[i] - sum(u * v for u, v in zip(X[i], b)) for i in range(len(y))]
        s2 = sum(res[i] ** 2 for i in rows) / (len(rows) - k)
        used, rows = rows, [i for i in range(len(y)) if res[i] ** 2 < 16 * s2]
    se = [(solve(A, [float(j == i) for j in range(k)])[i] * s2) ** 0.5 for i in range(k)]
    return b, "  ".join(f"{n} {x:.2f}±{e:.2f}" for n, x, e in zip(names, b, se)) + f"  (n={len(used)})"
for reqs in (1, 2, 3, 4):
    d = []
    for i in range(1, len(steps) - 1):
        (pp, sp), (p, s), (pn, sn) = steps[i - 1 : i + 2]
        if not (p[1] == pn[1] == pp[1] == reqs and p[2] == reqs and pn[2] == reqs and pp[2] == reqs): continue
        dt, mib = (sn[0] - s[0]) * 1e3, sn[6] - s[6]
        if 5 < dt < 1500 and mib >= 0: d.append(dict(live=s[2], rows=s[1], prev=sp[2], ms=dt, mib=mib, miss=sn[3] - s[3], price=p[8], cut=p[7], natural=p[5]))
    if len(d) < 60: continue
    print(f"\n== {reqs} streams: {len(d)} steps, mean {mean(x['ms'] for x in d):.0f} ms, {mean(x['mib'] for x in d):.0f} MiB, live rows {mean(x['live'] for x in d):.1f}, engine's price {median(x['price'] for x in d):.3f}, its cutoff {median(x['cut'] for x in d):.3f}")
    X = [[1.0, x["live"], x["prev"]] for x in d]
    for k in ("ms", "mib", "miss"):
        b, text = fit([x[k] for x in d], X, ("fixed", "per live row", "per live row of the step before"))
        print(f"  {k:5s}{text}   relative price {b[1]/b[0]:.3f}, with the after-effect {(b[1]+b[2])/b[0]:.3f}")
    for lo, hi in ((1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 9), (9, 12), (12, 17), (17, 25)):
        k = [x for x in d if lo <= x["live"] < hi]
        if len(k) > 8: print(f"    live {lo:>2}..{hi-1:<2} n {len(k):4d}  ms {mean(x['ms'] for x in k):6.1f}  MiB {mean(x['mib'] for x in k):6.0f}  misses {mean(x['miss'] for x in k):5.1f}")
