"""usage: packed_visits.py VISITS.npz    Packed experts by measured times of a layer's visit (4 rows, layer 20, plain and packed file, nothing read ahead) and by the missing experts that each layer of a recorded boot had. visits.py makes the file.
Beyond 12 missing experts nothing was measured: there a plain visit is taken to grow by 1.42 ms an expert, and a packed one to take 6% less."""
import sys
import numpy as np
v = np.load(sys.argv[1]); M, name, live, t, at = v["miss"], v["name"], v["live"], v["t"], v["group"]; dt = np.append(np.diff(t), 0) * 1e3
ok = v["after"] & np.append(at[1:] == at[:-1], False) & v["decode"] & (v["n"] >= 40)
known = np.array([0, 1, 2, 3, 5, 8, 12]); plain = np.array([1.719, 2.338, 3.048, 4.427, 7.236, 11.631, 17.106]); packed = {"first file": np.array([1.717, 2.644, 3.318, 4.149, 6.776, 10.994, 16.059]), "second file": np.array([1.717, 2.618, 3.208, 4.149, 6.776, 10.994, 16.059])}
m = np.arange(385); P = np.where(m <= 12, np.interp(m, known, plain), 17.106 + 1.42 * (m - 12)); D = {k: np.where(m <= 12, np.interp(m, known, q - plain), -.06 * P) for k, q in packed.items()}
for k in D: D[k][0] = 0
B = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 8), (9, 12), (13, 384)]; groups = [n for n in ("one-prose", "one-code", "copy1", "four-prose", "four-code", "eight") if (ok & (name == n)).sum() > 10]
print("layers of a step by their missing experts: " + " | ".join(f"{a if a == b else f'{a} to {b}' if b < 384 else f'{a} and more'}" for a, b in B))
for n in groups: x = M[ok & (name == n)]; print(f"{n:11s} {len(x):4d} steps, {live[ok & (name == n)].mean():4.1f} rows, {dt[ok & (name == n)].mean():5.1f} ms, {x.sum(1).mean():5.1f} missing: " + " | ".join(f"{((x >= a) & (x <= b)).sum(1).mean():4.1f}" for a, b in B))
for f, d in D.items():
    print(f"\n{f}: ms a step against plain, and % more tokens a second")
    for n in groups:
        p = ok & (name == n); x, T = M[p], dt[p].mean(); g = lambda y: f"{y:+6.2f} ms {100 * (T / (T + y) - 1):+5.2f}%"; s = lambda w: w[x].sum(1).mean(); always = s(d); chosen = s(np.where(m >= 3, d, 0)); far = s(np.where(m > 12, d, 0)); by = np.where(m >= 3, d, 0)[x].mean(0); order = np.argsort(-(x >= 3).mean(0))
        print(f"{n:11s} all packed {g(always)} | packed from 3 missing {g(chosen)} (of it beyond 12: {far:+.2f} ms) | no loss at 1 and 2: {g(s(np.minimum(d, 0)))} | the 10, 20, 30 layers with most visits of 3 and more: " + ", ".join(f"{100 * (T / (T + by[order[:k]].sum()) - 1):+.2f}%" for k in (10, 20, 30)))
print("\nvisits with 3 and more missing experts, %, by layer: first line one-prose, then the other groups")
for n in groups: x = M[ok & (name == n)]; print(f"{n:11s} " + " ".join(f"{100 * w:3.0f}" for w in (x >= 3).mean(0)))
