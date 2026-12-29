"""One request, all recorded answers: a fixed price of a row, and the share of last checked drafts that are right. last.py PRICE FIXED ROW MISS LAYER"""
import sys
import engine as E
import numpy as np
price, fixed, row, missms, layer = map(float, sys.argv[1:6])
A = E.A; out = []
def go(make, slots=5380):
    pool = E.new_pool(slots); jr = np.zeros((E.L, E.E, 4)); e = make(); res = {}
    for i, a in enumerate(A):
        for l, ids in E.PRE.get(i, []): E.prefill_layer(pool, l, ids)
        if f"prompt_{i}" in E.d: E.step(pool, E.d[f"prompt_{i}"].astype(np.int64), jr)
        e.answer(i); p = 0; t = np.zeros(9)
        while p < len(a["ix"]):
            s = a["ix"][p]; nd = a["nd"][p]
            k = e.choose(pool, i, p, s, nd); r = np.ascontiguousarray(E.R[s][:, :k+1]); m = E.step(pool, r, jr); miss = m.sum()
            good = min(k, a["acc"][p]); ms = fixed + row*(k+1) + missms*miss + layer*(m == 0).sum()
            e.result(k, good, miss, ms); t += (1+good, 1, k, good, miss, ms, k > 0, k > 0 and good == k, (m == 0).sum()); p += 1+good
        res[i] = t
    return res
res = go(lambda: E.Engine(price="fitted" if price == 0 else (lambda s: price)))
for kind in ("prose", "code"):
    t = sum(v for i, v in res.items() if A[i]["name"] == kind and i not in (26, 27)); n = t[1]
    rate = lambda miss: 1e3*t[0]/(fixed*n + row*(t[1]+t[2]) + missms*miss*t[4] + layer*t[8])
    print(f"price {price or 'fit':<5} {kind:5s} rows {1+t[2]/n:.2f} tokens {t[0]/n:.3f} missing {t[4]/n:.1f} ({t[4]/(t[1]+t[2]):.1f} a row) last right {t[7]/t[6]:.3f} (drafts in {t[6]/n:.2f}) tok/s at 1 / 0.8 / 0.6 of the reads {rate(1):.2f} {rate(.8):.2f} {rate(.6):.2f}", flush=True)
