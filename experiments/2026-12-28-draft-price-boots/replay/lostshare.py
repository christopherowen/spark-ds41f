"""Of the experts read for a step's rejected drafts alone (and for its accepted rows): share used again within n steps, and still in memory then."""
from price3 import *
H = (1, 2, 4, 8, 16, 32, 64, 128); tot = dict(rejected=0, accepted=0); hit = {k: np.zeros(len(H)) for k in tot}; gone = {k: np.zeros(len(H)) for k in tot}
for off in (0, 3):
    pool = new_pool(5212); jr = np.zeros((L, E, 4)); e = Lost(phi=.3, shrink=.75)
    for i, a in enumerate(A):
        for l, ids in PRE.get(i, []): prefill_layer(pool, l, ids)
        if f"prompt_{i}" in d: step(pool, d[f"prompt_{i}"].astype(np.int64), jr)
        e.answer(i); p = min(off, len(a["ix"])-1); last = None; pend = {}; t = 0
        while p < len(a["ix"]):
            s = a["ix"][p]; nd = a["nd"][p]
            pass
            k = e.choose(pool, i, p, s, nd); r = np.ascontiguousarray(R[s][:, :k+1]); good = min(k, a["acc"][p]); sets = [set(r[l].ravel().tolist())-{-1} for l in range(L)]
            for l in range(L):
                for x in sets[l]:
                    q = pend.pop((l, x), None)
                    if q:
                        b = [t-q[0] <= h for h in H]; hit[q[1]] += b
                        if pool[0][l, x] < 0: gone[q[1]] += b
            pend = {q: v for q, v in pend.items() if t-v[0] < H[-1]}
            for l in range(L):
                ok = set(r[l, :good+1].ravel().tolist())
                for x in sets[l]:
                    if pool[0][l, x] < 0: kind = "accepted" if x in ok else "rejected"; pend[l, x] = (t, kind); tot[kind] += 1
            miss = step(pool, r, jr).sum(); e.result(k, good, miss, W[0]+W[1]*(k+1)+W[2]*miss); last = (r, good+1); p += 1+good; t += 1
for k in tot: print(k, tot[k], "used again within", H, "steps", np.round(hit[k]/tot[k], 3), " of which read again", np.round(gone[k]/np.maximum(1, hit[k]), 3))
