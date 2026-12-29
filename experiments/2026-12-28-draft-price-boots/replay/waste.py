"""Share of loaded experts that leave memory without having been used again, by the kind of row that asked for them (no rollback)."""
from price3 import *
for stay in (False, True):
    n = dict(rejected=[0, 0], accepted=[0, 0])
    for off in (0, 3):
        pool = new_pool(5212); jr = np.zeros((L, E, 4)); e = Lost(phi=.3, shrink=.75); live = {}
        for i, a in enumerate(A):
            for l, ids in PRE.get(i, []): prefill_layer(pool, l, ids)
            if f"prompt_{i}" in d: step(pool, d[f"prompt_{i}"].astype(np.int64), jr)
            e.answer(i); p = min(off, len(a["ix"])-1); last = None
            while p < len(a["ix"]):
                s = a["ix"][p]; nd = a["nd"][p]
                if last and not stay: rollback(pool, last[0], jr, last[1])
                k = e.choose(pool, i, p, s, nd); r = np.ascontiguousarray(R[s][:, :k+1]); good = min(k, a["acc"][p]); pre = pool[0].copy(); miss = step(pool, r, jr).sum(); post = pool[0]
                for l in range(L):
                    ok = set(r[l, :good+1].ravel().tolist())
                    for x in set(r[l].ravel().tolist())-{-1}:
                        if pre[l, x] >= 0: live.pop((l, x), None)     # used again
                        else: kind = "accepted" if x in ok else "rejected"; live[l, x] = kind; n[kind][0] += 1
                for (l, x), kind in list(live.items()):
                    if post[l, x] < 0: n[kind][1] += 1; del live[l, x]
                e.result(k, good, miss, W[0]+W[1]*(k+1)+W[2]*miss); last = (r, good+1); p += 1+good
    print("stay" if stay else "now ", {k: (v[0], "gone unused", round(v[1]/v[0], 3)) for k, v in n.items()})
