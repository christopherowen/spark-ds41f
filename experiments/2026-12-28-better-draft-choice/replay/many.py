"""Several requests at once: answers side by side in one step, with and without the rollback, at fixed cutoffs."""
from price3 import *
SV = np.cumprod(1/(1+np.exp(-(SL*FEAT+IC))), 1)
def many(streams, stay, cut, order, w, slots=5212):
    pool = new_pool(slots); jr = np.zeros((L, E, 4)); todo = list(order); act = []; t = np.zeros(5); full = 0
    while todo or act:
        while todo and len(act) < streams:
            i = todo.pop(0)
            for l, ids in PRE.get(i, []): prefill_layer(pool, l, ids)
            if f"prompt_{i}" in d: step(pool, d[f"prompt_{i}"].astype(np.int64), jr)
            act.append([i, 0])
        rows = []; keepmask = []
        for q in act:
            a = A[q[0]]; s = a["ix"][q[1]]; k = int((SV[s][:a["nd"][q[1]]] >= cut).sum()); good = min(k, a["acc"][q[1]]); rows.append((R[s][:, :good+1], R[s][:, good+1:k+1])); t[0] += 1+good; t[2] += k; t[3] += good; q[1] += 1+good
        ok = np.concatenate([x[0] for x in rows], 1); bad = np.concatenate([x[1] for x in rows], 1); r = np.ascontiguousarray(np.concatenate([ok, bad], 1))
        miss = step(pool, r, jr).sum(); t[1] += 1; t[4] += w[0]+w[1]*r.shape[1]+w[2]*miss
        if not stay: rollback(pool, r, jr, ok.shape[1])
        act = [q for q in act if q[1] < len(A[q[0]]["ix"])]
    return 1e3*t[0]/t[4]
def jm(x):
    streams, stay, cut, seed, slots = x; g = np.random.default_rng(seed); o = [i for i, a in enumerate(A) if a["name"] != "warm"]; g.shuffle(o); return x, many(streams, stay, cut, o, W, slots)
if __name__ == "__main__":
    J = [(n, st, c, z, sl) for n in (1, 2, 4, 8) for st in (False, True) for c in (.25, .3, .4, .5) for z in range(4) for sl in ((5212, 10240) if n in (1, 4) else (5212,))]
    with get_context("fork").Pool(10) as w: res = dict(w.map(jm, J, chunksize=1))
    for sl in (5212, 10240):
        for n in (1, 2, 4, 8):
            if (n, True, .3, 0, sl) not in res: continue
            ref = np.array([res[n, False, .4, z, sl] for z in range(4)]); print(f"{sl} slots, {n} at once: rollback at cutoff .4 = {ref.mean():.2f} tok/s;", "  ".join(f"{'stay' if st else 'now'} {c}: {100*(np.array([res[n,st,c,z,sl] for z in range(4)])/ref-1).mean():+.1f}%" for st in (False, True) for c in (.25, .3, .4, .5)), flush=True)
