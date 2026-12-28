"""8 requests on one Spark: all in every step, or in groups that take turns for some steps each. Same rows otherwise."""
from many import *
from real import RealP
def turns(streams, group, steps_each, z, slots, w=W):
    g = np.random.default_rng(z); todo = [i for i, a in enumerate(A) if a["name"] != "warm"]; g.shuffle(todo); todo = todo*2
    pool = new_pool(slots); jr = np.zeros((L, E, 4)); act = []; t = np.zeros(5); P = {}; fresh = np.zeros((L, E), bool); un, ev = 40., 100.; n_ = 0; P = RealP()
    while todo or act:
        while todo and len(act) < streams:
            i = todo.pop(0)
            for l, ids in PRE.get(i, []): prefill_layer(pool, l, ids)
            if f"prompt_{i}" in d: step(pool, d[f"prompt_{i}"].astype(np.int64), jr)
            fresh &= pool[0] >= 0; act.append([i, 0, len(act)])
        if not todo and len(act) < streams: break  # full load only
        k_ = (n_//steps_each) % max(1, -(-len(act)//group)); now = act[k_*group:(k_+1)*group]; n_ += 1; n = len(now)
        sv = [SV[A[q[0]]["ix"][q[1]]][:A[q[0]]["nd"][q[1]]] for q in now]; allv = np.sort(np.concatenate(sv))[::-1]; pr = P.price(n)
        use = np.max((n+np.concatenate([[0], np.cumsum(allv)]))/(1+pr*(n+np.arange(len(allv)+1)))); cut = use*pr; rows = []
        for q, v in zip(now, sv):
            a = A[q[0]]; s = a["ix"][q[1]]; k = int((v >= cut).sum()); good = min(k, a["acc"][q[1]]); rows.append(R[s][:, :k+1]); t[0] += 1+good; q[1] += 1+good
        r = np.ascontiguousarray(np.concatenate(rows, 1)); pre = (pool[0] >= 0).copy(); miss = step(pool, r, jr).sum(); post = pool[0] >= 0; ms = w[0]+w[1]*r.shape[1]+w[2]*miss; t[1] += 1; t[4] += ms; t[2] += miss
        used = np.zeros((L, E), bool)
        for l in range(L): used[l, r[l].ravel()] = True
        fresh &= ~used; gone = pre & ~post; un = .98*un+(gone & fresh).sum(); ev = .98*ev+miss; fresh &= post; fresh |= post & ~pre; P.share = min(1., un/max(ev, 1.)); P.add(n, ms, r.shape[1], miss)
        act = [q for q in act if q[1] < len(A[q[0]]["ix"])]
    return 1e3*t[0]/t[4], t[2]/t[0]
def jt(x): return x, turns(*x)
if __name__ == "__main__":
    J = [(s, g, k, z, sl) for sl in (5212, 10240) for s, g, k in ((1, 1, 1), (2, 2, 1), (4, 4, 1), (4, 2, 1), (4, 2, 16), (4, 1, 16), (8, 8, 1), (8, 4, 1), (8, 4, 8), (8, 4, 32), (8, 4, 64), (8, 2, 32), (8, 1, 32)) for z in range(4)]
    with get_context("fork").Pool(10) as w: res = dict(w.map(jt, J, chunksize=1))
    for x in dict.fromkeys((j[4],)+j[:3] for j in J): v = np.array([res[x[1:]+(z, x[0])] for z in range(4)]).mean(0); print(f"{x[0]} slots, {x[1]} requests, {x[2]} a step, turns of {x[3]} steps: {v[0]:.2f} tok/s, {v[1]:.1f} experts read a token", flush=True)
