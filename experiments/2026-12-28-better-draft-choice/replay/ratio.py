"""Share of reads that leave memory unused, for the reads only drafts brought (right or wrong) and only wrong drafts, against all reads; 1 to 8 requests."""
from many import *
def lost(x):
    streams, cut, seed, slots = x; g = np.random.default_rng(seed); todo = [i for i, a in enumerate(A) if a["name"] != "warm"]; g.shuffle(todo)
    pool = new_pool(slots); jr = np.zeros((L, E, 4)); act = []; kind = np.zeros((L, E), np.int8); got = np.zeros(4); gone = np.zeros(4)
    while todo or act:
        while todo and len(act) < streams:
            i = todo.pop(0)
            for l, ids in PRE.get(i, []): prefill_layer(pool, l, ids)
            if f"prompt_{i}" in d: step(pool, d[f"prompt_{i}"].astype(np.int64), jr)
            kind[pool[0] < 0] = 0; act.append([i, 0])
        first, right, wrong = [], [], []
        for q in act:
            a = A[q[0]]; s = a["ix"][q[1]]; k = int((SV[s][:a["nd"][q[1]]] >= cut).sum()); good = min(k, a["acc"][q[1]]); first.append(R[s][:, :1]); right.append(R[s][:, 1:good+1]); wrong.append(R[s][:, good+1:k+1]); q[1] += 1+good
        parts = [np.concatenate(p, 1) for p in (first, right, wrong)]; r = np.ascontiguousarray(np.concatenate(parts, 1)); pre = (pool[0] >= 0).copy(); step(pool, r, jr); post = pool[0] >= 0; used = np.zeros((L, E), np.int8)
        for c, p in ((3, parts[2]), (2, parts[1]), (1, parts[0])):
            for l in range(L): used[l, p[l].ravel()] = c
        kind[used > 0] = 0; out = pre & ~post
        for c in (1, 2, 3): gone[c] += (out & (kind == c)).sum()
        kind[out] = 0; new = post & ~pre
        kind[new] = used[new]
        for c in (1, 2, 3): got[c] += (new & (used == c)).sum()
        act = [q for q in act if q[1] < len(A[q[0]]["ix"])]
    s = gone/np.maximum(got, 1); return x, s[1], s[2], s[3], gone[1:].sum()/got[1:].sum(), got[1:]/got[1:].sum()
if __name__ == "__main__":
    J = [(n, c, z, sl) for sl in (5212, 10240) for n, c in ((1, .3), (2, .5), (4, .67), (8, .78)) for z in range(3)]
    with get_context("fork").Pool(10) as w: res = w.map(lost, J, chunksize=1)
    for sl in (5212, 10240):
        for n in (1, 2, 4, 8):
            v = [r for r in res if r[0][0] == n and r[0][3] == sl]; m = [np.mean([r[k] for r in v]) for k in (1, 2, 3, 4)]; print(f"{sl} slots, {n} at once: first rows {m[0]:.2f} right drafts {m[1]:.2f} wrong drafts {m[2]:.2f} all {m[3]:.2f}; wrong/all {m[2]/m[3]:.2f}; reads by kind {np.mean([r[5] for r in v], 0).round(2)}")
