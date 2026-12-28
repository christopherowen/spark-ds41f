"""Missing experts a step if the pool knew the future (evict what is needed last), against its own rule, on the same steps."""
from price3 import *
import price3
def path(off, cut=.3):
    seq = []; ends = []; pool = new_pool(5212); jr = np.zeros((L, E, 4)); own = 0; n = 0; e = Cut(cut)
    for i, a in enumerate(A):
        for l, ids in PRE.get(i, []): prefill_layer(pool, l, ids); seq.append((l, np.unique(ids), 0))
        if f"prompt_{i}" in d:
            r = d[f"prompt_{i}"].astype(np.int64); step(pool, r, jr); seq += [(l, np.unique(r[l]), 0) for l in range(L)]
        e.answer(i); p = min(off, len(a["ix"])-1)
        while p < len(a["ix"]):
            s = a["ix"][p]; nd = a["nd"][p]; k = e.choose(pool, i, p, s, nd); r = np.ascontiguousarray(R[s][:, :k+1]); good = min(k, a["acc"][p]); miss = step(pool, r, jr).sum(); own += miss; n += 1
            e.result(k, good, miss, W[0]+W[1]*(k+1)+W[2]*miss); seq += [(l, np.unique(r[l]), 1) for l in range(L)]; p += 1+good
    return seq, own/n, n
def belady(seq, slots=5212, horizon=None):
    T = len(seq); INF = 10**9; nxt = np.full((L, E), INF, np.int64); after = [None]*T
    for t in range(T-1, -1, -1):
        l, x, _ = seq[t]; x = x[x >= 0]; after[t] = nxt[l, x].copy(); nxt[l, x] = t
    use = np.full((L, E), -1, np.int64); pool = new_pool(slots); use[pool[0] >= 0] = INF; res = int((use >= 0).sum()); first = nxt; use[pool[0] >= 0] = first[pool[0] >= 0]; miss = 0; n = 0
    for t in range(T):
        l, x, dec = seq[t]; x = x[x >= 0]; new = x[use[l, x] < 0]; k = len(new)
        if dec: miss += k
        if k:
            u = use.copy(); u[l, x] = -1; f = u.ravel(); v = np.argpartition(-f, k-1)[:k]; use.ravel()[v] = -1
        nx = after[t]
        if horizon: nx = np.where(nx-t > horizon*L, INF, nx)
        use[l, x] = nx; n += dec
    return miss/(n/L)
def one(off): seq, own, n = path(off); return own, belady(seq), belady(seq, horizon=1), belady(seq, horizon=4), belady(seq, horizon=16)
if __name__ == "__main__":
  with get_context("fork").Pool(4) as w: r = np.array(w.map(one, range(4)))
if __name__ == "__main__": print("missing a step: own rule %.1f, knowing the future %.1f, only the next step %.1f, next 4 steps %.1f, next 16 steps %.1f" % tuple(r.mean(0)))
