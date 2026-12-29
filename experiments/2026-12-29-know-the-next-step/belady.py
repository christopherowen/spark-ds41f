"""usage: belady.py    The ceiling of better eviction: missing experts a step of the pool's own rule, of a pool that knows the uses of the next N steps, and of one that knows all."""
from walk import *
def path(off):
    seq = []; pool = new_pool(SLOTS, HOT); rd = new_reads(SLOTS); seen = np.zeros(E, np.uint8); miss = np.empty(384, np.int64); own = n = 0; c = conf_chance(); per = []
    def do(r, dec):
        got = 0
        for l in range(L): got += layer_pool(pool, rd, l, np.ascontiguousarray(r[l]), np.full(r.shape[1], L), np.zeros(SLOTS, np.uint8), seen, miss, np.array([r.shape[1]]), np.zeros(1, np.int64)); x = np.unique(r[l]); seq.append((l, x[x >= 0], dec))
        return got
    for i, first, m in ANSWERS:
        for l, x in PRE.get(i, ()): prefill_layer(pool, l, x); seq.append((l, np.unique(x), 0))
        if i in PROMPT: do(PROMPT[i], 0)
        p = first + min(off, m - 40)
        while p < first + m - 1: k = int((survival(c, p, min(5, first + m - 1 - p, int(n_rows[p]) - 1)) >= .3).sum()); own += do(R[p][:, :k + 1], 1); n += 1; p += 1 + min(k, int(ACC[p]))
    return seq, own / n
def belady(seq, horizon=None):
    T = len(seq); INF = 10 ** 9; nxt = np.full((L, E), INF, np.int64); after = [None] * T
    for t in range(T - 1, -1, -1): l, x, _ = seq[t]; after[t] = nxt[l, x].copy(); nxt[l, x] = t
    use = np.full((L, E), -1, np.int64); here = new_pool(SLOTS, HOT)[0] >= 0; use[here] = nxt[here]; miss = n = 0; tick = np.arange(L * E).reshape(L, E) * 1e-6
    for t in range(T):
        l, x, dec = seq[t]; new = x[use[l, x] < 0]; k = len(new); miss += k * dec
        if k: u = use.copy(); u[l, x] = -1; v = np.argpartition(-u.ravel(), k - 1)[:k]; use.ravel()[v] = -1
        nx = after[t]; use[l, x] = nx if horizon is None else np.where(nx - t > horizon * L, INF - t, nx); n += dec  # unknown: the least recently used goes first
    return miss / (n / L)
def one(off): seq, own = path(off); return [own] + [belady(seq, h) for h in (1, 2, 4, 8, 16, 32, None)]
if __name__ == "__main__":
    with get_context("fork").Pool(4) as w: r = np.array(w.map(one, (0, 3, 6, 9))).mean(0)
    print("missing experts a step: own rule %.1f; knowing the uses of the next step %.1f, 2 steps %.1f, 4 steps %.1f, 8 steps %.1f, 16 steps %.1f, 32 steps %.1f, all %.1f" % tuple(r))
