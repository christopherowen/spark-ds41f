"""1 to 8 requests: the engine's rule with its price, and with the price that counts only lost reads; lost share fixed or measured by the pool."""
from many import *
from model3 import Cost3
class Old:
    def __init__(s): s.m = OnlineStepCostModel(.38, decay=.97, max_row_cost=.5); s.t = 0.
    def price(s, n): return s.m.row_cost(n)
    def add(s, n, ms, rows, miss): s.m.observe(now_s=s.t, num_reqs=n, rows=rows, pure_decode=True); s.t += ms/1e3
class NewP:
    def __init__(s, phi): s.by = {}; s.phi = phi; s.share = phi or .4
    def at(s, n): return s.by.setdefault(n, Cost3(decay=.98))
    def price(s, n): c = s.at(n); c.phi = s.phi or s.share; return c.row_cost(n)
    def add(s, n, ms, rows, miss): s.at(n).add(ms/1e3, rows, miss)
def many2(streams, stay, mk, order, w, slots=5212, scale=1.):
    pool = new_pool(slots); jr = np.zeros((L, E, 4)); todo = list(order); act = []; t = np.zeros(5); P = mk(); fresh = np.zeros((L, E), bool); un, ev = 40., 100.; rate = None; cuts = []; sh = []
    while todo or act:
        while todo and len(act) < streams:
            i = todo.pop(0)
            for l, ids in PRE.get(i, []): prefill_layer(pool, l, ids)
            if f"prompt_{i}" in d: step(pool, d[f"prompt_{i}"].astype(np.int64), jr)
            fresh &= pool[0] >= 0; act.append([i, 0])
        n = len(act); sv = [SV[A[q[0]]["ix"][q[1]]][:A[q[0]]["nd"][q[1]]] for q in act]; allv = np.sort(np.concatenate(sv))[::-1]; pr = P.price(n)*scale
        use = np.max((n+np.concatenate([[0], np.cumsum(allv)]))/(1+pr*(n+np.arange(len(allv)+1))))
        if n == 1: rate = use if rate is None else rate+.05*(use-rate); use = rate
        cut = use*pr; cuts.append(cut); rows = []
        for q, v in zip(act, sv):
            a = A[q[0]]; s = a["ix"][q[1]]; k = int((v >= cut).sum()); good = min(k, a["acc"][q[1]]); rows.append((R[s][:, :good+1], R[s][:, good+1:k+1])); t[0] += 1+good; t[2] += k; t[3] += good; q[1] += 1+good
        ok = np.concatenate([x[0] for x in rows], 1); bad = np.concatenate([x[1] for x in rows], 1); r = np.ascontiguousarray(np.concatenate([ok, bad], 1)); pre = pool[0] >= 0; pre = pre.copy()
        miss = step(pool, r, jr).sum(); post = pool[0] >= 0; ms = w[0]+w[1]*r.shape[1]+w[2]*miss; t[1] += 1; t[4] += ms
        used = np.zeros((L, E), bool)
        for l in range(L): used[l, r[l].ravel()] = True
        fresh &= ~used; gone = pre & ~post; un = .98*un+(gone & fresh).sum(); ev = .98*ev+miss; fresh &= post; fresh |= post & ~pre
        P.share = min(1., un/max(ev, 1.)); sh.append(P.share); P.add(n, ms, r.shape[1], miss)
        if not stay: rollback(pool, r, jr, ok.shape[1])
        act = [q for q in act if q[1] < len(A[q[0]]["ix"])]
    return 1e3*t[0]/t[4], np.mean(cuts), np.mean(sh), t[2]/t[1]
ARMS = {"now": (False, Old), "stay": (True, Old), "stay, lost .2": (True, lambda: NewP(.2)), "stay, lost .3": (True, lambda: NewP(.3)), "stay, lost .4": (True, lambda: NewP(.4)), "stay, lost .6": (True, lambda: NewP(.6)), "stay, lost .8": (True, lambda: NewP(.8)), "stay, lost measured": (True, lambda: NewP(None))}
def j2(x):
    n, arm, z, sl = x; g = np.random.default_rng(z); o = [i for i, a in enumerate(A) if a["name"] != "warm"]; g.shuffle(o); st, mk = ARMS[arm]; return x, many2(n, st, mk, o, W, sl)
if __name__ == "__main__":
    J = [(n, a, z, sl) for sl in (5212, 10240) for n in (1, 2, 4, 8) for a in ARMS for z in range(6)]
    with get_context("fork").Pool(10) as w: res = dict(w.map(j2, J, chunksize=1))
    for sl in (5212, 10240):
        for n in (1, 2, 4, 8):
            ref = np.array([res[n, "now", z, sl][0] for z in range(6)]); print(f"{sl} slots, {n} at once: now {ref.mean():.2f} tok/s")
            for a in ARMS: v = np.array([res[n, a, z, sl] for z in range(6)]); g = 100*(v[:, 0]/ref-1); print(f"   {a:22s} {g.mean():+5.2f} ±{g.std(ddof=1)/6**.5:.2f}  cutoff {v[:,1].mean():.3f}  share unused {v[:,2].mean():.2f}  drafts a step {v[:,3].mean():.1f}", flush=True)
