import time, sys
from sim import *
d = load(); A = answers(d); PRE = prefills(d); R = d["routes"].astype(np.int64)
def walk(rule, slots=5212, w=W, answers_=None):
    pool = new_pool(slots); jr = np.zeros((L, E, 4)); out = []; last = None
    for i, a in enumerate(A):
        for l, ids in PRE.get(i, []): prefill_layer(pool, l, ids)
        if f"prompt_{i}" in d: step(pool, d[f"prompt_{i}"].astype(np.int64), jr)
        rate = None; stale = None; p = 0; last = None; t = np.zeros(6); st = rule(None)
        while p < len(a["ix"]):
            s = a["ix"][p]; nd = a["nd"][p]
            if last: rollback(pool, last[0], jr, last[1])
            k = st(pool, i, p, s, nd); r = np.ascontiguousarray(R[s][:, :k+1]); miss = step(pool, r, jr).sum(); good = min(k, a["acc"][p])
            t += (1 + good, 1, k, good, miss, w[0] + w[1] * (k + 1) + w[2] * miss); last = (r, good + 1); p += 1 + good
        out.append(t)
    return np.array(out)
names = [a["name"] for a in A]
def score(o, part):
    pick = {k: [i for i, n in enumerate(names) if n == k] for k in ("prose", "code")}; pick = {k: v[:6] if part == "fit" else v[6:] for k, v in pick.items()}
    tps = lambda ix: 1e3 * o[ix, 0].sum() / o[ix, 5].sum(); b = pick["prose"] + pick["code"]; s = o[b].sum(0)
    return dict(both=tps(b), prose=tps(pick["prose"]), code=tps(pick["code"]), tok=s[0]/s[1], drafts=s[2]/s[1], kept=s[3]/max(1,s[2]), miss=s[4]/s[1])
def flat_price(price, fits=FITS):
    def make(_):
        box = [None, None]
        def f(pool, i, p, s, nd):
            c = d["conf"][s]; x = np.log(np.clip(c,1e-4,1-1e-4)/(1-np.clip(c,1e-4,1-1e-4))); surv = np.cumprod(1/(1+np.exp(-(fits[:,0]+fits[:,1]*x))))[:nd]
            seen = box[1] if box[1] is not None else np.cumprod([0.68, 0.55, 0.5, 0.48, 0.46]); use = np.max((1+np.concatenate([[0],np.cumsum(seen)]))/(1+price*(1+np.arange(len(seen)+1))))
            box[0] = use if box[0] is None else box[0] + 0.05*(use-box[0]); box[1] = surv; return int((surv >= box[0]*price).sum())
        return f
    return make
if __name__ == "__main__":
    t0 = time.time(); o = walk(flat_price(0.3807)); print(time.time()-t0, score(o, "fit"), score(o, "test"), sep="\n")
    real = [i for i, n in enumerate(names) if n != "warm" and i not in (26, 27)]; s = o[real].sum(0); print("tokens per step", s[0]/s[1], "drafts", s[2]/s[1], "missing", s[4]/s[1], "(real pool: 2.560, 1.982, 56.3)")
    t0 = time.time(); acc = walk(lambda _: (lambda pool, i, p, s, nd: int(A[i]["acc"][p]))); print(time.time()-t0, "accepted", score(acc, "test"))
