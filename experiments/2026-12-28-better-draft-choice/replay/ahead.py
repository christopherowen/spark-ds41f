"""Exact experts of drafts that are not verified, read during the present step: what they are worth."""
import sys, time
from base import *
@J
def step_ahead(pool, routes, jr, extra, budget_layer):
    """A step; after layer l has run, the experts extra[l] ([n] padded -1) that are not in memory are installed (guessed reads for the next step)."""
    out = np.zeros(L, np.int64); none = np.zeros(len(pool[2]), np.uint8); read = 0
    e2s, esc, ol, oe, ss, lc, pr = pool[:7]; got = np.zeros((L, E), np.uint8)
    for l in range(L):
        out[l] = len(layer(pool, l, routes[l], jr[l], none))
        prot = np.zeros(len(ol), np.uint8)
        for r in range(routes.shape[1]):
            for k in range(6): prot[e2s[l, routes[l, r, k]]] = 1
        m = [np.int64(0) for _ in range(0)]
        for e in extra[l]:
            if e >= 0:
                if e2s[l, e] < 0 and not got[l, e] and len(m) < budget_layer: m.append(np.int64(e)); got[l, e] = 1
                elif e2s[l, e] >= 0: prot[e2s[l, e]] = 1
        if len(m):
            v = victims(pool, len(m), l, prot, False, pool[12][0])
            for k in range(len(v)):
                s = v[k]; e = m[k]; sc = esc[l, e]; install(pool, s, l, e, pool[12][0], False); esc[l, e] = sc; ss[s] = sc; read += 1
    return out, got
def walk2(price, first, count, minp, cost=0.25, slots=5212, w=W, guess=None, budget=99):
    pool = new_pool(slots); jr = np.zeros((L, E, 4)); out = []; rng = np.random.default_rng(0)
    for i, a in enumerate(A):
        for l, ids in PRE.get(i, []): prefill_layer(pool, l, ids)
        if f"prompt_{i}" in d: step(pool, d[f"prompt_{i}"].astype(np.int64), jr)
        p = 0; last = None; t = np.zeros(9); f = flat_price(price)(None); got = None
        while p < len(a["ix"]):
            s = a["ix"][p]; nd = a["nd"][p]
            if last: rollback(pool, last[0], jr, last[1])
            k = f(pool, i, p, s, nd); r = np.ascontiguousarray(R[s][:, :k+1]); good = min(k, a["acc"][p])
            if got is not None:
                use = np.zeros((L, E), bool); use[np.arange(L)[:, None, None], r] = True; t[7] += (use & (got > 0)).sum()
            c = d["conf"][s]; x = logit(np.clip(c, 1e-4, 1-1e-4)); surv = np.cumprod(1/(1+np.exp(-(FITS[:,0]+FITS[:,1]*x))))
            js = [j for j in range(k, min(5, k + count)) if surv[j] >= minp and j < nd]
            ex = R[s][:, [1 + j for j in js]].reshape(L, -1) if js else np.full((L, 1), -1)
            if guess is not None and js: ex = guess(ex, rng)
            miss, got = step_ahead(pool, r, jr, np.ascontiguousarray(ex), budget); n = int(got.sum())
            t += (1 + good, 1, k, good, miss.sum(), w[0] + w[1]*(k+1) + w[2]*miss.sum() + cost*n, n, 0, 0); last = (r, good + 1); p += 1 + good
        out.append(t)
    return np.array(out)
def show(tag, o, b):
    e, g = score(o, "test"), score(b, "test"); ix = [i for i, n in enumerate(names) if n != "warm"][12:]; t = o[ix].sum(0)
    print(f"{tag:52s} {e['both']:6.2f} {100*(e['both']/g['both']-1):+5.1f}%  prose {100*(e['prose']/g['prose']-1):+5.1f} code {100*(e['code']/g['code']-1):+5.1f} | missing {e['miss']:5.1f} read ahead {t[6]/t[1]:5.1f}/step used {100*t[7]/max(1,t[6]):3.0f}% drafts {e['drafts']:.2f}", flush=True)
if __name__ == "__main__":
    b = walk2(.38, 0, 0, 0); show("today", b, b)
    for c in (0.0, .25, .5):
        for n, m in ((1, 0.), (2, 0.), (3, 0.), (5, 0.), (5, .15), (5, .3)): show(f"exact, next {n} drafts, chance >= {m}, cost {c}", walk2(.38, 0, n, m, c), b)
    def noisy(rec, prec):
        def g(ex, rng):
            keep = rng.random(ex.shape) < rec; wrong = int(round(ex.shape[1]*rec*(1-prec)/prec)); w_ = rng.integers(0, E, (L, wrong)); return np.concatenate([np.where(keep, ex, -1), w_], 1)
        return g
    for rec, prec in ((.7,.7),(.5,.7),(.5,.5),(.3,.7),(.3,.5),(.2,.7)): show(f"found {rec}, right {prec}, next 3 >= .15, cost .25", walk2(.38, 0, 3, .15, .25, guess=noisy(rec, prec)), b)
