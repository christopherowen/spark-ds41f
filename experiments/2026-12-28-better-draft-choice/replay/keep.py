"""What happens to a rejected draft's experts: now a loaded one goes first at the next miss, a held one gets its old score back."""
import price3
from price3 import *
from numba import njit
@njit(cache=False)
def rb(pool, routes, jr, keep, new_score, hit_score, first, tick_back):
    e2s, esc, ol, oe, ss, lc, pr, cnt = pool[:8]
    if keep >= routes.shape[1]: return
    now = pool[12][0]
    for l in range(L):
        acc = np.zeros(E, np.uint8)
        for r in range(keep):
            for k in range(6): acc[routes[l, r, k]] = 1
        for r in range(keep, routes.shape[1]):
            for k in range(6):
                e = routes[l, r, k]
                if e < 0 or acc[e]: continue
                acc[e] = 1; s = e2s[l, e]
                if jr[l, e, 0] < 0:
                    esc[l, e] = max(0.0, jr[l, e, 1]) + new_score
                    if s >= 0:
                        ss[s] = esc[l, e]
                        if first: pr[s] = 1; lc[s] = 0
                        elif tick_back: lc[s] = max(0, lc[s] - tick_back)
                else:
                    esc[l, e] = max(0.0, jr[l, e, 1]) + hit_score
                    if s >= 0:
                        ss[s] = esc[l, e]
                        if hit_score == 0: lc[s] = np.int64(jr[l, e, 2]); pr[s] = np.uint8(jr[l, e, 3])
def job4(x):
    tag, cls, kw, rk, off = x; price3.rollback = lambda pool, r, jr, keep: rb(pool, r, jr, keep, *rk); o, c = run_at(lambda: cls(**kw), off); return tag, off, score(o, "fit"), score(o, "test"), c
def table4(J, ref):
    with get_context("fork").Pool(10) as w: res = {(t, o): r for t, o, *r in w.map(job4, [(*j, o) for j in J for o in OFF], chunksize=1)}
    for t, *_ in J:
        g = lambda part, key: np.array([100*(res[t, o][part][key]/res[ref, o][part][key]-1) for o in OFF]); f, s = g(0, "both"), g(1, "both"); se = lambda x: x.std(ddof=1)/len(x)**.5
        print(f"{t:44s} fit {f.mean():+5.2f} ±{se(f):.2f}  test {s.mean():+5.2f} ±{se(s):.2f}   prose {(g(0,'prose').mean()+g(1,'prose').mean())/2:+5.2f} code {(g(0,'code').mean()+g(1,'code').mean())/2:+5.2f}  drafts {np.mean([res[t,o][1]['drafts'] for o in OFF]):.2f} kept {np.mean([res[t,o][1]['kept'] for o in OFF]):.2f} miss {np.mean([res[t,o][1]['miss'] for o in OFF]):.1f} cutoff {np.mean([res[t,o][2] for o in OFF]):.3f}", flush=True)
if __name__ == "__main__":
    now = (0., 0., True, 0); E_ = (Engine, {})
    J = [("now", *E_, now)]
    J += [(f"stays, score +{n}, held +{h}", *E_, (n, h, False, 0)) for n, h in ((0., 0.), (.25, 0.), (.5, 0.), (.75, 0.), (1., 0.), (.5, .25), (.5, .5), (1., .5), (1., 1.))]
    J += [("goes first, held +.5", *E_, (0., .5, True, 0))]
    C = (Lost, dict(phi=.4, shrink=.75)); J += [("lost .4", *C, now)]+[(f"lost .4, stays +{n}, held +{h}", *C, (n, h, False, 0)) for n, h in ((.25, 0.), (.5, 0.), (.5, .5), (1., .5))]
    table4(J, "now")
