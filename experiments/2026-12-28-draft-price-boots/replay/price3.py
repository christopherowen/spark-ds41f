"""Price of a draft = its row + the reads lost when it is rejected; averaged over start offsets to lower the noise of the paths."""
from price2 import *
class Lost(Reads):
    """phi: share of a rejected draft's reads that nobody uses later. lam None: learned from the step times."""
    def __init__(s, phi=1., scale=1., **k): super().__init__(**k); s.phi, s.scale = phi, scale
    def choose(s, pool, i, p, step_, nd):
        k0 = Engine.choose(s, pool, i, p, step_, nd); a, b, c = s.fit.get(); lam = (s.avg[0]/s.avg[1] if s.lam0 is None else s.lam0)*s.scale
        surv = np.cumprod(s.cur[2][:nd]); m = np.clip(s.m*(1-s.shrink)+s.long*s.shrink, *s.clip)
        mm = added(pool, np.ascontiguousarray(R[step_][:, :nd+1]))[1:].astype(float) if s.mode == "true" else np.full(nd, m)
        v = np.cumsum(surv*(lam + s.phi*c*mm) - b - s.phi*c*mm) if nd else np.zeros(0); cut = (b+s.phi*c*m)/(lam+s.phi*c*m); s.cal.floor[0] = cut; s.cuts[-1] = cut
        return int(np.argmax(np.concatenate([[0], v])))
class Cut(Engine):
    def __init__(s, cut, **k): super().__init__(rule=lambda *_: cut, **k)
def run_at(make, off, slots=5212, w=W):
    pool = new_pool(slots); jr = np.zeros((L, E, 4)); out = []; e = make()
    for i, a in enumerate(A):
        for l, ids in PRE.get(i, []): prefill_layer(pool, l, ids)
        if f"prompt_{i}" in d: step(pool, d[f"prompt_{i}"].astype(np.int64), jr)
        e.answer(i); p = min(off, len(a["ix"])-1); last = None; t = np.zeros(6)
        while p < len(a["ix"]):
            s = a["ix"][p]; nd = a["nd"][p]
            if last: rollback(pool, last[0], jr, last[1])
            k = e.choose(pool, i, p, s, nd); r = np.ascontiguousarray(R[s][:, :k+1]); miss = step(pool, r, jr).sum(); good = min(k, a["acc"][p]); ms = w[0]+w[1]*(k+1)+w[2]*miss
            e.result(k, good, miss, ms); t += (1+good, 1, k, good, miss, ms); last = (r, good+1); p += 1+good
        out.append(t)
    return np.array(out), np.mean(e.cuts)
OFF = range(8)
def job3(x):
    tag, cls, kw, off = x; o, c = run_at(lambda: cls(**kw), off); return tag, off, score(o, "fit"), score(o, "test"), c
def table(J, ref):
    with get_context("fork").Pool(10) as w: res = {(t, o): r for t, o, *r in w.map(job3, [(*j, o) for j in J for o in OFF], chunksize=1)}
    for t, *_ in J:
        g = lambda part, key: np.array([100*(res[t, o][part][key]/res[ref, o][part][key]-1) for o in OFF]); f, s = g(0, "both"), g(1, "both"); se = lambda x: x.std(ddof=1)/len(x)**.5
        print(f"{t:40s} fit {f.mean():+5.2f} ±{se(f):.2f}  test {s.mean():+5.2f} ±{se(s):.2f}   prose {(g(0,'prose').mean()+g(1,'prose').mean())/2:+5.2f} code {(g(0,'code').mean()+g(1,'code').mean())/2:+5.2f}  drafts {np.mean([res[t,o][1]['drafts'] for o in OFF]):.2f} kept {np.mean([res[t,o][1]['kept'] for o in OFF]):.2f} miss {np.mean([res[t,o][1]['miss'] for o in OFF]):.1f} cutoff {np.mean([res[t,o][2] for o in OFF]):.3f}", flush=True)
if __name__ == "__main__":
    J = [("engine", Engine, {})]+[(f"cutoff {c}", Cut, dict(cut=c)) for c in (.25, .3, .35, .38, .41, .45, .5)]
    J += [(f"lost {phi}", Lost, dict(phi=phi, shrink=.75)) for phi in (0., .3, .5, .7, 1.)]
    J += [(f"lost {phi}, true reads", Lost, dict(phi=phi, mode="true")) for phi in (.3, .5, .7, 1.)]
    table(J, "engine")
