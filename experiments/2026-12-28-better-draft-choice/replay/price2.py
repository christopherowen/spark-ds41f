"""Pricing a draft by its row and by the reads that are lost if it is rejected. Everything learned while serving."""
from engine import *
from multiprocessing import get_context
class Fit3:
    """step ms = a + b rows + c missing, exponentially forgotten, pulled to a prior."""
    def __init__(s, prior=(60., 8., 1.), decay=.99, weight=4.):
        s.pr = np.array(prior); s.D = np.diag([weight*.02, weight*4., weight*400.]); s.XX = np.zeros((3, 3)); s.Xy = np.zeros(3); s.g = decay
    def add(s, rows, miss, ms): x = np.array([1., rows, miss]); s.XX = s.g*s.XX + np.outer(x, x); s.Xy = s.g*s.Xy + x*ms
    def get(s): return np.linalg.solve(s.XX + s.D, s.Xy + s.D @ s.pr)
class Reads(Engine):
    def __init__(s, keep=.7, refund=1., noise=0., bias=0., lam=None, mode="ema", clip=(3., 60.), shrink=0., **k):
        super().__init__(**k); s.fit = Fit3(); s.keep, s.refund, s.noise, s.lam0, s.mode, s.clip, s.shrink = keep, refund, noise, lam, mode, clip, shrink; s.rng = np.random.default_rng(5); s.avg = np.array([88., 2.5]); s.m = 18.; s.long = 18.
    def answer(s, i): super().answer(i)
    def choose(s, pool, i, p, step_, nd):
        k0 = super().choose(pool, i, p, step_, nd); a, b, c = s.fit.get(); lam = s.avg[0]/s.avg[1] if s.lam0 is None else s.lam0
        q = s.cur[2][:nd]; surv = np.cumprod(q); m = np.clip(s.m*(1-s.shrink) + s.long*s.shrink, *s.clip)
        if s.mode == "true": mm = added(pool, np.ascontiguousarray(R[step_][:, :nd+1]))[1:].astype(float)
        else: mm = np.full(nd, m)
        # value of verifying down to j: accepted drafts are worth a token's time, rejected ones lose their reads
        v = np.cumsum(surv*(lam + s.refund*c*mm) - b - c*mm) if nd else np.zeros(0); k = int(np.argmax(np.concatenate([[0], v]))); s.cal.floor[0] = (b + c*m)/(lam + c*m); s.cuts[-1] = (b + c*m)/(lam + c*m); s.mm = mm; return k
    def result(s, k, good, miss, ms):
        super().result(k, good, miss, ms); s.fit.add(k+1, miss, ms*(1 + s.noise*s.rng.normal())); a, b, c = s.fit.get()
        lost = (k-good)*c*miss/(k+1); s.avg = .98*s.avg + .02*np.array([a + b*(k+1) + lost, 1.+good]); s.m = s.keep*s.m + (1-s.keep)*miss/(k+1); s.long = .99*s.long + .01*miss/(k+1)
def job(x):
    tag, cls, kw = x; o, e = run(lambda: cls(**kw)); return tag, o, e.cuts
if __name__ == "__main__":
    J = [("engine", Engine, {}), ("price .381", Engine, dict(price=.381))]
    J = [("engine", Engine, {})]
    for keep in (.0, .5, .7, .85, .95): J.append((f"reads, forgets {keep}", Reads, dict(keep=keep)))
    for sh in (.25, .5, .75): J.append((f"reads .7, half towards the long mean {sh}", Reads, dict(keep=.7, shrink=sh)))
    for lam in (30., 35., 40., 45.): J.append((f"reads .7, token worth {lam}", Reads, dict(keep=.7, lam=lam)))
    J.append(("reads .7, 3% noise in ms", Reads, dict(noise=.03))); J.append(("true reads of each draft", Reads, dict(mode="true"))); J.append(("true reads, worth 35", Reads, dict(mode="true", lam=35.)))
    with get_context("fork").Pool(10) as w: out = w.map(job, J, chunksize=1)
    b = {q: score(out[0][1], q) for q in ("fit", "test")}
    for tag, o, cuts in out:
        f, t = score(o, "fit"), score(o, "test"); print(f"{tag:44s} fit {100*(f['both']/b['fit']['both']-1):+5.2f}%  test {t['both']:.2f} {100*(t['both']/b['test']['both']-1):+5.2f}%  prose {100*(t['prose']/b['test']['prose']-1):+5.2f} code {100*(t['code']/b['test']['code']-1):+5.2f}  drafts {t['drafts']:.2f} kept {t['kept']:.2f} cutoff {np.mean(cuts):.3f}", flush=True)
