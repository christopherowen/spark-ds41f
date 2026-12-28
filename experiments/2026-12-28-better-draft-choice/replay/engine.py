"""The engine's own rule in the replay: OnlineAcceptanceEstimator, RequestCalibration (the real code) and OnlineStepCostModel."""
import ast, importlib.util, sys
from pathlib import Path
from base import *
import subprocess
PK = PKG / "spec_decode"
sp = importlib.util.spec_from_file_location("reqcal", PK/"request_calibration.py"); rc = importlib.util.module_from_spec(sp); sp.loader.exec_module(rc)
R10 = subprocess.run(["git", "-C", str(PKG), "show", "3110838d417:packages/spark_ds41/spark_ds41/spec_decode/adaptive_verification.py"], capture_output=True, text=True, check=True).stdout
src = ast.parse(R10)  # the price before this change
want = [n for n in src.body if getattr(n, "name", "") == "OnlineStepCostModel" or (isinstance(n, ast.Assign) and n.targets[0].id.startswith(("_ONLINE_COST", "ONE_STREAM_RATE")))]
exec(compile(ast.Module(want, []), "adaptive_verification.py", "exec"))
SL, IC = 0.67, np.array([-1.41, -1.79, -2.25, -2.25, -2.23])
FEAT = (logit(d["conf"]) - IC) / SL   # the feature the estimator fits on
class Estimator:
    """OnlineAcceptanceEstimator._step_cpu in numpy."""
    def __init__(s, n=5):
        s.n = n; s.slope = SL; s.b = np.array([IC[min(j, 4)] for j in range(n)]); s.info = np.zeros((n, 3)); s.info[:, 0] = 40*4/5; s.info[:, 2] = 40.; s.grad = np.zeros((n, 2)); s.cnt = np.full(n, 200.); s.k = 0
    def predict(s, f): return 1/(1+np.exp(-np.clip(s.slope*f + s.b[:len(f)], -40, 40)))
    def step(s, f, p, live, acc):
        """The verified drafts of a step: ``live`` of them, ``acc`` accepted."""
        for j in range(min(acc+1, live)):
            w = p[j]*(1-p[j]); r = (j < acc) - p[j]; s.info[j] += (w*f[j]*f[j], w*f[j], w); s.grad[j] += (r*f[j], r); s.cnt[j] += 1
        s.k += 1
        if s.k < 100: return
        s.k = 0; m = min(5, s.n); a, b, c = s.info[:, 0], s.info[:, 1], s.info[:, 2] + 1e-3; g1 = s.grad[:, 1]
        dw = (s.grad[:m, 0].sum() - (b[:m]*g1[:m]/c[:m]).sum())/(a[:m].sum() + 1e-3 - (b[:m]**2/c[:m]).sum()); n = s.cnt[:m].sum(); dw *= n/(n+50)
        dw = 0. if not np.isfinite(dw) or s.slope + dw < 0 else np.clip(dw, -1, 1); db = (g1 - b*dw)/c*(s.cnt/(s.cnt+50)); db = np.clip(np.nan_to_num(db), -1, 1)
        s.slope = min(4., s.slope + dw); s.b = np.clip(s.b + db, -8, 8); s.info *= .75; s.grad[:] = 0; s.cnt *= .75
class Engine:
    """One instance over all answers. ``price``: 'fitted' as the engine, or a function of the state."""
    def __init__(s, w=W, price="fitted", rule=None):
        s.est = Estimator(); s.cost = OnlineStepCostModel(0.38); s.now = 0.; s.w = w; s.price = price; s.rule = rule; s.prices = []; s.cuts = []
        s.miss = 18.   # missing experts per row of the last steps
    def answer(s, i):
        s.i = i; s.cal = rc.RequestCalibration(1); s.rate = None; s.stale = None; s.cost._last_t = None; s.computed = 1.; s.sched = 6.; s.last = None
    def choose(s, pool, i, p, step_, nd):
        f = FEAT[step_]; slots = np.array([0]); prev = s.stale if s.stale is not None else np.array([[.68, .55, .5, .48, .46]], np.float32)
        s.cal.observe(slots, np.array([s.computed]), np.array([6.]), np.array([True]), prev.astype(np.float32))
        prob = s.est.predict(f); sh = s.cal.shift[0]; q = prob/(prob + (1-prob)*np.exp(-sh)) if sh else prob
        price = s.cost.row_cost(1) if s.price == "fitted" else s.price(s)
        seen = np.cumprod(prev[0]); use = np.max((1+np.concatenate([[0], np.cumsum(seen)]))/(1+price*(1+np.arange(6)))); s.rate = use if s.rate is None else s.rate + ONE_STREAM_RATE_ALPHA*(use-s.rate)
        cut = s.rate*price if s.rule is None else s.rule(s, price); surv = np.cumprod(q)[:nd]; k = int((surv >= cut).sum()); s.cal.floor[0] = cut
        s.prices.append(price); s.cuts.append(cut); s.cur = (f, prob, q); return k
    def result(s, k, good, miss, ms):
        f, prob, q = s.cur; s.est.step(f, prob, k, good); s.stale = q[None].astype(np.float32); s.computed += 1 + good
        s.cost.observe(now_s=s.now, num_reqs=1, rows=k+1, pure_decode=True); s.now += ms/1e3; s.miss = .7*s.miss + .3*miss/(k+1)
def run(make, slots=5212, w=W, log=None):
    pool = new_pool(slots); jr = np.zeros((L, E, 4)); out = []; e = make()
    for i, a in enumerate(A):
        for l, ids in PRE.get(i, []): prefill_layer(pool, l, ids)
        if f"prompt_{i}" in d: step(pool, d[f"prompt_{i}"].astype(np.int64), jr)
        e.answer(i); p = 0; last = None; t = np.zeros(6)
        while p < len(a["ix"]):
            s = a["ix"][p]; nd = a["nd"][p]
            if last: rollback(pool, last[0], jr, last[1])
            k = e.choose(pool, i, p, s, nd); r = np.ascontiguousarray(R[s][:, :k+1]); miss = step(pool, r, jr).sum(); good = min(k, a["acc"][p]); ms = w[0] + w[1]*(k+1) + w[2]*miss
            e.result(k, good, miss, ms); t += (1+good, 1, k, good, miss, ms); last = (r, good+1); p += 1+good
        out.append(t)
    return np.array(out), e
if __name__ == "__main__":
    o, e = run(Engine); real = [i for i, n in enumerate(names) if n != "warm" and i not in (26, 27)]; s = o[real].sum(0)
    print("engine's rule in the replay: tokens/step %.3f drafts %.3f missing %.1f price %.3f cutoff %.3f tok/s %.2f (recorded 2.529 1.923 50.3+ .381 .407 18.99)" % (s[0]/s[1], s[2]/s[1], s[4]/s[1], np.mean(e.prices), np.mean(e.cuts), 1e3*s[0]/s[5])); print(score(o, "fit"), score(o, "test"), sep="\n")
    print("coefficients at the end", e.est.slope, e.est.b)
