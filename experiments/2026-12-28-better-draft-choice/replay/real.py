"""The class as written in the engine, in the replay with 1 to 8 requests and noisy step times."""
import ast

from many2 import *
import sys; M2 = sys.modules["many2"]
ns = {"np": np}
src = ast.parse((PK/"adaptive_verification.py").read_text()); exec(compile(ast.Module([n for n in src.body if getattr(n, "name", "") == "OnlineStepCostModel" or (isinstance(n, ast.Assign) and n.targets[0].id.startswith("_ONLINE_COST"))], []), "av", "exec"), ns)
class RealP:
    def __init__(s, noise=0., prior=.38, fix=None): s.m = ns["OnlineStepCostModel"](prior); s.t = 0.; s.reads = 0; s.share = .4; s.g = np.random.default_rng(1); s.noise = noise; s.fix = fix; s.next = None
    def price(s, n): return s.m.row_cost(n)
    def add(s, n, ms, rows, miss):
        # the engine calls observe when a step begins, with the counts up to then
        s.m.observe(now_s=s.t, num_reqs=n, rows=rows, pure_decode=True, reads=s.reads, lost=s.fix or s.share); s.t += ms/1e3*(1+s.noise*s.g.normal()); s.reads += int(miss)
M2.ARMS.clear(); M2.ARMS.update({"now": (False, Old), "stay": (True, Old), "as written": (True, RealP), "as written, 5% noise": (True, lambda: RealP(.05)), "as written, 10% noise": (True, lambda: RealP(.10)), "as written, lost x .75": (True, lambda: type("Q", (RealP,), {"price": lambda s, n: (setattr(s.m, "_lost", s.share*.75), s.m.row_cost(n))[1]})())})
if __name__ == "__main__":
    J = [(n, a, z, sl) for sl in (5212, 10240) for n in (1, 2, 4, 8) for a in ARMS for z in range(6)]
    with get_context("fork").Pool(10) as w: res = dict(w.map(j2, J, chunksize=1))
    for sl in (5212, 10240):
        for n in (1, 2, 4, 8):
            ref = np.array([res[n, "now", z, sl][0] for z in range(6)]); print(f"{sl} slots, {n} at once: now {ref.mean():.2f} tok/s")
            for a in ARMS: v = np.array([res[n, a, z, sl] for z in range(6)]); g = 100*(v[:, 0]/ref-1); print(f"   {a:26s} {g.mean():+5.2f} ±{g.std(ddof=1)/6**.5:.2f}  cutoff {v[:,1].mean():.3f}  share unused {v[:,2].mean():.2f}  drafts a step {v[:,3].mean():.1f}", flush=True)
