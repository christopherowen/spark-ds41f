"""With rejected drafts' experts kept: is the pool's own rule still tuned right? Half-life and the share of slots safe by last use."""
import re, sys, price3
from price3 import *
SRC = open("sim.py").read()
def variant(half, win, lost=True):
    ns = {"__name__": "sim_v"}; s = SRC.replace("cache=True", "cache=False")
    s = re.sub(r"(?m)^DECAY\s*=.*$", f"DECAY = np.float32(0.5 ** (1 / {half}))", s); s = s.replace("int(n * 0.5)", f"int(n * {win})"); exec(compile(s, "sim_v", "exec"), ns); return ns
print([l for l in SRC.split("\n") if "DECAY" in l][:3])
V = {}
def jobv(x):
    tag, half, win, off = x; ns = V[half, win]
    for k in ("new_pool", "prefill_layer", "step", "added"): setattr(price3, k, ns[k]); globals()[k] = ns[k]
    price3.rollback = lambda *a: None
    o, c = run_at(lambda: Lost(phi=.4, shrink=.75), off); return tag, off, score(o, "fit"), score(o, "test"), c
if __name__ == "__main__":
    J = [(f"half-life {h}, window {w}", h, w) for h, w in ((128, .5), (32, .5), (64, .5), (256, .5), (512, .5), (128, .25), (128, .7), (128, .85), (64, .7), (256, .7))]; off = range(4); V.update({(h, w): variant(h, w) for _, h, w in J})
    for ns in V.values(): p = ns["new_pool"](5212); ns["step"](p, R[A[0]["ix"][0]][:, :2].copy(), np.zeros((L, E, 4)))
    with get_context("fork").Pool(10) as w: res = {(t, o): r for t, o, *r in w.map(jobv, [(*j, o) for j in J for o in off], chunksize=1)}
    ref = J[0][0]
    for t, *_ in J:
        g = lambda part, key: np.array([100*(res[t, o][part][key]/res[ref, o][part][key]-1) for o in off]); f, s = g(0, "both"), g(1, "both")
        print(f"{t:32s} fit {f.mean():+5.2f} ±{f.std(ddof=1)/2:.2f}  test {s.mean():+5.2f} ±{s.std(ddof=1)/2:.2f}  miss {np.mean([res[t,o][1]['miss'] for o in off]):.1f}", flush=True)
