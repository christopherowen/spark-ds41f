"""The price once rejected drafts' experts stay (no rollback)."""
import price3
from price3 import *
def jobn(x):
    tag, cls, kw, off = x; price3.rollback = (lambda *a: None) if kw.get("stay", True) else rollback; kw = {k: v for k, v in kw.items() if k != "stay"}
    o, c = run_at(lambda: cls(**kw), off); return tag, off, score(o, "fit"), score(o, "test"), c
def tab(J, ref, off=OFF):
    with get_context("fork").Pool(10) as w: res = {(t, o): r for t, o, *r in w.map(jobn, [(*j, o) for j in J for o in off], chunksize=1)}
    for t, *_ in J:
        g = lambda part, key: np.array([100*(res[t, o][part][key]/res[ref, o][part][key]-1) for o in off]); f, s = g(0, "both"), g(1, "both"); se = lambda x: x.std(ddof=1)/len(x)**.5
        print(f"{t:44s} fit {f.mean():+5.2f} ±{se(f):.2f}  test {s.mean():+5.2f} ±{se(s):.2f}   prose {(g(0,'prose').mean()+g(1,'prose').mean())/2:+5.2f} code {(g(0,'code').mean()+g(1,'code').mean())/2:+5.2f}  drafts {np.mean([res[t,o][1]['drafts'] for o in off]):.2f} kept {np.mean([res[t,o][1]['kept'] for o in off]):.2f} miss {np.mean([res[t,o][1]['miss'] for o in off]):.1f} cutoff {np.mean([res[t,o][2] for o in off]):.3f}", flush=True)
class Scaled(Engine):
    """The engine's rule with its fitted price times a factor."""
    def __init__(s, f, **k): super().__init__(**k); s.f = f; s.rule = lambda s, price: s.rate*price*s.f
if __name__ == "__main__":
    J = [("now", Engine, dict(stay=False)), ("stay", Engine, {})]
    J += [(f"stay, cutoff {c}", Cut, dict(cut=c)) for c in (.2, .25, .28, .31, .34, .38)]
    J += [(f"stay, engine's cutoff x {f}", Scaled, dict(f=f)) for f in (.6, .7, .8, .9)]
    J += [(f"stay, lost {phi}, shrink {sh}", Lost, dict(phi=phi, shrink=sh)) for phi in (.2, .3, .4, .5) for sh in (.25, .75)]
    J += [(f"stay, lost {phi}, true reads", Lost, dict(phi=phi, mode="true")) for phi in (.3, .5, .7)]
    tab(J, "now")
