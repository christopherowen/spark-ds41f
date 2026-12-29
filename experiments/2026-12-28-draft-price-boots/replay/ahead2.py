"""Read-ahead for unverified drafts once rejected drafts' experts stay and the price is right; averaged over the fit and test halves."""
import ahead
from ahead import *
from multiprocessing import get_context
ahead.rollback = lambda *a: None
def noisy(rec, prec):
    def g(ex, rng):
        keep = rng.random(ex.shape) < rec; wrong = int(round(ex.shape[1]*rec*(1-prec)/prec)); w_ = rng.integers(0, E, (L, wrong)); return np.concatenate([np.where(keep, ex, -1), w_], 1)
    return g
def j(x):
    tag, price, n, m, c, g = x; o = walk2(price, 0, n, m, c, guess=noisy(*g) if g else None); return tag, price, c, score(o, "fit"), score(o, "test"), o[:, 6].sum()/o[:, 1].sum(), o[:, 7].sum()/max(1, o[:, 6].sum())
if __name__ == "__main__":
    J = [(f"base", p, 0, 0, 0, None) for p in (.16, .2, .25)]
    J += [(f"exact, next {n}, chance >= {m}, cost {c}", p, n, m, c, None) for p in (.16, .2, .25) for c in (0., .15, .25) for n, m in ((1, 0.), (3, 0.), (3, .1), (5, 0.))]
    J += [(f"found {r}, right {q}, next 3 >= .1, cost {c}", .2, 3, .1, c, (r, q)) for c in (.1, .25) for r, q in ((.7, .7), (.5, .7), (.5, .5), (.3, .7))]
    with get_context("fork").Pool(10) as w: res = w.map(j, J, chunksize=1)
    b = max((r for r in res if r[0] == "base"), key=lambda r: r[3]["both"]+r[4]["both"]); print("best base price", b[1], b[3]["both"], b[4]["both"])
    for t, p, c, f, s, n, u in res: print(f"{t:50s} price {p}: fit {100*(f['both']/b[3]['both']-1):+5.1f} test {100*(s['both']/b[4]['both']-1):+5.1f}  read ahead {n:.1f} a step, used next {u:.2f}")
