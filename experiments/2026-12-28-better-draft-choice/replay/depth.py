"""When to draft longer than the trained block. Drafts 6.. are synthetic: their experts are the real ones of the text when
right (the row of that position), another wrong draft's when wrong; right with chance `p6` given the chain, with
confidences drawn from draft 5's pairs. The recording to come replaces this."""
from price2 import *
PHI = .3
from multiprocessing import get_context
MOST = 10
pairs = {True: [], False: []}; wrongrow = {}
for ai, a in enumerate(A):
    for p, s in enumerate(a["ix"]):
        if a["nd"][p] == 5 and a["acc"][p] >= 4: pairs[a["acc"][p] == 5].append(FEAT[s][4])
        if a["nd"][p] == 5 and a["acc"][p] == 4: wrongrow.setdefault(ai, []).append((p, R[s][:, 5]))
base5 = len(pairs[True])/(len(pairs[True])+len(pairs[False]))
allwrong = [r for v in wrongrow.values() for _, r in v]
def near(i, p):
    v = wrongrow.get(i); return min(v, key=lambda q: abs(q[0]-p) if q[0] != p else 99)[1] if v else allwrong[(i*31+p) % len(allwrong)]
class Synth:
    def __init__(s, p6, seed):
        g = np.random.default_rng(seed); s.f = []; s.ok = []; s.w = []
        for a in A:
            n = len(a["ix"]); ok = g.random((n, MOST-5)) < p6
            s.ok.append(ok); s.f.append(np.array([[g.choice(pairs[bool(o)]) for o in r] for r in ok])); s.w.append(None)
def walk_depth(rule, most=7, p6=.72, seed=0, dms=0.6, price="fitted", slots=5212, w=W):
    y = Synth(p6, seed); pool = new_pool(slots); jr = np.zeros((L, E, 4)); out = []; e = Reads(price=price); e.est = Estimator(most); lng = 0
    for i, a in enumerate(A):
        for l, ids in PRE.get(i, []): prefill_layer(pool, l, ids)
        if f"prompt_{i}" in d: step(pool, d[f"prompt_{i}"].astype(np.int64), jr)
        e.answer(i); p = min(seed, len(a['ix'])-1); last = None; t = np.zeros(6); st = dict(full=0, surv=0., acc=0, k=0, seen=[]); N = len(a["ix"])
        while p < N:
            s = a["ix"][p]; nd = a["nd"][p]; n = most if rule(st) else 5; lng += n > 5
            f = FEAT[s]; acc = a["acc"][p]; row = R[s]
            if n > 5 and nd == 5:
                m = min(n, N-1-p); f = np.concatenate([f, y.f[i][p][:m-5]]); ok = y.ok[i][p][:m-5]; rows = [row[:, :6]]
                if acc == 5: acc = 5 + (m-5 if ok.all() else int(np.argmin(ok)))
                for j in range(5, m): rows.append((R[a["ix"][p+j+1]][:, 0] if acc > j else near(i, p+j))[:, None])
                row = np.concatenate(rows, 1); nd = m
            pass
            sl = np.array([0]); prev = e.stale if e.stale is not None else np.array([[.68, .55, .5, .48, .46]], np.float32)
            e.cal.observe(sl, np.array([e.computed]), np.array([prev.shape[1]+1.]), np.array([True]), prev.astype(np.float32)) if prev.shape[1] == 5 else None
            prob = e.est.predict(f); sh = e.cal.shift[0]; q = prob/(prob+(1-prob)*np.exp(-sh)) if sh else prob
            pr = e.cost.row_cost(1) if price == "fitted" else price; seen = np.cumprod(prev[0]); use = np.max((1+np.concatenate([[0], np.cumsum(seen)]))/(1+pr*(1+np.arange(len(seen)+1))))
            e.rate = use if e.rate is None else e.rate + ONE_STREAM_RATE_ALPHA*(use-e.rate); a_, b_, c_ = e.fit.get(); lam = e.avg[0]/e.avg[1]; m_ = np.clip(e.m*.25+e.long*.75, 3, 60); cut = (b_+PHI*c_*m_)/(lam+PHI*c_*m_); surv = np.cumprod(q)[:nd]; k = int((surv >= cut).sum()); e.cal.floor[0] = cut
            r = np.ascontiguousarray(row[:, :k+1]); miss = step(pool, r, jr).sum(); good = min(k, acc); ms = w[0]+w[1]*(k+1)+w[2]*miss+(dms if n > 5 else 0)
            e.cur = (f, prob, q); e.result(k, good, miss, ms); t += (1+good, 1, k, good, miss, ms); last = (r, good+1); p += 1+good
            st["full"] = st["full"]+1 if good >= 5 else 0; st["surv"] = float(np.cumprod(q)[4]) if len(q) >= 5 else 0.; st["cut"] = cut; st["seen"] = (st["seen"]+[good >= 5])[-8:]; st["good"] = good; st["k"] = k; st["ema"] = .8*st.get("ema", 0.)+.2*(good >= 5)
        out.append(t)
    return np.array(out), lng
RULES = {"never": lambda s: False, "after two full steps (now)": lambda s: s["full"] >= 2, "after one full step": lambda s: s["full"] >= 1, "always": lambda s: True,
    "one of the last 2": lambda s: any(s["seen"][-2:]), "one of the last 4": lambda s: any(s["seen"][-4:]), "one of the last 8": lambda s: any(s["seen"]),
    "last survival(5) over .35": lambda s: s["surv"] > .35, "last survival(5) over .2": lambda s: s["surv"] > .2, "all drafts verified were right": lambda s: s["k"] > 0 and s["good"] == s["k"]}
def job(x):
    nm, most, p6, seed = x; o, n = walk_depth(RULES[nm], most, p6, seed); return x, score(o, "fit"), score(o, "test"), n
if __name__ == "__main__":
    print("draft 5 right given the chain", round(base5, 3)); seeds = range(8)
    J = [(nm, 7, p, z) for p in (.72, .85) for nm in ("after two full steps (now)", "never", "after one full step", "always", "last survival(5) over .35") for z in seeds]
    with get_context("fork").Pool(10) as w: res = {x: r for x, *r in w.map(job, J, chunksize=1)}
    for nm, m, p in dict.fromkeys(j[:3] for j in J):
        ref = ("after two full steps (now)", 7, p); g = lambda part, key: np.mean([100*(res[(nm, m, p, z)][part][key]/res[ref+(z,)][part][key]-1) for z in seeds]); sd = np.std([100*(res[(nm, m, p, z)][1]["both"]/res[ref+(z,)][1]["both"]-1) for z in seeds])
        r = res[(nm, m, p, 0)]; print(f"{nm:32s} most {m:2d} p6 {p}: fit {g(0,'both'):+5.2f}  test {g(1,'both'):+5.2f} (sd {sd:.2f})  fit prose {g(0,'prose'):+5.2f} code {g(0,'code'):+5.2f}  test prose {g(1,'prose'):+5.2f} code {g(1,'code'):+5.2f}  drafts {r[1]['drafts']:.2f} kept {r[1]['kept']:.2f} tok {r[1]['tok']:.2f} long {r[2]}")
