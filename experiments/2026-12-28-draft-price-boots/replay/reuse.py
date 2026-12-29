"""Can a rule that weighs several signs of reuse beat the pool's own (score with 128-step half-life x pair gain, newest half safe)?"""
from price3 import *
from belady import path
import warnings; warnings.filterwarnings("ignore")
HL = (3, 12, 48, 200, 1000)
def steps_of(seq):
    """[(prefill ops)...] grouped: a list of decode steps, each with the prompt operations before it."""
    out = []; pre = []; cur = []
    for l, x, dec in seq:
        if not dec: pre.append((l, x[x >= 0]))
        else:
            cur.append(x[x >= 0])
            if len(cur) == L: out.append((pre, cur)); pre = []; cur = []
    return out
class State:
    def __init__(s):
        s.f = np.zeros((len(HL), L, E), np.float32); s.dec = np.array([.5**(1/h) for h in HL], np.float32)[:, None, None]; s.last = np.full((L, E), -400., np.float32); s.t = 0; s.pre = np.zeros((L, E), np.float32); s.pc = np.zeros((L, E, E), np.float32); s.u = np.zeros((L, E), np.float32); s.lift = np.zeros((L, E), np.float32); s.n = 0
        s.hot = np.zeros((L, E), np.float32)
        for l in range(L): s.hot[l, HOT[l]] = np.linspace(1, 0, E)
    def prompt(s, ops):
        if ops: s.pre *= .3
        for l, x in ops: s.pre[l, x] += 1
    def feats(s): return np.stack([*np.log1p(s.f), np.log1p(s.t-s.last), np.log1p(s.pre), s.hot, s.lift], -1).reshape(-1, len(HL)+4)
    def step(s, sets):
        s.t += 1; s.n += 1; s.f *= s.dec
        for l, x in enumerate(sets):
            s.f[:, l, x] += 1; s.last[l, x] = s.t; p = (s.pc[l][x]+.5*s.u[l]/max(1, s.n)+1e-3)/(s.u[l][x][:, None]+.5); s.lift[l] = np.log(p/(s.u[l]/max(1, s.n)+1e-3)+.05).mean(0)
            s.pc[l][np.ix_(x, x)] += 1; s.u[l, x] += 1
def replay(steps, score, slots=5212, collect=None, rng=None, onl=None):
    st = State(); res = new_pool(slots)[0] >= 0; miss = 0; X = []; Y = []; T = len(steps); per = []
    for t, (pre, sets) in enumerate(steps):
        for l, x in pre:
            new = x[~res[l, x]]; res[l, x] = True; k = len(new)
            if k: s_ = score(st, None).copy(); s_[~res] = np.inf; s_[l, x] = np.inf; res.ravel()[np.argpartition(s_.ravel(), k-1)[:k]] = False
        st.prompt(pre); F = st.feats(); sc = score(st, F).copy(); m = 0
        if collect is not None and t % 7 == 3 and t+collect < T:
            c = np.flatnonzero(res.ravel()); c = rng.choice(c, 400, replace=False); fut = np.zeros((L, E), bool)
            for _, q in steps[t:t+collect]:
                for l in range(L): fut[l, q[l]] = True
            X.append(F[c]); Y.append(fut.ravel()[c])
        for l, x in enumerate(sets):
            new = x[~res[l, x]]; k = len(new); res[l, x] = True; sc[l, x] = np.inf
            if k: s_ = np.where(res, sc, np.inf); res.ravel()[np.argpartition(s_.ravel(), k-1)[:k]] = False
            m += k
        per.append(m); st.step(sets)
    return np.array(per), (np.concatenate(X), np.concatenate(Y)) if collect else None
def own_like(st, F): return np.log(st.f[3]*0+st.f[2]*.5+st.f[3]+.05)+.5*np.exp(-(st.t-st.last)/30)
if __name__ == "__main__":
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import HistGradientBoostingClassifier
    seq, own, n = path(0); steps = steps_of(seq); rng = np.random.default_rng(0); half = len(steps)//2; print("steps", len(steps), "own rule, all", round(own, 1))
    names_ = [f"uses, half-life {h}" for h in HL]+["age", "in the prompt", "hotlist", "pair"]
    b, _ = replay(steps, own_like); print("a hand-made mix", b[:half].mean().round(1), b[half:].mean().round(1), flush=True)
    lru, _ = replay(steps, lambda st, F: st.last+0); print("oldest first", lru[:half].mean().round(1), lru[half:].mean().round(1), flush=True)
    for H in (8, 32, 100):
        _, (X, Y) = replay(steps[:half], own_like, collect=H, rng=rng); sc = StandardScaler().fit(X); m = LogisticRegression(C=1., max_iter=500).fit(sc.transform(X), Y); w = m.coef_[0]/sc.scale_
        for it in range(1):
            f = lambda st, F: (st.feats() if F is None else F).dot(w).reshape(L, E); r, (X2, Y2) = replay(steps[:half], f, collect=H, rng=rng); XX = np.concatenate([X, X2]); YY = np.concatenate([Y, Y2]); sc = StandardScaler().fit(XX); m = LogisticRegression(C=1., max_iter=500).fit(sc.transform(XX), YY); w = m.coef_[0]/sc.scale_
        r, _ = replay(steps, lambda st, F: (st.feats() if F is None else F).dot(w).reshape(L, E)); print(f"linear, used within {H}: fit half {r[:half].mean():.1f} test half {r[half:].mean():.1f}", dict(zip(names_, np.round(w, 2))), flush=True)
        g = HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=15, learning_rate=.08).fit(XX, YY)
        q = lambda st, F: g._raw_predict((st.feats() if F is None else F))[:, 0].reshape(L, E); r, _ = replay(steps[half:], q); r0, _ = replay(steps[half:], lambda st, F: (st.feats() if F is None else F).dot(w).reshape(L, E)); print(f"   trees, test half alone {r.mean():.1f} (linear on the same {r0.mean():.1f})", flush=True)
