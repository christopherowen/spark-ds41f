"""One request, on top of both changes: when all verified drafts were right and the next token is the first draft that was not
verified, the rest of the old block is still valid. Use it and skip the drafter (saves `cost` ms), or draft anew as now."""
from many import *
from real import RealP
def walk(x):
    rule, arg, cost, z, slots = x; g = np.random.default_rng(z); todo = [i for i, a in enumerate(A) if a["name"] != "warm"]; g.shuffle(todo); pool = new_pool(slots); jr = np.zeros((L, E, 4)); P = RealP(); fresh = np.zeros((L, E), bool); un, ev = 40., 100.
    T = {"prose": np.zeros(4), "code": np.zeros(4)}; can = used_ = steps = 0; rate = None
    for i in todo:
        a = A[i]; kind = "code" if "code" in a["name"] else "prose"; t = T[kind]
        for l, ids in PRE.get(i, []): prefill_layer(pool, l, ids)
        if f"prompt_{i}" in d: step(pool, d[f"prompt_{i}"].astype(np.int64), jr)
        fresh &= pool[0] >= 0; p = 0; old = None; N = len(a["ix"])
        while p < N:
            if old is None: s = a["ix"][p]; sv = SV[s][:a["nd"][p]]; acc = a["acc"][p]; rows = R[s]
            else: sv, acc, rows = old
            pr = P.price(1); use = np.max((1+np.concatenate([[0], np.cumsum(sv)]))/(1+pr*(1+np.arange(len(sv)+1)))); rate = use if rate is None else rate+.05*(use-rate); cut = rate*pr
            k = int((sv >= cut).sum()); good = min(k, acc); r = np.ascontiguousarray(rows[:, :k+1]); pre = (pool[0] >= 0).copy(); miss = step(pool, r, jr).sum(); post = pool[0] >= 0; ms = W[0]+W[1]*(k+1)+W[2]*miss; steps += 1; old = None
            if good == k and acc > k and k+1 < len(sv):
                can += 1; tail = sv[k+1:]/max(sv[k], 1e-6); m = len(tail)
                go = rule == "always" or (rule == "chance" and tail[0] >= arg) or (rule == "length" and m >= arg) or (rule == "sum" and tail.sum() >= arg)
                if go: old = (tail, acc-k-1, rows[:, k+1:]); ms -= cost; used_ += 1
            t[0] += 1+good; t[1] += ms; t[2] += miss; t[3] += 1; p += 1+good
            used = np.zeros((L, E), bool)
            for l in range(L): used[l, r[l].ravel()] = True
            fresh &= ~used; gone = pre & ~post; un = .98*un+(gone & fresh).sum(); ev = .98*ev+miss; fresh &= post; fresh |= post & ~pre; P.share = min(1., un/max(ev, 1.)); P.add(1, ms, k+1, miss)
    return x, T, can/steps, used_/steps
if __name__ == "__main__":
    R_ = [("never", 0, 6.3)]+[(r, a, c) for c in (6.3, 4.) for r, a in (("always", 0), ("chance", .5), ("chance", .7), ("chance", .85), ("length", 2), ("length", 3), ("sum", 1.), ("sum", 1.5), ("sum", 2.))]
    J = [r+(z, 5212) for r in R_ for z in range(6)]
    with get_context("fork").Pool(10) as w: res = {x: v for x, *v in w.map(walk, J, chunksize=1)}
    f = lambda r, k: np.array([res[r+(z, 5212)][0][k] for z in range(6)]).sum(0)
    for r in R_:
        o = []
        for k in ("prose", "code"): b, v = f(R_[0], k), f(r, k); o.append(100*((v[0]/v[1])/(b[0]/b[1])-1))
        print(f"{r[0]:7s} {r[1]:4} saves {r[2]} ms: prose {o[0]:+.2f}% code {o[1]:+.2f}%   possible in {np.mean([res[r+(z,5212)][1] for z in range(6)]):.3f} of steps, used in {np.mean([res[r+(z,5212)][2] for z in range(6)]):.3f}", flush=True)
