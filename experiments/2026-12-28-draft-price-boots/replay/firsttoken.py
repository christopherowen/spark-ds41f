"""One request at a time: the experts a prompt has to read before its first token, by what the answers before it left in memory.
The older recording has no prompts, so the first 48 tokens of each answer stand for one."""
from real import *
NP = 48
def misses(pool, l, ids): return int((pool[0][l, ids] < 0).sum())
def run(stay, mk, order, slots=5212, partial=1., w=W):
    pool = new_pool(slots); jr = np.zeros((L, E, 4)); P = mk(); fresh = np.zeros((L, E), bool); un, ev = 40., 100.; rate = None; first = []; early = []; T = [0, 0.]; ks = []
    for i in order:
        a = A[i]; prompt = [np.unique(np.concatenate([R[a["ix"][q]][l, 0] for q in range(NP)])) for l in range(L)]; m = 0
        for l in range(L): m += misses(pool, l, prompt[l]); prefill_layer(pool, l, prompt[l].astype(np.int64))
        first.append(m); early.append([]); fresh &= pool[0] >= 0; p = NP
        while p < len(a["ix"]):
            s = a["ix"][p]; v = SV[s][:a["nd"][p]]; pr = (P.first() if p == NP and hasattr(P, 'first') else P.price(1)); use = np.max((1+np.concatenate([[0], np.cumsum(v)]))/(1+pr*(1+np.arange(len(v)+1)))); rate = use if rate is None else rate+.05*(use-rate); cut = rate*pr
            k = int((v >= cut).sum()); good = min(k, a["acc"][p]); r = np.ascontiguousarray(R[s][:, :k+1]); pre = (pool[0] >= 0).copy(); miss = step(pool, r, jr).sum(); post = pool[0] >= 0; ms = w[0]+w[1]*(k+1)+w[2]*miss; ks.append(k); nth = len(early[-1]); early[-1].append((k, miss, good)) if nth < 4 else None
            used = np.zeros((L, E), bool)
            for l in range(L): used[l, r[l].ravel()] = True
            fresh &= ~used; gone = pre & ~post; un = .98*un+(gone & fresh).sum(); ev = .98*ev+miss; fresh &= post; fresh |= post & ~pre; P.share = min(1., un/max(ev, 1.)); P.add(1, ms, k+1, miss)
            if not stay: rollback(pool, r, jr, good+1)
            T[0] += 1+good; T[1] += ms; p += 1+good
    return np.array(first), 1e3*T[0]/T[1], np.mean(ks), np.array([e for e in early if len(e) == 4], float).mean(0)
class FirstP(RealP):
    """In the step the first token waits for, every read counts."""
    def first(s): lost, s.m._lost = s.m._lost, 1.; c = s.m.row_cost(1); s.m._lost = lost; return c
AR = {"r10": (False, Old), "keep": (True, Old), "price": (True, RealP), "price, first step at all reads": (True, FirstP)}
def jf(x):
    a, z, sl = x; g = np.random.default_rng(z); o = [i for i, q in enumerate(A) if q["name"] != "warm"]; g.shuffle(o); f, t, k, e = run(*AR[a], o, sl); return x, f[2:].mean(), t, k, e
if __name__ == "__main__":
    J = [(a, z, sl) for sl in (5212, 10240) for a in AR for z in range(10)]
    with get_context("fork").Pool(10) as w: res = {x: v for x, *v in w.map(jf, J, chunksize=1)}
    for sl in (5212, 10240):
        for a in AR:
            v = np.array([res[a, z, sl][:3] for z in range(10)]); b = np.array([res["r10", z, sl][:3] for z in range(10)]); g = 100*(v/b-1); print(f"{sl} {a:30s} experts read for a prompt {v[:,0].mean():7.1f} ({g[:,0].mean():+.2f} ±{g[:,0].std()/3:.2f}%)  decode {v[:,1].mean():.2f} tok/s ({g[:,1].mean():+.2f}%)  drafts {v[:,2].mean():.2f}")
            e = np.mean([res[a, z, sl][3] for z in range(10)], 0); print("       steps 1 to 4 after the prompt: drafts verified", e[:,0].round(2), "experts read", e[:,1].round(0), "drafts right", e[:,2].round(2))
