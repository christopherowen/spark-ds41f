"""usage: free.py OUT_DIR    c) without a fit: the chance that an answer uses an expert in the next 32 tokens from plain counts, as serving can keep them for each request. Writes free-NAME.npy like soon.py.
The rate of an expert is (its uses, each halved every H rows, + K x its rate in the prompts before) / (rows, halved alike, + K); the chance is 1 - exp(-32 x rate). With "own" the counts start from the prompt's own rows, else from nothing."""
import sys
from text import *
OUT = sys.argv[1]; R0 = routes[:, :, 0].astype(np.int64); PROMPT = {int(k[7:]): z[k].astype(np.int64)[:, :, :6] for k in z.files if k.startswith("prompt_")}; L_, E_ = 40, 384; li = np.arange(L_)[:, None]
def one(r): x = np.zeros((L_, E_), np.float32); x[li, r] = r >= 0; return x
def make(H, K, own):
    out = np.zeros((P, L_, E_), np.uint8); keep = .5 ** (1 / H); prior = np.zeros((L_, E_), np.float32); seen = 0
    for p in range(P):
        if p == 0 or ask[p] != ask[p - 1]:
            u, n = np.zeros((L_, E_), np.float32), 0.0; r = PROMPT.get(int(ask[p])); before = prior / max(seen, 1) if seen else np.full((L_, E_), 6 / E_, np.float32)
            if r is not None:
                mean = np.zeros((L_, E_), np.float32)
                for k in range(r.shape[1]):
                    x = one(r[:, k]); mean += x / r.shape[1]
                    if own: u = u * keep + x; n = n * keep + 1
                prior += mean; seen += 1
        rate = (u + K * before) / max(n + K, 1e-6); out[p] = np.round(255 * (1 - np.exp(-32 * rate))); u = u * keep + one(R0[p]); n = n * keep + 1
    return out
from concurrent.futures import ProcessPoolExecutor
KINDS = {f"{'own' if o else 'empty'}-{H}-{K}": (H, K, o) for H in (16, 48, 128) for K in (4, 16) for o in (True, False)}
def job(n): np.save(f"{OUT}/free-{n}.npy", make(*KINDS[n])); return n
if __name__ == "__main__":
    use = np.zeros((P, L_, E_), bool); own = np.stack([one(r) > 0 for r in R0])
    for h in range(1, 33): p = np.flatnonzero(run >= h); use[p] |= own[p + h]
    full = np.flatnonzero(run >= 32); pick = np.random.default_rng(0).permutation(full)[:300]
    with ProcessPoolExecutor(6) as pool:
        for n in pool.map(job, KINDS): q = np.load(f"{OUT}/free-{n}.npy", mmap_mode="r")[pick]; print(n, "AUC", round(auc(q.ravel().astype(np.float32), use[pick].ravel()), 4), "mean chance", round(q.mean() / 255, 4), "used", round(use[pick].mean(), 4), flush=True)
