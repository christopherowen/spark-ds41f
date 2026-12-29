"""usage: token_names.py NAMES_DIR    Names from a token's own past, known as soon as the token is, before its row runs: how often the token's rows used each expert, in the other answers and earlier in this one. Counted, not fitted;
only the chance that goes with a count is fitted, on the other folds' prompts, for experts that the last 24 rows of the answer did not use (most of those that did are in memory).
Writes NAMES_DIR/table.npz: e, p [position, row, 40, 16], as names.py does, and prints how good the names are by layer."""
import sys
from text import *
D = sys.argv[1]; RO, K, A = 6, 16, 2.0; R = routes[:, :, :RO].astype(np.int64)
use = np.zeros((P, L, E), bool); p, l = np.nonzero(R[:, :, 0, 0] >= 0); use[p[:, None], l[:, None], R[p, l, 0]] = True
tokens, w = np.unique(ids[:, 0], return_inverse=True); index = {int(t): i for i, t in enumerate(tokens)}; total = np.zeros((len(tokens), L, E), np.uint16); count = np.bincount(w, minlength=len(tokens)).astype(int)
for p in range(P): total[w[p]] += use[p]
prior = np.stack([use[fold != k].mean(0) for k in range(FOLDS)]).astype(np.float32)
e_, t_, f_, n_, late_ = np.full((P, RO, L, K), -1, np.int16), np.zeros((P, RO, L, K), np.float32), np.zeros((P, RO, L, K), np.float32), np.zeros((P, RO), np.int32), np.zeros((P, RO, L, K), bool)
for a in np.unique(ask):
    q = np.flatnonzero(ask == a); f = prior[fold[q[0]]]; own = {}
    for i in np.unique(w[q]): m = q[w[q] == i]; own[i] = [total[i].astype(np.int32) - use[m].sum(0), count[i] - len(m)]
    for j, p in enumerate(q):
        late = use[q[max(0, j - 24):j]].any(0) if j else np.zeros((L, E), bool)
        for r in range(min(RO, int(n_rows[p]))):
            i = index.get(int(ids[p, r]))
            if i is None: continue
            c, n = own.get(i) or (total[i], count[i])
            if n == 0: continue
            t = (c + A * f) / (n + A); s = np.where(late, t - 2, t); k = np.argpartition(-s, K, axis=1)[:, :K]; e_[p, r] = k; t_[p, r] = np.take_along_axis(t, k, 1); f_[p, r] = np.take_along_axis(f, k, 1); late_[p, r] = np.take_along_axis(late, k, 1); n_[p, r] = n
        own[w[p]][0] += use[p]; own[w[p]][1] += 1
hit = np.zeros((P, RO, L, K), bool)
for k in range(6): hit |= e_ == R[:, :, :, k].transpose(0, 2, 1)[..., None]
band = np.searchsorted((1, 2, 4, 10, 20, 30), np.arange(L), side="right"); ran = (R[:, :, :, 0] >= 0).transpose(0, 2, 1); out = np.zeros(t_.shape, np.float32); print("rows whose token has a past:", {r: round(float((n_[:, r] > 0)[ran[:, r, 5]].mean()), 2) for r in range(RO)})
def X(m): p, r, l, k = m; t, f = logit(t_[m]), logit(f_[m]); b = band[l]; return np.concatenate([np.eye(7)[b], np.eye(7)[b] * t[:, None], np.eye(7)[b] * f[:, None], np.log1p(n_[p, r])[:, None], (np.log1p(n_[p, r]) * t)[:, None]], 1)
rng = np.random.default_rng(0); good = (e_ >= 0) & ~late_ & ran[..., None]
for k in range(FOLDS):
    m = np.nonzero(good & (fold != k)[:, None, None, None]); i = rng.permutation(len(m[0]))[:400000]; m = tuple(x[i] for x in m); wt = fit_logistic(X(m), hit[m])
    for q in np.array_split(np.flatnonzero(fold == k), 12):
        m = np.nonzero((e_[q] >= 0) & ran[q][..., None]); m = (q[m[0]],) + m[1:]; out[m] = 1 / (1 + np.exp(-X(m) @ wt))
o = np.argsort(-out, axis=-1, kind="stable"); np.savez(f"{D}/table.npz", e=np.take_along_axis(e_, o, -1), p=np.take_along_axis(out, o, -1).astype(np.float16))
need = np.zeros(7); new = R.transpose(0, 2, 1, 3); used_late = np.zeros(P, bool)
print("experts that the last 24 rows of the answer did not use: right names / all names, from a chance of"); names = ("0", "1", "2-3", "4-9", "10-19", "20-29", "30-39")
for b in range(7):
    g = good & (band == b)[None, None, :, None]; print(f"  layers {names[b]:6s}" + "  ".join(f"{c}: {(hit & g & (out >= c)).sum() / (g.any(-1)).sum():.2f} a row, {(hit & g & (out >= c)).sum() / max(1, (g & (out >= c)).sum()):.2f} right" for c in (.1, .2, .3, .5, .7)), flush=True)
