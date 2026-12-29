"""usage: token_table.py NAMES_DIR    Does a token's own past say which experts its next row uses? Nothing is fitted: for every token, how often its rows used each expert, from the other answers only (an answer never counts for itself).
Prints, by layer, the share of a row's experts among the first six names: by the table, by how common an expert is, by the engine's look-ahead one and two layers ahead, and by look-ahead and table together (one weight for each, fitted on the other folds)."""
import sys
from text import *
D = sys.argv[1]; RO = 6; rng = np.random.default_rng(0)
R = routes[:, :, :RO].astype(np.int64); alive = R[:, :, :, 0] >= 0  # [position, layer, row]
use0 = np.zeros((P, L, E), np.uint8); p, l = np.nonzero(alive[:, :, 0]); np.put_along_axis(use0[p, l], R[p, l, 0], 1, 1); x = np.zeros((len(p), E), np.uint8); np.put_along_axis(x, R[p, l, 0], 1, 1); use0[p, l] = x; del x
tokens, where = np.unique(ids[:, 0], return_inverse=True); order = np.argsort(where, kind="stable"); start = np.searchsorted(where[order], np.arange(len(tokens) + 1)); index = {int(t): i for i, t in enumerate(tokens)}
prior = np.stack([use0[fold != k].mean(0) for k in range(FOLDS)])  # an expert's share of the rows of the other folds
near = {n: np.load(f"{D}/{n}.npz") for n in ("near1", "near2")}
near = {n: (v["e"].astype(np.int64), v["p"].astype(np.float32)) for n, v in near.items()}
rows = []  # (position, row): every verified row whose token is known
pr, rr = np.nonzero(alive[:, 20]); pick = rng.permutation(len(pr))[:9000]; pr, rr = pr[pick], rr[pick]
A = 2.0; BINS = ((0, 0), (1, 2), (3, 9), (10, 10 ** 9)); hit = {}; n_seen = np.zeros(len(pr), int); FEAT = []
def top6(s, y): i = np.argpartition(-s, 6, axis=1)[:, :6]; return np.take_along_axis(y, i, 1).sum(1) / 6
for a, (q, r) in enumerate(zip(pr, rr)):
    i = index.get(int(ids[q, r])); past = order[start[i]:start[i + 1]] if i is not None else np.empty(0, int); past = past[ask[past] != ask[q]]; n_seen[a] = len(past); f = prior[fold[q]]
    t = (use0[past].sum(0) + A * f) / (len(past) + A); y = np.zeros((L, E), np.uint8); np.put_along_axis(y, R[q, :, r], 1, 1); b = next(k for k, (lo, hi) in enumerate(BINS) if lo <= len(past) <= hi)
    full = {}
    for n, (e, c) in near.items(): v = np.full((L, E), 1e-3, np.float32); np.put_along_axis(v, e[q, r], np.maximum(c[q, r], 1e-3), 1); full[n] = v
    s = {"table": t, "common": f, "near1": full["near1"], "near2": full["near2"], "near1 x table": logit(full["near1"]) + .5 * (logit(t) - logit(f)), "near2 x table": logit(full["near2"]) + .5 * (logit(t) - logit(f))}
    for n, v in s.items(): hit.setdefault((n, b), []).append(top6(v, y))
    if a % 6 == 0:
        i = rng.integers(0, E, (L, 3)); i = np.concatenate((near["near2"][0][q, r], i), 1); FEAT.append(np.stack([np.take_along_axis(v, i, 1) for v in (logit(full["near2"]), logit(t) - logit(f), logit(f), np.broadcast_to(np.minimum(len(past), 10) / 10., (L, E)), y.astype(float))], -1)[2:].reshape(-1, 5)); FEAT[-1] = np.concatenate((FEAT[-1], np.full((len(FEAT[-1]), 1), fold[q])), 1)
print("rows", len(pr), "| the token's rows in other answers:", {f"{lo}-{hi}": f"{np.mean((n_seen >= lo) & (n_seen <= hi)):.2f}" for lo, hi in BINS})
G = {"0": slice(0, 1), "1-3": slice(1, 4), "4-9": slice(4, 10), "10-19": slice(10, 20), "20-29": slice(20, 30), "30-39": slice(30, 40), "2-39": slice(2, 40)}
print(f"{'':34s}" + "".join(f"{g:>8s}" for g in G))
for b, (lo, hi) in enumerate(BINS):
    for n in ("common", "table", "near1", "near1 x table", "near2", "near2 x table"):
        v = np.array(hit[n, b]); print(f"seen {lo}-{hi if hi < 1e6 else ''} {n:22s}".ljust(34) + "".join(f"{v[:, g].mean():8.3f}" for g in G.values()), flush=True)
F = np.concatenate(FEAT); Y = F[:, 4]; k = F[:, 5]
for name, c in (("near2 alone", [0]), ("near2 and how common", [0, 2]), ("near2, how common, table", [0, 1, 2]), ("the same, table x how often seen", [0, 1, 2, 3])):
    X = np.concatenate((np.ones((len(F), 1)), F[:, c]), 1)
    if 3 in c: X = np.concatenate((X, F[:, 1:2] * F[:, 3:4]), 1)
    out = np.zeros(len(F))
    for f in range(FOLDS): w = fit_logistic(X[k != f], Y[k != f]); out[k == f] = X[k == f] @ w
    ch = 1 / (1 + np.exp(-out)); line = []
    for cut in (.2, .3, .5, .7, .9): m = ch >= cut; line.append(f"{cut}: {Y[m].sum() / Y.sum():.3f} / {Y[m].mean():.3f}")
    print(f"{name:34s} AUC {auc(out, Y):.4f} | from a chance of, found / right  " + "  ".join(line), flush=True)
