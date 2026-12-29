"""usage: sure.py    Is there a group of drafts that is right in 98% and more, by what the drafter gives and by how the request's last drafts did? Nothing of the engine changes: the logistic fits are offline, judged on the other folds' prompts.

Steps as the engine makes them (up to 5 drafts, a survival of 0.3 and more), from eight starting points in every answer. A row counts if its draft and all before it are right: that is what a judge has to know.
    chance   the engine's confidence with a scale and a shift by place
    and the last ones   also, of the same request: the last step's drafts all right, its share of right ones, the share among about the last 8 and 32 drafts, none right in the last step; each with the confidence too"""
from walk import *

c = conf_chance(); pol = Policy(c, .3); rows = []  # position, place, fold, code, right so far, features
for off in range(0, 40, 5):
    for a, first, m in ANSWERS:
        p, end = first + min(off, m - 40), first + m - 1; last, s8, s32, one = (1., 0.), .75, .75, 1.
        while p < end:
            most = min(5, end - p, int(n_rows[p]) - 1); k = int((survival(c, p, most) >= .3).sum()); good = min(k, int(ACC[p]))
            for j in range(k): rows.append((p, j, fold[p], code[p], j < ACC[p], j <= ACC[p], last[0], last[1], s8, s32, one))
            if k:
                last = (float(good == k), good / k); one = float(good > 0)
                for j in range(min(k, good + 1)): x = float(j < good); s8 += (x - s8) / 8; s32 += (x - s32) / 32
            p += 1 + good
V = np.array(rows, float); p, j = V[:, 0].astype(int), V[:, 1].astype(int); fo, co, ok, seen = V[:, 2].astype(int), V[:, 3] > 0, V[:, 4] > 0, V[:, 5] > 0; H = V[:, 6:] - V[:, 6:].mean(0)
print(f"{len(V)} rows with a draft, {ok.mean():.3f} of them right with all before them; {len(np.unique(p))} positions, {len(ANSWERS)} answers; drafts whose predecessors are right: {seen.sum()}, {ok[seen].mean():.3f} right")
base = c[p, j]; X = np.concatenate([np.eye(5)[j], base[:, None], (base * (j > 0))[:, None], H, H * base[:, None]], 1); more = np.zeros(len(V))
for f in range(FOLDS): t = seen & (fo != f); more[fo == f] = X[fo == f] @ fit_logistic(X[t], ok[t], 10.)
start = np.flatnonzero(j == 0); group = np.cumsum(j == 0) - 1
def row_chance(lo): s = np.log(sig(lo)); a = np.cumsum(s); return np.exp(a - (a[start] - s[start])[group])
for name, lo in (("chance", base), ("chance and the last ones", more)):
    q = row_chance(lo); print(f"\n{name}: AUC of a draft whose predecessors are right {auc(lo[seen], ok[seen]):.4f}, of a row {auc(q, ok):.4f} (prose {auc(q[~co], ok[~co]):.4f}, code {auc(q[co], ok[co]):.4f})")
    print("   rows from a chance on:   share of all rows   right (by fold)            of the wrong rows   | prose: share, right   code: share, right")
    for lo_ in (.99, .98, .97, .95, .9, .8, .6):
        s = q >= lo_; b = [ok[s & (fo == f)].mean() if (s & (fo == f)).any() else np.nan for f in range(FOLDS)]
        print(f"   {lo_:.2f}                     {s.mean():.3f}               {ok[s].mean() if s.any() else np.nan:.3f} ({' '.join(f'{x:.3f}' for x in b)})      {(s & ~ok).sum() / (~ok).sum():.3f}               | " + "   ".join(f"{s[k].mean():.3f}, {ok[s & k].mean() if (s & k).any() else np.nan:.3f}" for k in (~co, co)))
    o = np.argsort(-q); n = np.arange(1, len(o) + 1); share = np.cumsum(ok[o]) / n
    for want in (.98, .95): k = np.flatnonzero(share >= want); print(f"   the largest group, from the top, that is right in {want:.0%}: {(k[-1] + 1) / len(o) if len(k) else 0:.3f} of the rows, {(~ok[o[: k[-1] + 1 if len(k) else 0]]).sum() / (~ok).sum():.3f} of the wrong ones")
    print("   the rest by chance: " + "  ".join(f"{a}-{b}: {((q >= a) & (q < b)).mean():.3f} of the rows, {ok[(q >= a) & (q < b)].mean() if ((q >= a) & (q < b)).any() else np.nan:.3f} right" for a, b in ((.2, .4), (.4, .6), (.6, .8), (.8, .95))))
