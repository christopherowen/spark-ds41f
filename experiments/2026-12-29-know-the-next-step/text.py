"""The unpacked recording without a GPU: positions, the drafts that are right, prose or code, three folds by prompt."""
import os
import numpy as np
DATA, L, E, FOLDS = os.environ.get("DATA", "/data"), 40, 384, 3
z = np.load(f"{DATA}/steps.npz"); S = {k: z[k] for k in z.files if not k.startswith(("pre_", "prompt_"))}
ask, at, ids, conf, routes, n_rows = S["ask"], S["at"], S["ids"], S["conf"], S["routes"], S["n"]
P = len(ask)
follows = np.zeros(P, bool); follows[:-1] = (ask[1:] == ask[:-1]) & (at[1:] == at[:-1] + 1)  # the next recorded position is the next of the text
run = np.zeros(P, int)
for p in range(P - 2, -1, -1): run[p] = run[p + 1] + 1 if follows[p] else 0
right = np.zeros((P, 7), bool); known = np.zeros((P, 7), bool)  # draft j + 1 and all before it are the text's tokens; the text is known and all drafts before it are right
for j in range(7):
    ok = (run >= j + 1) & (n_rows >= j + 2); q = np.flatnonzero(ok); right[q, j] = ids[q, j + 1] == ids[q + j + 1, 0]
    known[:, j] = ok & right[:, :j].all(1)
right = np.logical_and.accumulate(right, 1)
names = [str(n) for n in S["names"]]; questions = [str(q) for q in S["questions"]]
CODE = ("write a python", "write a rust", "write a go ", "function", "script", "class", "sql", "dockerfile", "makefile", "regular expression", "css", "terraform", "kubernetes", "component", "middleware", "github actions", "c program", "java", "regex", "yaml", "query")
is_code = np.array([n.endswith("code") or (n == "fit" and any(w in q.lower() for w in CODE)) for n, q in zip(names, questions)])
fold_of = np.zeros(len(names), int)
for kind in (False, True):
    i = np.flatnonzero(is_code == kind); fold_of[i] = np.arange(len(i)) % FOLDS
fold, code = fold_of[ask], is_code[ask]
def auc(score, y):
    """Chance that a right one is above a wrong one."""
    score, y = np.asarray(score, float), np.asarray(y, bool); o = np.argsort(score, kind="stable"); s = score[o]; r = np.empty(len(s))
    _, a, n = np.unique(s, return_index=True, return_counts=True); r[o] = np.repeat(a + (n + 1) / 2, n)
    k = y.sum(); return (r[y].sum() - k * (k + 1) / 2) / max(1, k * (len(y) - k))
logit = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
def fit_logistic(X, y, pen=1.0, rounds=30):
    w = np.zeros(X.shape[1])
    for _ in range(rounds):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -40, 40))); step = np.linalg.solve((X * np.maximum(p * (1 - p), 1e-6)[:, None]).T @ X + pen * np.eye(len(w)), X.T @ (p - y) + pen * w); w -= step
        if abs(step).max() < 1e-7: break
    return w
def conf_chance():
    """[position, 7] log odds of each draft given that those before it are right: the engine's confidence with a scale and a shift by place, from the other folds' prompts."""
    c = logit(conf[:, :7]); out = np.zeros((P, 7))
    X = lambda p, j: np.concatenate([np.eye(7)[j], c[p, j][:, None], (c[p, j] * (j > 0))[:, None]], 1)
    for k in range(FOLDS):
        p, j = np.nonzero(known & (fold != k)[:, None]); w = fit_logistic(X(p, j), right[p, j]); p, j = np.nonzero(np.repeat((fold == k)[:, None], 7, 1)); out[p, j] = X(p, j) @ w
    return out
