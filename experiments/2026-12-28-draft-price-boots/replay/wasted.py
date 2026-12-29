"""Steps in which no draft is verified: how many, and what skipping the drafter there would bring if known before drafting (bound), and by simple signs."""
from many import *
CUT = {"prose": .30, "code": .27}
def run(kind):
    X, y, n0, n = [], [], 0, 0
    for a in A:
        if a["name"] == "warm" or ("code" in a["name"]) != (kind == "code"): continue
        p = 0; hist = []
        while p < len(a["ix"]):
            s = a["ix"][p]; sv = SV[s][:a["nd"][p]]; k = int((sv >= CUT[kind]).sum()); good = min(k, a["acc"][p]); n += 1; n0 += k == 0
            if len(hist) >= 4: X.append([hist[-1][0], hist[-1][1], np.mean([h[0] for h in hist[-4:]]), np.mean([h[2] for h in hist[-4:]]), hist[-1][2]]); y.append(k == 0)
            hist.append((k, good, float(k == 0))); p += 1+good
    return n0/n, np.array(X), np.array(y)
def auc(s, y): o = np.argsort(np.argsort(s)); return (o[y].mean()-(y.sum()-1)/2)/(~y).sum()
for kind in CUT:
    f, X, y = run(kind); print(kind, "steps without a verified draft", round(f, 3), "bound on the gain", f"{100*f*6.3/115:.2f}%", "AUC of signs from earlier steps", [round(max(auc(X[:, j]+1e-9*np.arange(len(y)), y), 1-auc(X[:, j]+1e-9*np.arange(len(y)), y)), 3) for j in range(X.shape[1])], len(y))
