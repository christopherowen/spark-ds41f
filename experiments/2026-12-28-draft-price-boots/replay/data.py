import numpy as np
def load(name="all.npz"):
    z = np.load(name); return {k: z[k] for k in z.files}
def answers(d):
    """Per answer: steps at successive positions with accepted count; text."""
    out = []
    for i, name in enumerate(d["names"]):
        ix = np.flatnonzero(d["ask"] == i)
        if not len(ix): out.append(None); continue
        at = d["at"][ix]; _, u = np.unique(at, return_index=True); ix = ix[u]; at = at[u]
        k = 1
        while k < len(at) and at[k] == at[k-1] + 1: k += 1
        ix = ix[:min(k, 255)]; text = d["ids"][ix, 0]
        nd = np.zeros(len(ix), int); acc = np.zeros(len(ix), int)
        for p, s in enumerate(ix):
            m = min(d["n"][s] - 1, 5, len(text) - 1 - p); nd[p] = m
            ok = d["ids"][s, 1:1+m] == text[p+1:p+1+m]
            acc[p] = m if ok.all() else int(np.argmin(ok))
        out.append(dict(name=str(name), ix=ix, text=text, nd=nd, acc=acc))
    return out
def logit(p): p = np.clip(p, 1e-6, 1-1e-6); return np.log(p/(1-p))
