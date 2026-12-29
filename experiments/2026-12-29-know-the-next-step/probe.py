"""usage: probe.py OUT.npz RIGHT.npz LAYERS    What a draft's own row shows of it partway through the step. FITTED OFFLINE, three folds by prompt.
A linear score on the router input of layer l of the draft's own row (the row before it adds nothing: layers 4 and 8, 0.9014 and 0.9055 with it, 0.9019 and 0.9065 without), on top of what is known before the step (a ridge logistic fit, its penalty chosen on other prompts), then stacked with the scores of the earlier layers of the list.
In the engine: one product of a row with 5,120 numbers at each such layer, 10 KiB."""
from drafts import *
torch.set_grad_enabled(False); base_s = np.load(sys.argv[2])["numbers"][p_, j_].astype(float); usable = j_ < 5; ok_ = learn & usable; off = torch.from_numpy(base_s).to(DEV); yy = ty.double(); before_scores = []
def newton(X, i, held, pens, steps=4):
    """Ridge logistic with the offset, the penalty by the loss on ``held``."""
    best = None
    for pen in pens:
        w = torch.zeros(X.shape[1], device=DEV, dtype=torch.float64); G = None
        for _ in range(steps):
            p = torch.sigmoid(off[i] + (X[i] @ w.float()).double()); g = X[i].T.double() @ (yy[i] - p) - pen * len(i) * w
            if G is None: h = (p * (1 - p)).float().clamp_min(1e-3); G = torch.linalg.cholesky(((X[i] * h[:, None]).T @ X[i]).double() + pen * len(i) * torch.eye(X.shape[1], device=DEV, dtype=torch.float64))
            w = w + torch.cholesky_solve(g[:, None], G)[:, 0]
        loss = F.binary_cross_entropy_with_logits(off[held] + (X[held] @ w.float()).double(), yy[held]).item()
        if best is None or loss < best[0]: best = (loss, pen, w.float())
        else: break
    return best
for l in (int(v) for v in sys.argv[3].split(",")):
    x = inputs(l); s = np.zeros(len(y)); pens = []; which = {}
    for tag, rows in (("own row", (1,)),):
        s = np.zeros(len(y)); pens = []
        X = torch.cat([x[tp, (tj + d).clamp_max(5)].float() for d in rows], 1); a_ = at_(ok_); m, sd = X[a_].mean(0), X[a_].std(0).clamp_min(1e-4); X = ((X - m) / sd).clamp_(-8, 8); X /= X.shape[1] ** .5
        for k in range(FOLDS):
            a, h, b = (at_(np.flatnonzero(v)) for v in (ok_ & (f_ != k) & (q_ % 7 != 3), ok_ & (f_ != k) & (q_ % 7 == 3), usable & (f_ == k)))
            loss, pen, w = newton(X, a, h, (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5)); pens.append(pen); s[b.cpu().numpy()] = (X[b] @ w).cpu().numpy()
        del X; which[tag] = s; t = np.where(usable, fitted(np.concatenate([numbers, base_s[:, None], s[:, None]], 1)), base_s); report(f"layer {l}, {tag}", t, f"penalties {pens}")
        keep(f"layer {l}", t)
    before_scores += [which["own row"]]; t = np.where(usable, fitted(np.concatenate([numbers, base_s[:, None], np.stack(before_scores, 1)], 1)), base_s); keep(f"layer {l} and before", t); report(f"layer {l} and the layers before it", t); del x; torch.cuda.empty_cache()
