"""usage: nearer.py OUT_DIR [RANK]    The look-ahead with a fitted part. FITTED OFFLINE, three folds by prompt.
The engine scores layer l + d with that layer's router on layer l's input, plus a moving average of the error. What layer l's own experts and the attention between add is missing in it; here a linear map of low rank from the same input gives its part that is linear in it.
Cost in the engine: two products a layer and row, 5,120 x RANK and RANK x 384. Writes near1+fit.npz, near2+fit.npz."""
from experts import *
RANK = int(sys.argv[2]) if len(sys.argv) > 2 else 64
def hit(s, l): i = alive[:, :3].nonzero(); return (score(s[i[:, 0], i[:, 1], l].float(), l).topk(6).indices[..., None] == RT[i[:, 0], l, i[:, 1]][:, None, :]).any(-1).float().mean().item()
for d in (1, 2):
    better = torch.zeros((P, ROWS, L, E), dtype=torch.float16, device=DEV); was, now, full, pens = [], [], [], []
    for l in range(L - d):
        x = inputs(l); got = torch.zeros((P, ROWS, E), device=DEV); whole = got.clone()
        for k in range(FOLDS):
            a, h = (((alive & ((tfold != k) & (inner == v))[:, None]).nonzero()) for v in (False, True)); X = lambda i: x[i[:, 0], i[:, 1]].float() / 8; Y = lambda i: (true[i[:, 0], i[:, 1], l + d] - near[d][i[:, 0], i[:, 1], l + d]).float()
            Xa, Ya = X(a), Y(a); m, my = Xa.mean(0), Ya.mean(0); err, pen, B = ridge(Xa - m, Ya - my, (.01, .03, .1, .3, 1., 3., 10.), (X(h) - m, Y(h) - my)); pens.append(pen)
            _, _, V = torch.svd_lowrank((Xa - m) @ B, q=min(RANK + 16, E, W), niter=4); V = V[:, :RANK]; down = B @ V
            for i in (tfold == k).nonzero()[:, 0].split(2048): z_ = x[i].float() / 8 - m; got[i] = (z_ @ down) @ V.T + my; whole[i] = z_ @ B + my
        better[:, :, l + d] = (near[d][:, :, l + d].float() + got).half(); was.append(hit(near[d], l + d)); now.append(hit(better, l + d)); keep_ = better[:, :, l + d].clone(); better[:, :, l + d] = (near[d][:, :, l + d].float() + whole).half(); full.append(hit(better, l + d)); better[:, :, l + d] = keep_; del x
    f = lambda v: " ".join(f"{np.mean(v[i:i + 8]):.3f}" for i in range(0, len(v), 8))
    say(f"{d} ahead, a row's experts among the first six: {np.mean(was):.4f} -> rank {RANK} {np.mean(now):.4f}, full rank {np.mean(full):.4f}; by eight layers {f(was)} -> {f(now)}; penalties {sorted(set(pens))}, {(W + E) * RANK * 2 * (L - d) / 2**20:.0f} MiB")
    near[f"{d}fit"] = better; fit_kind(f"near{d}+fit", (f"{d}fit",), d)
    if d == 1: fit_kind("near1+fit+old", ("1fit", 1), 1)
say("written")
