"""usage: seen.py OUT.npz RIGHT.npz LAYERS    What the router inputs of layer l show of a draft during the step. FITTED OFFLINE, three folds by prompt.
  lens        the row before the draft: its input there -> the model's last state (each number scaled, plus a linear map whose penalty pulls it to nothing), and with it the scores of the drafter's short list
  with drafter  the same scores and the drafter's own, weighed together: a chance for each token of the list
  net         a small net on the input of the row before the draft and of the draft's own row, on top"""
from drafts import *
SIZE = 256; last = target.float(); src = np.flatnonzero(follows); inner = ask[src] % 7 == 3; usable = j_ < 6; base_s = torch.from_numpy(np.load(sys.argv[2])["numbers"][p_, j_]).numpy().astype(float); head_f = head.float(); ok_ = learn & usable
def weights(prior, lens, where, rounds=200):
    """Two weights and nothing else: softmax(a x drafter + b x lens) says the text's token best."""
    w = torch.tensor([1., .5], device=DEV, requires_grad=True); opt = torch.optim.LBFGS([w], max_iter=60, line_search_fn="strong_wolfe")
    def f(): opt.zero_grad(); v = F.cross_entropy(w[0] * prior + w[1] * lens, where); v.backward(); return v
    with torch.enable_grad(): opt.step(f)
    return w.detach()
torch.set_grad_enabled(False); net_fit_ = torch.enable_grad()(net_fit)
for l in (int(v) for v in sys.argv[3].split(",")):
    x = inputs(l); plain, both = np.zeros((len(y), 5)), np.zeros((len(y), 5)); pens, ws, share = [], [], []
    for k in range(FOLDS):
        a, h = src[(fold[src] != k) & ~inner], src[(fold[src] != k) & inner]; f = lambda i: x[at_(i), 0].float(); g = lambda i: last[at_(i + 1)]; A, B_ = f(a), g(a); m, mb = A.mean(0), B_.mean(0); A, B_ = A - m, B_ - mb
        scale = (A * B_).sum(0) / (A * A).sum(0).clamp_min(1e-6); H, Hb = f(h) - m, g(h) - mb
        err, pen, B = ridge(A, B_ - A * scale, (.3, 1., 3., 10., 30., 100., 300.), (H, Hb - H * scale)); pens.append(pen); share.append(round(1 - err / float((Hb ** 2).mean()), 3))
        _, _, V = torch.svd_lowrank(A @ B, q=min(SIZE + 32, len(a), W), niter=4); V = V[:, :SIZE]; down = B @ V  # the map, of rank 256
        def lens(i): xx = x[tp[i], tj[i]].float() - m; z_ = xx * scale + (xx @ down) @ V.T + mb; return torch.einsum("nd,nkd->nk", z_, head_f[LIST[i]])
        fitrows = at_(np.flatnonzero(ok_ & (f_ != k) & (q_ % 7 == 3))); fitrows = fitrows[WHERE[fitrows] >= 0]; w = weights(PRIOR[fitrows], torch.cat([lens(i) for i in fitrows.split(1024)]), WHERE[fitrows]); ws.append([round(float(v), 2) for v in w])
        for i in at_(np.flatnonzero(usable & (f_ == k))).split(1024):
            s = lens(i); n = i.cpu().numpy(); lp = s.log_softmax(-1).clamp_min(-50); plain[n] = weigh(lp, lp[:, 0]); lp = (w[0] * PRIOR[i] + w[1] * s).log_softmax(-1).clamp_min(-50); both[n] = weigh(lp, lp[:, 0])
    for tag, v in ((" lens", plain), ("", both)):
        s = fitted(np.concatenate([numbers, base_s[:, None], v * usable[:, None]], 1)); s = np.where(usable, s, base_s); keep(f"layer {l}{tag}", s); report(f"layer {l}{tag or ', with drafter'}", s, f"penalties {pens}, explained {share}, weights {ws}")
    row = lambda i, d: x[tp[i], (tj[i] + d).clamp_max(5)] * ((tj[i] + d) < 6)[:, None]
    EXTRA.update(before_row=lambda i: row(i, 0), own_row=lambda i: row(i, 1))
    s = keep(f"layer {l} net", np.where(usable, net_fit_(out[f"layer {l}"], ("before_row", "own_row", "token"), 64, .3, .1), base_s)); report(f"layer {l}, and a net on both rows", s, f"{3 * W * 64 * 2 / 2**20:.1f} MiB"); del x; torch.cuda.empty_cache()
