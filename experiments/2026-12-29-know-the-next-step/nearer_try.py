"""usage: nearer_try.py OUT_DIR    Which inputs, known when layer l's routes are, improve the guess of layer l + 1's experts. One held-back third of the prompts, every fourth layer; FITTED OFFLINE. Prints the share of a row's experts among the first six names.
  x       the router input of layer l (nearer.py)
  chose   which experts layer l has just chosen for the row, with their weights: a table of 384 x 384 a layer
  back    the router input of layer l - 1 too
  net     a net with one hidden layer on x and chose, in place of the linear map"""
from experts import *
def ways(l):
    x, b = inputs(l), inputs(l - 1); idx = lambda i: (i[:, 0], i[:, 1]); near1 = near[1][:, :, l + 1]
    def chose(i):
        s = score(true[idx(i)][:, l].float(), l); r = RT[i[:, 0], l, i[:, 1]]; g = s.gather(1, r); return torch.zeros((len(i), 2 * E), device=DEV).scatter_(1, r, 1.0).scatter_(1, r + E, g / g.sum(1, keepdim=True) * 6)
    feats = dict(x=lambda i: x[idx(i)].float() / 8, chose=chose, back=lambda i: b[idx(i)].float() / 8)
    a, h, t = (((alive & m[:, None]).nonzero()) for m in ((tfold != 0) & ~inner, (tfold != 0) & inner, tfold == 0)); t = t[t[:, 1] < 3]; Y = lambda i: (true[idx(i)][:, l + 1] - near1[idx(i)]).float()
    def hits(i, add): return (score(near1[idx(i)].float() + add, l + 1).topk(6).indices[..., None] == RT[i[:, 0], l + 1, i[:, 1]][:, None, :]).any(-1).float().mean().item()
    got = {"today": hits(t, 0)}
    for tag in (("x",), ("chose",), ("x", "chose"), ("x", "back"), ("x", "chose", "back")):
        X = lambda i: torch.cat([feats[k](i) for k in tag], 1); Xa, Ya = X(a), Y(a); m, my = Xa.mean(0), Ya.mean(0); err, pen, B = ridge(Xa - m, Ya - my, (.01, .03, .1, .3, 1., 3., 10.), (X(h) - m, Y(h) - my)); got["+".join(tag)] = hits(t, (X(t) - m) @ B + my); del Xa
    X = lambda i: torch.cat([feats["x"](i), chose(i)], 1); Xa = X(a); m = Xa.mean(0); start = got["x+chose"]
    for width, drop in ((512, .2), (1024, .4)):
        torch.manual_seed(0); net = torch.nn.Sequential(torch.nn.Dropout(drop), torch.nn.Linear(W + 2 * E, width), torch.nn.GELU(), torch.nn.Dropout(drop), torch.nn.Linear(width, E)).to(DEV); torch.nn.init.zeros_(net[-1].weight); torch.nn.init.zeros_(net[-1].bias); opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=.05); best = (0, None); turn = int(4000 * TURNS)
        yes = torch.zeros((len(a), E), device=DEV).scatter_(1, RT[a[:, 0], l + 1, a[:, 1]], 1.0); base_ = near1[idx(a)].float(); Xh, Xt = X(h) - m, X(t) - m; hot = torch.nn.Parameter(torch.tensor([4., 0.], device=DEV)); opt.add_param_group(dict(params=[hot]))
        for it in range(turn):
            for g in opt.param_groups: g["lr"] = 5e-4 * min(1, 2 * (1 - it / turn), (it + 1) / 100)
            i = torch.randint(len(a), (512,), device=DEV); net.train()
            with torch.enable_grad(): opt.zero_grad(); s = margin(score(base_[i] + net(Xa[i] - m), l + 1)); F.binary_cross_entropy_with_logits(s * hot[0].exp() + hot[1], yes[i]).backward(); opt.step()
            if it % 250 == 249:
                net.eval(); v = hits(h, net(Xh))
                if v > best[0]: best = (v, hits(t, net(Xt)))
        got[f"net {width}"] = best[1]
    return got
torch.set_grad_enabled(False); all_ = []
for l in range(2, 39, 4): all_.append(ways(l)); say(f"layer {l} -> {l + 1}:", " ".join(f"{k} {v:.3f}" for k, v in all_[-1].items())); torch.cuda.empty_cache()
say("mean:", " ".join(f"{k} {np.mean([a[k] for a in all_]):.4f}" for k in all_[0]))
