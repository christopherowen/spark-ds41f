"""usage: partial.py OUT_DIR [LAYERS|all] [after]    What the experts in memory add to the guess of the next layer's experts. FITTED OFFLINE, three folds by prompt.
A layer's router input is also its experts' input, so with the checkpoint's weights each expert's output is computed here for every recorded row (without the rounding of the activations to 8 bits),
and with it the sum that is known while the missing experts are read. Missing: what the replayed pool did not hold at that position (held.npy). Guesses of layer l + 1:
  today    this layer's input under the next router, with its moving average of the error; fit: with the linear part of nearer.py
  sum      the same with the outputs of the shared expert and of the experts in memory; for a missing one its mean output times the row's weight for it. No attention.
  all      the same if none were missing: what the sum can give at best
  after    ESTIMATED: the next layer's true router input less the share of the missing experts' outputs that goes straight through, so attention has run on the partial result and only its reaction to the missing part is left out
With "after" only that guess is made, for all layers, without the fits of the sums. Writes near1+sum.npz (chances with the weight of the missing experts known), near1+after.npz, near2+sum.npz."""
from experts import *
only = [int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 and sys.argv[2] != "all" else list(range(L - 1)); FAST = sys.argv[3:] == ["after"]; cfg = json.load(open(f"{MODEL}/inference/config.json")); LIMIT, SCALE = cfg["swiglu_limit"], cfg["route_scale"]
say("gate", {k: cfg.get(k) for k in ("swiglu_limit", "route_scale", "gate_temp", "norm_topk_prob", "score_func", "moe_inter_dim")})
TABLE = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], device=DEV); two = lambda s: torch.exp2(s.view(torch.uint8).float() - 127)
files, buffer = {}, torch.empty(64 << 20, dtype=torch.uint8, pin_memory=True)  # every tensor goes to the GPU through this one buffer: 255 GB pass through
def head(f):
    if f not in files:
        with open(f"{MODEL}/{f}", "rb") as h: n = int.from_bytes(h.read(8), "little"); files[f] = json.loads(h.read(n)), 8 + n, os.open(f"{MODEL}/{f}", os.O_RDONLY)
    return files[f]
def raw(name):
    h, first, fd = head(index[name]); a, b = h[name]["data_offsets"]; assert os.preadv(fd, [memoryview(buffer.numpy())[:b - a]], first + a) == b - a
    t = buffer[:b - a].to(DEV).view(h[name]["shape"]); return t.view(torch.float8_e4m3fn) if h[name]["dtype"] == "F8_E4M3" else t
def ahead(names):
    for name in names: h, first, fd = head(index[name]); a, b = h[name]["data_offsets"]; os.posix_fadvise(fd, first + a, b - a, os.POSIX_FADV_WILLNEED)
def four(w, s): w = w.view(torch.uint8); return (TABLE[torch.stack([w & 15, w >> 4], -1).flatten(1).int()].view(w.shape[0], -1, 32) * two(s)[..., None]).flatten(1)
def eight(w, s): return w.float() * two(s).repeat_interleave(32, 0).repeat_interleave(32, 1)
def mlp(x, w1, w2, w3, g=1.0): return ((F.silu((x @ w1.T).clamp(max=LIMIT)) * (x @ w3.T).clamp(-LIMIT, LIMIT)) * g) @ w2.T
i = alive.nonzero(); n = len(i); P_, R_ = i[:, 0], i[:, 1]; f_, inner_ = tfold[P_], inner[P_]; first3 = R_ < 3
lost = torch.zeros((P, ROWS, L), dtype=torch.float16, device=DEV)  # the weight of a row's missing experts in layer T - 1
near["sum"], near["after"], near["2sum"] = (torch.zeros((P, ROWS, L, E), dtype=torch.float16, device=DEV) for _ in range(3)); table = {}
def hits(s, T, m=first3): return (score(s[m], T).topk(6).indices[..., None] == RT[P_[m], T, R_[m]][:, None, :]).any(-1).float().mean().item()
parts = lambda l, e: [f"layers.{main[l]}.ffn.experts.{e}.{w}.{k}" for w in ("w1", "w2", "w3") for k in ("weight", "scale")]
for l in only:
    x = inputs(l)[P_, R_].float(); r = RT[P_, l, R_]; lg = x @ gate[l].T; g = torch.sqrt(F.softplus(lg)).gather(1, r); g = g / g.sum(1, keepdim=True) * SCALE; gone = ~held[P_, l].gather(1, r)
    G1 = gate[l + 1] * norm[l + 1]; sh = [raw(f"layers.{main[l]}.ffn.shared_experts.{w}.{k}") for w in ("w1", "w2", "w3") for k in ("weight", "scale")]; w1, w2, w3 = eight(*sh[:2]), eight(*sh[2:4]), eight(*sh[4:]); shared = torch.cat([mlp(v, w1, w2, w3) for v in x.split(8192)])
    known, missing = shared.clone(), torch.zeros_like(shared); mean = torch.zeros((FOLDS, E, W), device=DEV); order = r.flatten().argsort(); ends = torch.bincount(r.flatten(), minlength=E).cumsum(0).tolist()
    for e in range(E):
        at = order[(ends[e - 1] if e else 0):ends[e]]; e % 16 == 0 and ahead([n_ for v in range(e, min(e + 32, E)) for n_ in parts(l, v)])
        if not len(at): continue
        w = [raw(n_) for n_ in parts(l, e)]; row, k = at // 6, at % 6; w1, w2, w3 = four(*w[:2]), four(*w[2:4]), four(*w[4:]); o = mlp(x[row], w1, w2, w3, g[row, k, None]); m = gone[row, k]
        known.index_add_(0, row[~m], o[~m]); missing.index_add_(0, row[m], o[m])
        for q in range(FOLDS): u = f_[row] != q; mean[q, e] = o[u].sum(0) / g[row, k][u].sum().clamp_min(1e-6)  # the output for a weight of 1
    miss = (g * gone).sum(1) / SCALE; lost[P_, R_, l + 1] = miss.half(); has = first3 & (miss > 0); full = known + missing; rms = full.square().mean().sqrt()
    y = inputs(l + 1)[P_, R_].float(); c_ = (((y / norm[l + 1].clamp_min(1e-3)) * full).sum() / full.square().sum())  # a first guess; the fit below gives the share that goes straight through
    base = near[1][P_, R_, l + 1].float(); Y = true[P_, R_, l + 1].float() - base; got = {}; out = {}
    U = None if FAST else torch.pca_lowrank(known[::3] / rms, q=512, niter=2)[2]; pens = []
    for name, guess in (("fit", None), ("sum", True), ("all", False)) if not FAST else ():
        out[name] = torch.zeros_like(Y); out["2" + name] = torch.zeros_like(Y); pens = []
        for q in range(FOLDS):
            if guess is None: X = x / 8
            else:
                S = full / rms if guess is False else known.clone()
                if guess: [S.addcmul_(mean[q][r[:, k]], (g[:, k] * gone[:, k])[:, None]) for k in range(6)]; S /= rms
                z_ = S @ G1.T; X = torch.cat([x / 8, z_ / z_.std() * 2, (S @ U) * 2], 1); del S, z_
            a, h, t = (f_ != q) & ~inner_, (f_ != q) & inner_, f_ == q; m = X[a].mean(0); goals = [("", Y)]
            if l + 2 < L and name != "all": goals.append(("2", true[P_, R_, l + 2].float() - near[2][P_, R_, l + 2].float()))
            for two_, Y_ in goals: my = Y_[a].mean(0); err, pen, B = ridge(X[a] - m, Y_[a] - my, (.03, .1, .3, 1.), (X[h] - m, Y_[h] - my)); pens.append(pen); out[two_ + name][t] = (X[t] - m) @ B + my
            del X
        got[name] = hits(base + out[name], l + 1), hits(base + out[name], l + 1, has)
        if l + 2 < L and name != "all": b2 = near[2][P_, R_, l + 2].float(); got["2" + name] = hits(b2 + out["2" + name], l + 2), hits(b2 + out["2" + name], l + 2, has)
    # the straight share: least squares of the next input on this input and the full sum, one number for the sum
    n1 = norm[l + 1].clamp_min(1e-3); A_ = torch.stack([(x / norm[l].clamp_min(1e-3)).flatten()[::7], (full / rms).flatten()[::7]], 1).double(); s_ = torch.linalg.solve(A_.T @ A_, A_.T @ (y / n1).flatten()[::7].double())[1].item(); del A_
    aft = (y - s_ * n1 * missing / rms) @ gate[l + 1].T; got["today"] = hits(base, l + 1), hits(base, l + 1, has); got["after"] = hits(aft, l + 1), hits(aft, l + 1, has)
    if not FAST: near["sum"][P_, R_, l + 1] = (base + out["sum"]).half()
    near["after"][P_, R_, l + 1] = aft.half()
    if l + 2 < L and not FAST: near["2sum"][P_, R_, l + 2] = (near[2][P_, R_, l + 2].float() + out["2sum"]).half()
    table[l] = got; say(f"layer {l} -> {l + 1}: rows with a missing expert {has.sum() / first3.sum():.2f}, their missing weight {miss[has].mean():.2f}, straight share {s_:.3f}, penalties {sorted(set(pens))} |", " ".join(f"{k} {v[0]:.3f} ({v[1]:.3f})" for k, v in got.items())); del x, y, known, missing, full, shared; torch.cuda.empty_cache()
say("mean of", len(table), "layers, all rows (rows with a missing expert):", " ".join(f"{k} {np.mean([t[k][0] for t in table.values() if k in t]):.4f} ({np.mean([t[k][1] for t in table.values() if k in t]):.4f})" for k in table[only[0]]))
if len(only) == L - 1:
    np.save(f"{OUT}/lost.npy", lost.cpu().numpy()); plain = numbers
    def numbers(kind, p, r, T):
        """plain, and for the partial sum the weight that was missing in it."""
        return torch.cat([plain(kind, p, r, T), *((v * lost[p, r, T].float())[:, None, None].expand(-1, E, 1).clamp(max=3) for v in (3., 12.))], -1)
    import experts; experts.numbers = numbers; fit_kind("near1+after", ("after",), 1)
    if not FAST: fit_kind("near1+sum", ("sum",), 1); experts.numbers = plain; fit_kind("near2+sum", ("2sum",), 2)
    say("written")
