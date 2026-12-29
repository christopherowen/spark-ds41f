"""usage: names.py OUT_DIR [RANK]    Which experts a row will use, FITTED OFFLINE, three folds by prompt (every number is for prompts the fit has not seen).
  near     the next layer's router on this layer's input, with a moving average of its error: what the engine does (no fit), one to three layers ahead
  far      named before the step starts: a linear map of low rank from the drafter's states at the row and before it, the row's token and the model's last state to the router scores of all 40 layers
  both     near and far together, by a small net on the margins of the two, the last row's experts, and the use so far
Judged on experts that are not in memory. Writes for each kind the 16 likeliest experts of every row and layer with their chance: KIND.npz with e, p [position, row, 40, 16]."""
from common import *
OUT, RANK = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 256
torch.set_grad_enabled(False); os.makedirs(OUT, exist_ok=True)
main = sorted({int(k.split(".")[1]) for k in index if k.startswith("layers.") and k.endswith(".ffn.gate.weight")}); assert len(main) == L, len(main)
gate, bias, norm = (torch.stack([tensor(f"layers.{l}.{k}").float() for l in main]).to(DEV) for k in ("ffn.gate.weight", "ffn.gate.bias", "ffn_norm.weight"))
def scaled(l, d): p, n = norm[l], norm[l + d]; return gate[l + d] * torch.where(p.abs() >= 1e-3, (n / p).clamp(-8, 8), torch.ones_like(n))
def score(lg, T): return torch.sqrt(torch.where(lg > 20, lg, F.softplus(lg))) + bias[T]
def margin(s): v = s.topk(7).values; return s - (v[..., 5:6] + v[..., 6:7]) / 2
ROWS, TURN = 6, int(3000 * TURNS)
alive = at_((routes[:, 0, :ROWS, 0] >= 0)); held = at_(np.unpackbits(np.load(f"{DATA}/held.npy"), axis=2).astype(bool)); tfold = at_(fold); inner = at_(ask % 7 == 3); RT = at_(routes[:, :, :ROWS].astype(np.int64))

# --- the true router scores, and the engine's look-ahead
true = torch.empty((P, ROWS, L, E), dtype=torch.float16, device=DEV); near = {d: torch.zeros((P, ROWS, L, E), dtype=torch.float16, device=DEV) for d in (1, 2, 3)}
for l in range(L):
    x = inputs(l)
    for i in torch.arange(P, device=DEV).split(2048):
        xf = x[i].float(); true[i, :, l] = (xf @ gate[l].T).half()
        for d in near:
            if l + d < L: near[d][i, :, l + d] = (xf @ scaled(l, d).T).half()
    del x
own = np.mean([(score(true[::7, :, T].float(), T).topk(6).indices[..., None] == RT[::7, T][..., None, :]).any(-1)[alive[::7]].float().mean().item() for T in range(0, L, 5)]); say("a layer's own router gives its routes:", round(own, 4))
for d in near:  # the moving average of the error, learned position by position from the rows a step usually runs
    err = torch.stack([((true[:, r] - near[d][:, r]).float() * alive[:, r, None, None]) for r in range(3)]).sum(0) / alive[:, :3].sum(1).clamp_min(1)[:, None, None]
    c = torch.zeros((L, E), device=DEV)
    for p in range(P): e = err[p].clone(); near[d][p] += c.half(); c += .3 * (e - c)
    near[d][:, :, :d] = 0; del err
say("the look-ahead is rebuilt")

# --- what the engine knows without a fit: the last row that ran, and the use so far in this answer
last = torch.zeros((P, L, E), dtype=torch.bool, device=DEV); late = torch.zeros((P, L, E), dtype=torch.float16, device=DEV); u = torch.zeros((L, E), device=DEV); one = torch.zeros((L, E), device=DEV)
for p in range(P):
    if p and ask[p] != ask[p - 1]: u.zero_(); one.zero_()
    last[p] = one > 0; late[p] = u.half(); one = torch.zeros((L, E), device=DEV).scatter_(1, RT[p, :, 0], 1.0); u = u * .5 ** (1 / 16) + one
prior = torch.stack([torch.zeros((L, E), device=DEV).scatter_add_(1, RT[tfold != k][:, :, 0].transpose(0, 1).flatten(1), torch.ones((L, int((tfold != k).sum()) * 6), device=DEV)) / max(1, int((tfold != k).sum())) for k in range(FOLDS)])

class Chance(torch.nn.Module):
    """From the numbers of one expert for one row: the log odds that the row uses it."""
    def __init__(s, n): super().__init__(); s.a = torch.nn.Linear(n, 32); s.layer = torch.nn.Embedding(L, 32); s.b = torch.nn.Linear(32, 32); s.c = torch.nn.Linear(32, 1)
    def forward(s, x, T): return s.c(F.gelu(s.b(F.gelu(s.a(x) + s.layer(T)))))[..., 0]
def numbers(kind, p, r, T):
    """[n, 384, k] for rows (p, r) of layer T."""
    got = []
    for name in kind:
        if name == "use": got += [last[p, T].float(), torch.log1p(late[p, T].float()), torch.log(prior[tfold[p], T] + 1e-3) / 3]; continue
        m = margin(score((far if name == "far" else near[name])[p, r, T].float(), T)); got += [(m * 10).clamp(-6, 6), (m * 10).clamp(-1.5, 1.5), (m * 3).clamp(-6, 6)]
    return torch.stack(got, -1)
rng = torch.Generator(device=DEV).manual_seed(0)
def fit_kind(tag, kind, first, dense=False):
    """first: the first layer this kind can name."""
    P16, E16 = np.zeros((P, ROWS, L, 16), np.float16), np.full((P, ROWS, L, 16), -1, np.int16); bins = np.zeros((20, 3)); six = [0, 0]; n_in = numbers(kind, torch.zeros(1, dtype=torch.long, device=DEV), torch.zeros(1, dtype=torch.long, device=DEV), first).shape[-1]
    by = np.zeros((L, 4))
    every = np.lib.format.open_memmap(f"{OUT}/{tag}-all.npy", "w+", np.uint8, (P, ROWS, L, E)) if dense else None  # every expert's chance x 255, for the choice of victims
    for k in range(FOLDS):
        torch.manual_seed(k); net = Chance(n_in).to(DEV); opt = torch.optim.AdamW(net.parameters(), lr=3e-3); pr = (alive & (tfold != k)[:, None]).nonzero()
        with torch.enable_grad():
            for it in range(TURN):
                for g in opt.param_groups: g["lr"] = 3e-3 * min(1, 2 * (1 - it / TURN))
                T = int(torch.randint(first, L, (1,), device=DEV, generator=rng)); i = pr[torch.randint(len(pr), (256,), device=DEV, generator=rng)]; x = numbers(kind, i[:, 0], i[:, 1], T); y = torch.zeros((256, E), device=DEV).scatter_(1, RT[i[:, 0], T, i[:, 1]], 1.0); w = ~held[i[:, 0], T]
                opt.zero_grad(); (F.binary_cross_entropy_with_logits(net(x, torch.full((256, E), T, device=DEV)), y, reduction="none") * w).sum().div(w.sum()).backward(); opt.step()
        for T in range(first, L):
            for i in (tfold == k).nonzero()[:, 0].split(1024):
                for r in range(ROWS):
                    q = net(numbers(kind, i, torch.full_like(i, r), T), torch.full((len(i), E), T, device=DEV)).sigmoid(); every is not None and every.__setitem__((i.cpu().numpy(), r, T), (q * alive[i, r, None] * 255).round().byte().cpu().numpy()); y = torch.zeros_like(q, dtype=torch.bool).scatter_(1, RT[i, T, r].clamp_min(0), True) & alive[i, r, None]; absent = ~held[i, T] & alive[i, r, None]
                    v = torch.where(held[i, T], -1.0, q).topk(16); E16[i.cpu().numpy(), r, T] = torch.where(v.values > 0, v.indices, -1).cpu().numpy(); P16[i.cpu().numpy(), r, T] = v.values.clamp_min(0).cpu().numpy()
                    if r < 3:
                        six[0] += (y & (q >= q.topk(6).values[:, -1:])).sum().item(); six[1] += y.sum().item(); b = (q[absent] * 20).long().clamp_max(19); bins[:, 0] += torch.bincount(b, minlength=20).cpu().numpy(); bins[:, 1] += torch.bincount(b, y[absent].float(), minlength=20).cpu().numpy(); bins[:, 2] += torch.bincount(b, q[absent], minlength=20).cpu().numpy()
                        a = absent & (q >= .5); by[T] += (a.sum().item(), (a & y).sum().item(), (absent & y).sum().item(), 0)
    np.savez(f"{OUT}/{tag}.npz", e=E16, p=P16); up = bins[::-1].cumsum(0)[::-1]; total = bins[:, 1].sum()
    say(f"{tag:12s} of a row's experts among its first six {six[0] / six[1]:.3f}; of the missing ones named / right from a chance of", "; ".join(f"{lo / 20:.1f}: {up[lo, 1] / total:.2f} / {up[lo, 1] / max(1, up[lo, 0]):.2f}" for lo in (2, 4, 6, 10, 14)),
        "; by layers, from 0.5:", " ".join(f"{lo}-{lo + 7}: {by[lo:lo + 8, 1].sum() / max(1, by[lo:lo + 8, 2].sum()):.2f}/{by[lo:lo + 8, 1].sum() / max(1, by[lo:lo + 8, 0].sum()):.2f}" for lo in range(0, L, 8)))
for tag, kind, first in (("near1", (1,), 1), ("near2", (2,), 2), ("near3", (3,), 3)): fit_kind(tag, kind, first)
open(f"{OUT}/near.done", "w").close()

# --- far: the states before the step -> the scores of all layers
state = bf(np.load(f"{DATA}/state.npy")); target = bf(np.load(f"{DATA}/target.npy")); emb = tensor("embed.weight")[torch.from_numpy(ids[:, :ROWS].clip(0))].to(DEV).to(torch.bfloat16)
def features(p, r):
    """[n, 4 x width + rows]: the model's last state, the drafter's state before the row's token (none for row 0), the drafter's state at it, the token, which row it is."""
    u = lambda x: F.normalize(x.float(), dim=-1) * 32
    return torch.cat([u(target[p]), u(state[p, (r - 1).clamp_min(0)]) * (r > 0)[:, None], u(state[p, r]), u(emb[p, r]), F.one_hot(r, ROWS) * 8.0], 1)
centre = true[:, 0].float().mean(0)  # [40, 384]
far = torch.empty((P, ROWS, L, E), dtype=torch.float16, device=DEV); D = 4 * W + ROWS
for k in range(FOLDS):
    G = {s: torch.zeros((D, D), device=DEV) for s in (0, 1)}; R_ = {s: torch.zeros((D, L * E), device=DEV) for s in (0, 1)}
    for s in (0, 1):
        pr = (alive & ((tfold != k) & (inner == bool(s)))[:, None]).nonzero()
        for i in pr.split(4096): X = features(i[:, 0], i[:, 1]); Y = (true[i[:, 0], i[:, 1]].float() - centre).flatten(1); G[s] += X.T @ X; R_[s] += X.T @ Y
    best = None
    for pen in (.3, 1., 3., 10., 30., 100.):
        C = torch.linalg.cholesky(G[0].double() + torch.eye(D, device=DEV, dtype=torch.float64) * pen * G[0].diagonal().mean()); B = torch.cholesky_solve(R_[0], C.float()); del C
        err = float((B * (G[1] @ B)).sum() - 2 * (B * R_[1]).sum())  # on the inner prompts, up to a constant
        say("fold", k, "penalty", pen, "error", round(err / 1e6, 3))
        if best is None or err < best[0]: best = (err, pen, B)
        else: break
    pen = best[1]; del B, best; g = G[0] + G[1]; C = torch.linalg.cholesky(g.double() + torch.eye(D, device=DEV, dtype=torch.float64) * pen * g.diagonal().mean()); B = torch.cholesky_solve(R_[0] + R_[1], C.float()); del C, G, R_
    # the rank: the directions of the scores that the fit moves most
    M = torch.linalg.cholesky(g.double() + 1e-3 * g.diagonal().mean() * torch.eye(D, device=DEV, dtype=torch.float64)).float().T @ B; U, Sv, V = torch.svd_lowrank(M, q=RANK + 32, niter=4); V = V[:, :RANK]; down = B @ V; del M, U, B, g
    for i in (tfold == k).nonzero()[:, 0].split(1024):
        for r in range(ROWS): far[i, r] = ((features(i, torch.full_like(i, r)) @ down) @ V.T).view(-1, L, E).add(centre).half()
    say("far, fold", k, "penalty", pen, f"numbers {(down.numel() + V.numel()) * 2 / 2**20:.0f} MiB"); del down, V; torch.cuda.empty_cache()

for tag, kind, first in (("far+use", ("far", "use"), 0), ("near1+far", (1, "far", "use"), 1), ("near2+far", (2, "far", "use"), 2), ("near3+far", (3, "far", "use"), 3), ("use", ("use",), 0), ("far", ("far",), 0)): fit_kind(tag, kind, first, tag == "far+use")
say("written")
