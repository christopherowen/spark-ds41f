"""usage: names.py OUT_DIR [RANK]    Which experts a row will use, FITTED OFFLINE, three folds by prompt (every number is for prompts the fit has not seen).
  near     the next layer's router on this layer's input, with a moving average of its error: what the engine does (no fit), one to three layers ahead
  far      named before the step starts: a linear map of low rank from the drafter's states at the row and before it, the row's token and the model's last state to the router scores of all 40 layers
  both     near and far together, by a small net on the margins of the two, the last row's experts, and the use so far
Judged on experts that are not in memory. Writes for each kind the 16 likeliest experts of every row and layer with their chance: KIND.npz with e, p [position, row, 40, 16]."""
from experts import *
RANK = int(sys.argv[2]) if len(sys.argv) > 2 else 256
for tag, kind, first in (("near1", (1,), 1), ("near2", (2,), 2), ("near3", (3,), 3)): fit_kind(tag, kind, first)
open(f"{OUT}/near.done", "w").close()

# --- far: the states before the step -> the scores of all layers
state = bf(np.load(f"{DATA}/state.npy")); target = bf(np.load(f"{DATA}/target.npy")); emb = tensor("embed.weight")[torch.from_numpy(ids[:, :ROWS].clip(0))].to(DEV).to(torch.bfloat16)
def features(p, r):
    """[n, 4 x width + rows]: the model's last state, the drafter's state before the row's token (none for row 0), the drafter's state at it, the token, which row it is."""
    u = lambda x: F.normalize(x.float(), dim=-1) * 32
    return torch.cat([u(target[p]), u(state[p, (r - 1).clamp_min(0)]) * (r > 0)[:, None], u(state[p, r]), u(emb[p, r]), F.one_hot(r, ROWS) * 8.0], 1)
centre = true[:, 0].float().mean(0)  # [40, 384]
far = near["far"] = torch.empty((P, ROWS, L, E), dtype=torch.float16, device=DEV); D = 4 * W + ROWS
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
