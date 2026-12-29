"""usage: soon.py OUT_DIR [TOKENS]    Which experts the next TOKENS (32) tokens of the answer will use, FITTED OFFLINE, three folds by prompt. Judged against what the pool can count while serving. Writes soon.npy, [position, 40, 384] chances x 255."""
from common import *
OUT, H = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 32
TURN = int(1200 * TURNS); torch.set_grad_enabled(False); RT = at_(routes[:, :, 0].astype(np.int64)); tfold, inner = at_(fold), at_(ask % 7 == 3)
use = torch.zeros((P, L, E), dtype=torch.bool, device=DEV); late, slow, last = (torch.zeros((P, L, E), dtype=torch.float16, device=DEV) for _ in range(3)); u = torch.zeros((L, E), device=DEV); v = u.clone(); w_ = u.clone(); own = torch.zeros((P, L, E), dtype=torch.bool, device=DEV)
one = lambda p: torch.zeros((L, E), device=DEV).scatter_(1, RT[p], 1.0)
for p in range(P):
    if p and ask[p] != ask[p - 1]: u.zero_(); v.zero_(); w_ = torch.zeros_like(u)
    x = one(p); own[p] = x > 0; late[p], slow[p], last[p] = u.half(), v.half(), w_.half(); u = u * .5 ** (1 / 8) + x; v = v * .5 ** (1 / 64) + x; w_ = x  # only what ran before: the routes of position p's own row are not known when its step begins
for h in range(1, H + 1):
    p = torch.from_numpy(np.flatnonzero(run >= h)).to(DEV); use[p] |= own[p + h]
full = at_(run >= H); state, target = bf(np.load(f"{DATA}/state.npy")), bf(np.load(f"{DATA}/target.npy")).float()
mean8 = torch.zeros_like(target); m = None
for p in range(P): m = target[p] if p == 0 or ask[p] != ask[p - 1] else .8 * m + .2 * target[p]; mean8[p] = m
X = torch.cat([F.normalize(target, dim=-1), F.normalize(mean8, dim=-1), F.normalize(state[:, 0].float(), dim=-1), F.normalize(state[:, 4].float(), dim=-1)], 1) * 32
base = torch.stack([(use[full & (tfold != k)].float().mean(0) + 1e-3) for k in range(FOLDS)])
said = torch.zeros((P, L * E), dtype=torch.float16, device=DEV)
for k in range(FOLDS):
    a, h, b = full & (tfold != k) & ~inner, full & (tfold != k) & inner, tfold == k; Y = lambda i: (use[i].float() - base[k]).flatten(1); mu = X[a].mean(0)
    K_ = ((X[a] - mu) @ (X[a] - mu).T).double(); n = len(K_); best = None; Ya = Y(a)  # fewer positions than numbers: solve for the positions
    for pen in (.3, 1., 3., 10., 30.):
        A = torch.linalg.solve(K_ + torch.eye(n, device=DEV, dtype=torch.float64) * pen * K_.diagonal().mean(), Ya.double()).float(); err = float((((X[h] - mu) @ (X[a] - mu).T @ A - Y(h)) ** 2).mean())
        if best is None or err < best[0]: best = (err, pen, A)
    said[b] = ((X[b] - mu) @ (X[a] - mu).T @ best[2]).half(); say("fold", k, "penalty", best[1], "error", best[0], "without states", float((Y(h) ** 2).mean()))
def numbers(p, states):  # [n, 40, 384, k]
    got = [torch.log1p(late[p].float()), torch.log1p(slow[p].float()), last[p].float(), torch.log(base[tfold[p]]) / 3]
    if states: got += [said[p].view(-1, L, E).float() * 4]
    return torch.stack(got, -1)
class Chance(torch.nn.Module):
    def __init__(s, n): super().__init__(); s.a = torch.nn.Linear(n, 32); s.layer = torch.nn.Embedding(L, 32); s.b = torch.nn.Linear(32, 32); s.c = torch.nn.Linear(32, 1)
    def forward(s, x): return s.c(F.gelu(s.b(F.gelu(s.a(x) + s.layer.weight[None, :, None]))))[..., 0]
for states in (False, True):
    q = torch.zeros((P, L, E), dtype=torch.float16, device=DEV); loss = 0
    for k in range(FOLDS):
        torch.manual_seed(k); net = Chance(5 if states else 4).to(DEV); opt = torch.optim.AdamW(net.parameters(), lr=3e-3); pr = (full & (tfold != k)).nonzero()[:, 0]
        with torch.enable_grad():
            for it in range(TURN):
                for g in opt.param_groups: g["lr"] = 3e-3 * min(1, 2 * (1 - it / TURN))
                i = pr[torch.randint(len(pr), (16,), device=DEV)]; opt.zero_grad(); F.binary_cross_entropy_with_logits(net(numbers(i, states)), use[i].float()).backward(); opt.step()
        for i in (tfold == k).nonzero()[:, 0].split(64): q[i] = net(numbers(i, states)).sigmoid().half()
    f = full.nonzero()[:, 0]; pick = f[torch.randperm(len(f), device=DEV)[:1500]]; Q, U = q[pick].float(), use[pick]; bce = F.binary_cross_entropy(Q.clamp(1e-4, 1 - 1e-4), U.float()).item(); idle = last[pick] == 0; rare = late[pick] < .3
    A = lambda m: round(auc(Q[m][:4000000].cpu().numpy(), U[m][:4000000].cpu().numpy()), 4)
    say("with the hidden states" if states else "what serving counts alone", f"loss {bce:.5f}, AUC of all experts {A(torch.ones_like(U))}, of those the last row did not use {A(idle)}, of those hardly used lately {A(rare)}")
    np.save(f"{OUT}/soon{'' if states else '-counts'}.npy", (q.float() * 255).round().byte().cpu().numpy())
