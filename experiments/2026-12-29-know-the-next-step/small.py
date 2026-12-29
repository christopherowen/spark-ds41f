"""usage: small.py OUT_DIR [TOKENS]    c) the smallest form of soon.py's chance that an answer uses an expert in its next TOKENS (32) tokens. FITTED OFFLINE, three folds by prompt. Writes small-NAME-TOKENS.npy, [position, 40, 384] chances x 255.
A logistic with one weight for each number and a bias for each layer. The numbers: uses in this answer with half-lives of 8 and 64 tokens, the last row, how long the answer is so far, and how common the expert is in answers, either
  table   from the fitting prompts, a table that is shipped, or
  live    from the answers before this one, counted while serving (a mean that forgets one part in 16 with every answer; the first answers start from the engine's start list), or none
and, with RANK, the linear guess from the drafter's and the model's last states, of that rank."""
from common import *
import importlib.util
OUT, H = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 32
torch.set_grad_enabled(False); RT = at_(routes[:, :, 0].astype(np.int64)); tfold, inner = at_(fold), at_(ask % 7 == 3); one = lambda p: torch.zeros((L, E), device=DEV).scatter_(1, RT[p], 1.0)
from pathlib import Path
_h = Path(__file__).resolve().parents[2] / "packages/spark_ds41/spark_ds41/expert_slots/hotlist.py"
spec = importlib.util.spec_from_file_location("hotlist", _h); hot = importlib.util.module_from_spec(spec); spec.loader.exec_module(hot); heat = hot.load_expert_hotlist(E); order = np.stack([np.argsort(-heat[l], kind="stable") for l in range(L)]); place = np.empty_like(order); np.put_along_axis(place, order, np.arange(E)[None], 1)
start = at_((.12 * np.exp(-place / 90)).astype(np.float32))  # a rate by the place in the start list; its mean is about 6 of 384
use = torch.zeros((P, L, E), dtype=torch.bool, device=DEV); late, slow, last, live = (torch.zeros((P, L, E), dtype=torch.float16, device=DEV) for _ in range(4)); age = torch.zeros(P, device=DEV); own = torch.zeros((P, L, E), dtype=torch.bool, device=DEV)
u, v, w_, mean = (torch.zeros((L, E), device=DEV) for _ in range(4)); common, k = start.clone(), 0
for p in range(P):
    if p and ask[p] != ask[p - 1]: common = common + (mean / max(k, 1) - common) / 16; [t.zero_() for t in (u, v, mean)]; w_ = torch.zeros_like(u); k = 0
    x = one(p); own[p] = x > 0; late[p], slow[p], last[p], live[p], age[p] = u.half(), v.half(), w_.half(), common.half(), k; u = u * .5 ** (1 / 8) + x; v = v * .5 ** (1 / 64) + x; w_ = x; mean += x; k += 1  # only what ran before the position's own row
for h in range(1, H + 1): p = torch.from_numpy(np.flatnonzero(run >= h)).to(DEV); use[p] |= own[p + h]
full = at_(run >= H); table = torch.stack([own[tfold != k].float().mean(0) for k in range(FOLDS)])
said = None
def states(rank):
    """The linear guess of soon.py from the last states, cut to a rank; the size of its two matrices in MiB."""
    state, target = bf(np.load(f"{DATA}/state.npy")), bf(np.load(f"{DATA}/target.npy")).float(); mean8 = torch.zeros_like(target); m = None
    for p in range(P): m = target[p] if p == 0 or ask[p] != ask[p - 1] else .8 * m + .2 * target[p]; mean8[p] = m
    X = torch.cat([F.normalize(target, dim=-1), F.normalize(mean8, dim=-1), F.normalize(state[:, 0].float(), dim=-1), F.normalize(state[:, 4].float(), dim=-1)], 1) * 32; out = torch.zeros((P, L * E), dtype=torch.float16, device=DEV)
    for k in range(FOLDS):
        a, h, b = full & (tfold != k) & ~inner, full & (tfold != k) & inner, tfold == k; rate = use[full & (tfold != k)].float().mean(0); Y = lambda i: (use[i].float() - rate).flatten(1); mu = X[a].mean(0); Xa = X[a] - mu; K_ = (Xa @ Xa.T).double(); best = None; Ya = Y(a)
        for pen in (1., 3., 10., 30., 100.):
            A = torch.linalg.solve(K_ + torch.eye(len(K_), device=DEV, dtype=torch.float64) * pen * K_.diagonal().mean(), Ya.double()).float(); G = (X[h] - mu) @ Xa.T @ A; err = float(((G - Y(h)) ** 2).mean())
            if best is None or err < best[0]: best = (err, pen, A)
        fitted = Xa @ Xa.T @ best[2]; V = torch.svd_lowrank(fitted, q=min(rank + 16, len(fitted)), niter=4)[2][:, :rank]; out[b] = ((X[b] - mu) @ (Xa.T @ (best[2] @ V)) @ V.T).half(); say("fold", k, "penalty", best[1], "error", round(best[0], 5), "without", round(float((Y(h) ** 2).mean()), 5))
    return out, (X.shape[1] + L * E) * rank * 2 / 2**20
def numbers(p, common, with_states):
    got = [torch.log1p(late[p].float()), torch.log1p(slow[p].float()), last[p].float(), torch.log1p(slow[p].float()) * torch.exp(-age[p] / 24)[:, None, None]]
    if common != "none": c_ = torch.log((table[tfold[p]] if common == "table" else live[p].float()) + 2e-3); got += [c_, c_ * torch.exp(-age[p] / 24)[:, None, None]]
    if with_states: got += [said[p].view(-1, L, E).float() * 4]
    return torch.stack(got, -1)
WAYS = [("none", 0), ("table", 0), ("live", 0), ("table", 64), ("live", 64)]
for common, rank in WAYS:
    if rank and said is None: said, mib = states(rank); say("states", rank, round(mib, 1), "MiB")
    q = torch.zeros((P, L, E), dtype=torch.float16, device=DEV); shown = None
    for k in range(FOLDS):
        pr = (full & (tfold != k)).nonzero()[:, 0]; n = numbers(pr[:1], common, rank > 0).shape[-1]; w = torch.zeros(n, device=DEV, requires_grad=True); b = torch.full((L,), -2.0, device=DEV, requires_grad=True); opt = torch.optim.Adam([w, b], lr=.03); g = torch.Generator(device=DEV).manual_seed(k); turn = int(700 * TURNS)
        with torch.enable_grad():
            for it in range(turn):
                for o in opt.param_groups: o["lr"] = .03 * min(1, 2 * (1 - it / turn))
                i = pr[torch.randint(len(pr), (24,), device=DEV, generator=g)]; opt.zero_grad(); F.binary_cross_entropy_with_logits(numbers(i, common, rank > 0) @ w + b[None, :, None], use[i].float()).backward(); opt.step()
        for i in (tfold == k).nonzero()[:, 0].split(128): q[i] = (numbers(i, common, rank > 0) @ w + b[None, :, None]).sigmoid().half()
        shown = shown or [round(float(t), 2) for t in w]
    f = full.nonzero()[:, 0]; pick = f[torch.randperm(len(f), device=DEV)[:800]]; Q, U = q[pick].float(), use[pick]; young = age[pick] < 24
    A = lambda m: round(auc(Q[m][:3000000].cpu().numpy(), U[m][:3000000].cpu().numpy()), 4)
    name = f"small-{common}{'-states' if rank else ''}-{H}"; say(f"{name}: AUC {A(torch.ones_like(U))}, in the first 24 tokens {A(young[:, None, None].expand_as(U))}, later {A(~young[:, None, None].expand_as(U))}, loss {F.binary_cross_entropy(Q.clamp(1e-4, 1 - 1e-4), U.float()).item():.5f}, weights of fold 0 {shown}")
    np.save(f"{OUT}/{name}.npy", (q.float() * 255).round().byte().cpu().numpy())
