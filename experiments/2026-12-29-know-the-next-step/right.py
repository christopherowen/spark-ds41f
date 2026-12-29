"""usage: right.py OUT.npz    The chance that a draft is right, given that all before it are. FITTED OFFLINE, three folds by prompt: every number is for prompts the fit has not seen.
Before the step: the engine's confidence alone, with the drafter's and the model's certainty, with their hidden states.
During the step: what the router input of layer l shows of the row before the draft, for l = 0, 3, ... 39 (a linear map to the last state, then the head).
"""
from common import *
own, sure = np.load(f"{DATA}/own.npy"), np.load(f"{DATA}/sure.npy")
state = bf(np.load(f"{DATA}/state.npy")); target = bf(np.load(f"{DATA}/target.npy"))
table = tensor("embed.weight"); head = tensor("head.weight").to(DEV).to(torch.bfloat16)
J = 7
p_, j_ = np.nonzero(np.repeat(True, P * J).reshape(P, J) & (n_rows[:, None] >= np.arange(J) + 2)); learn = known[p_, j_]  # guessed for every draft, learned and judged where the text says
y = right[p_, j_]; f_ = fold[p_]; q_ = ask[p_]; tp, tj, ty = at_(p_), at_(j_), at_(y)
say(P, "positions of", len(set(ask)), "answers,", learn.sum(), "drafts whose predecessors are all right,", round(y[learn].mean(), 3), "of them right; code prompts", int(is_code.sum()))

def report(name, s, extra=""):
    first = learn & (j_ < 5); a = [auc(s[first & m], y[first & m]) for m in (np.ones(len(y), bool), ~code[p_], code[p_])]; f = [auc(s[first & (f_ == k)], y[first & (f_ == k)]) for k in range(FOLDS)]
    by = [auc(s[learn & (j_ == j)], y[learn & (j_ == j)]) for j in range(J)]
    say(f"{name:58s} AUC of drafts 1 to 5 {a[0]:.4f} (prose {a[1]:.4f}, code {a[2]:.4f}; folds {f[0]:.4f} {f[1]:.4f} {f[2]:.4f}); by place", " ".join(f"{b:.3f}" for b in by), extra)

def fitted(X, pen=1.0):
    """Out-of-fold logistic fit on standardised columns."""
    X = torch.as_tensor(X, dtype=torch.float32, device=DEV); out = np.zeros(len(y))
    for k in range(FOLDS):
        a, b = at_((f_ != k) & learn), at_(f_ == k); m, s = X[a].mean(0), X[a].std(0).clamp_min(1e-6)
        Z = torch.cat([torch.ones_like(X[:, :1]), (X - m) / s], 1); out[b.cpu().numpy()] = (Z[b].double() @ logistic(Z[a], ty[a], pen)).cpu().numpy()
    return out

place = np.eye(J)[j_]; c = logit(conf[p_, j_]); before = np.where(j_ > 0, logit(conf[p_, np.maximum(j_ - 1, 0)]), 0); after = np.where(j_ < J - 1, logit(conf[p_, np.minimum(j_ + 1, J - 1)]), 0)
base = np.concatenate([place, c[:, None], c[:, None] * (j_ > 0)[:, None]], 1)
o = own[p_, j_]; o_next = np.where((j_ < J - 1)[:, None], own[p_, np.minimum(j_ + 1, J - 1)], 0); u = sure[p_]
squash = lambda a: np.stack([a[:, 0], np.log1p(np.maximum(a[:, 1], 0)), a[:, 2], np.log1p(a[:, 3]), a[:, 4]], 1)
out, grid = {}, {}
def keep(name, s): out[name] = s; g = np.full((P, J), -9.0, np.float32); g[p_, j_] = s; grid[name] = g; np.savez(sys.argv[1], **grid); return s  # log odds, [position, draft]
report("the engine's confidence", c); report("confidence, fitted by place", keep("conf", fitted(base)))
numbers = np.concatenate([base, before[:, None], after[:, None], squash(o), squash(o_next), squash(u), (j_ == 0)[:, None] * squash(u)], 1)
report("and the certainty of drafter and model", keep("numbers", fitted(numbers)))

# the drafter's own best tokens at every draft's place: known before the step, so a layer can weigh the draft against them without the whole head
SHORT = 64; before_, after_ = (tensor(f"mtp.2.markov_head.{k}.weight").float().to(DEV) for k in ("embed", "head")); short = torch.empty((len(y), SHORT), dtype=torch.long, device=DEV)
for i in torch.arange(len(y), device=DEV).split(1024): short[i] = (state[tp[i], tj[i]].float() @ head.float().T + before_[at_(ids)[tp[i], tj[i]].clamp_min(0)] @ after_.T).topk(SHORT).indices
del before_, after_
say("the next token of the text is among the drafter's", SHORT, "best in", round((short == at_(ids[np.minimum(p_ + j_ + 1, P - 1), 0])[:, None]).any(1)[at_(learn)].float().mean().item(), 4), "of the places")
def weigh(lp, mine):
    """What a list of log chances says of the draft's: its own, the best, the lead on the best other, the rank, the entropy."""
    top = lp.topk(2).values; return torch.stack([mine, top[:, 0], mine - torch.where(mine >= top[:, 0], top[:, 1], top[:, 0]), (lp > mine[:, None]).sum(1).float().log1p(), -(lp.exp() * lp).sum(1)], 1).cpu().numpy()

# --- during the step: from the router input of layer l, a linear map to the model's last state, fitted on row 0 of every position
last = target.float()  # the state that gave a position's token; row 0 of position p gives the token of p + 1
src = np.flatnonzero(follows); inner = ask[src] % 7 == 3; usable = j_ < 6  # the row before draft j + 1 is row j; rows 0 to 5 are kept
def during(l):
    """Three ways: the whole head on the full map, the short list on the full map, the short list on a map of rank 256 (5 MiB a layer)."""
    x = inputs(l); full, few, low = (np.zeros((len(y), 5)) for _ in range(3)); pens = []; head_f = head.float()
    for k in range(FOLDS):
        a = src[(fold[src] != k) & ~inner]; h = src[(fold[src] != k) & inner]; f = lambda i: x[at_(i), 0].float(); g = lambda i: last[at_(i + 1)]
        m = f(a).mean(0); err, pen, B = ridge(f(a) - m, g(a), (.003, .03, .3), (f(h) - m, g(h))); pens.append(pen); U, Sv, V = torch.svd_lowrank((f(a) - m) @ B, q=min(288, len(a), W), niter=4); V = V[:, :256]; down = B @ V; t = np.flatnonzero(usable & (f_ == k))
        for i in np.array_split(t, max(1, len(t) // 1024)):
            ti = at_(i); xx = x[tp[ti], tj[ti]].float() - m; d = at_(ids[p_[i], j_[i] + 1]); lp = ((xx @ B) @ head_f.T).log_softmax(-1); full[i] = weigh(lp, lp.gather(1, d[:, None])[:, 0])
            list_ = torch.cat([d[:, None], torch.where(short[ti] == d[:, None], -1, short[ti])], 1)
            for into, z_ in ((few, xx @ B), (low, (xx @ down) @ V.T)):
                lg = torch.einsum("nd,nkd->nk", z_, head_f[list_.clamp_min(0)]); lg[list_ < 0] = -1e4; lp = lg.log_softmax(-1).clamp_min(-50); into[i] = weigh(lp, lp[:, 0])
    for tag, v in (("", full), (", short list", few), (", short list, rank 256", low)):
        s = fitted(np.concatenate([numbers, out["numbers"][:, None], v * usable[:, None]], 1)); s = np.where(usable, s, out["numbers"]); keep(f"layer {l}{tag}", s); report(f"seen from the router input of layer {l}{tag}", s, f"penalties {pens}")
for l in (30, 20, 10, 0, 5, 15, 25, 35, 39): during(l); torch.cuda.empty_cache()

# --- hidden states before the step: a small net on top of the fitted numbers
class Net(torch.nn.Module):
    def __init__(s, widths, rank, drop):
        super().__init__(); s.down = torch.nn.ModuleList([torch.nn.Linear(w, rank) for w in widths]); s.place = torch.nn.Embedding(J, rank); s.mid = torch.nn.Linear(rank, 64); s.up = torch.nn.Linear(64, 1); s.drop = torch.nn.Dropout(drop); torch.nn.init.zeros_(s.up.weight); torch.nn.init.zeros_(s.up.bias)
    def forward(s, xs, j): h = sum(d(s.drop(x)) for d, x in zip(s.down, xs)) + s.place(j); return s.up(s.drop(F.gelu(s.mid(F.gelu(h)))))[:, 0]
tokens = torch.from_numpy(ids.clip(0)); emb = table[tokens[torch.from_numpy(p_), torch.from_numpy(j_ + 1)]].to(DEV).to(torch.bfloat16); emb_before = table[tokens[torch.from_numpy(p_), torch.from_numpy(j_)]].to(DEV).to(torch.bfloat16)
def vectors(i, which):
    all_ = dict(producer=lambda: state[tp[i], tj[i]], own=lambda: state[tp[i], (tj[i] + 1).clamp_max(J - 1)] * (tj[i] < J - 1)[:, None], target=lambda: target[tp[i]], token=lambda: emb[i], before=lambda: emb_before[i])
    return [unit(all_[w]()) for w in which]
def net_fit(offset, which, rank, drop, decay, epochs=12):
    s = np.zeros(len(y)); off = torch.from_numpy(offset).float().to(DEV)
    for k in range(FOLDS):
        inn = learn & (q_ % 7 == 3) & (f_ != k); a, h, b = (at_(np.flatnonzero(m)) for m in (learn & (f_ != k) & ~inn, inn, f_ == k)); votes = []
        for seed in range(2):
            torch.manual_seed(seed); net = Net([W] * len(which), rank, drop).to(DEV); opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=decay)
            def guess(i):
                net.eval()
                with torch.no_grad(): return torch.cat([net(vectors(x, which), tj[x]) for x in i.split(4096)])
            loss = lambda i: F.binary_cross_entropy_with_logits(off[i] + guess(i), ty[i].float()).item(); low, best, worse = loss(h), None, 0
            for ep in range(epochs):
                net.train()
                for i in a[torch.randperm(len(a), device=DEV)].split(256):
                    opt.zero_grad(); F.binary_cross_entropy_with_logits(off[i] + net(vectors(i, which), tj[i]), ty[i].float()).backward(); opt.step()
                now = loss(h); net.train()
                if now < low: low, best, worse = now, {n: v.clone() for n, v in net.state_dict().items()}, 0
                else:
                    worse += 1
                    if worse == 3: break
            if best: net.load_state_dict(best); votes.append(guess(b))
        s[f_ == k] = offset[f_ == k] + (torch.stack(votes).mean(0).cpu().numpy() if votes else 0)
    return s
every = ("producer", "own", "target", "token", "before")
for which, rank, drop, decay in ((every, 64, .3, .1), (("producer",), 64, .3, .1), (("producer", "own"), 64, .3, .1), (("producer", "own", "target"), 64, .3, .1), (every, 128, .5, .3), (every, 32, .5, 1.0)):
    s = keep("net " + "+".join(which) + f" {rank} {drop}", net_fit(out["numbers"], which, rank, drop, decay)); report(f"net on {'+'.join(which)}, rank {rank}, dropout {drop}", s, f"{(len(which) * W * rank + rank * 64) * 2 / 2**20:.1f} MiB")
say("written")
