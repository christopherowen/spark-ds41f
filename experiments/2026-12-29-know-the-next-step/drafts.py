"""What right.py and seen.py share: the drafts with their numbers, the report, the stacked logistic fit, the drafter's short list, the small net on hidden states. sys.argv[1] is the file of the results."""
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
SHORT = 64; before_, after_ = (tensor(f"mtp.2.markov_head.{k}.weight").float().to(DEV) for k in ("embed", "head")); LIST = torch.empty((len(y), SHORT + 1), dtype=torch.long, device=DEV); PRIOR = torch.empty((len(y), SHORT + 1), device=DEV)  # the draft first, then the drafter's best others; their scores by the drafter
for i in torch.arange(len(y), device=DEV).split(1024):
    s = state[tp[i], tj[i]].float() @ head.float().T + before_[at_(ids)[tp[i], tj[i]].clamp_min(0)] @ after_.T; mine = at_(ids)[tp[i], tj[i] + 1]; own_s = s.gather(1, mine[:, None]); s.scatter_(1, mine[:, None], -1e4); t = s.topk(SHORT); LIST[i] = torch.cat([mine[:, None], t.indices], 1); PRIOR[i] = torch.cat([own_s, t.values], 1)
del before_, after_
NEXT = at_(ids[np.minimum(p_ + j_ + 1, P - 1), 0]); WHERE = torch.where((LIST == NEXT[:, None]).any(1), (LIST == NEXT[:, None]).int().argmax(1), -1)  # where the text's token is on the list
say("the next token of the text is the draft or among the drafter's", SHORT, "best others in", round((WHERE >= 0)[at_(learn)].float().mean().item(), 4), "of the places")
def weigh(lp, mine):
    """What a list of log chances says of the draft's: its own, the best, the lead on the best other, the rank, the entropy."""
    top = lp.topk(2).values; return torch.stack([mine, top[:, 0], mine - torch.where(mine >= top[:, 0], top[:, 1], top[:, 0]), (lp > mine[:, None]).sum(1).float().log1p(), -(lp.exp() * lp).sum(1)], 1).cpu().numpy()

# --- hidden states before the step: a small net on top of the fitted numbers
class Net(torch.nn.Module):
    def __init__(s, widths, rank, drop):
        super().__init__(); s.down = torch.nn.ModuleList([torch.nn.Linear(w, rank) for w in widths]); s.place = torch.nn.Embedding(J, rank); s.mid = torch.nn.Linear(rank, 64); s.up = torch.nn.Linear(64, 1); s.drop = torch.nn.Dropout(drop); torch.nn.init.zeros_(s.up.weight); torch.nn.init.zeros_(s.up.bias)
    def forward(s, xs, j): h = sum(d(s.drop(x)) for d, x in zip(s.down, xs)) + s.place(j); return s.up(s.drop(F.gelu(s.mid(F.gelu(h)))))[:, 0]
tokens = torch.from_numpy(ids.clip(0)); emb = table[tokens[torch.from_numpy(p_), torch.from_numpy(j_ + 1)]].to(DEV).to(torch.bfloat16); emb_before = table[tokens[torch.from_numpy(p_), torch.from_numpy(j_)]].to(DEV).to(torch.bfloat16)
EXTRA = {}
def vectors(i, which):
    all_ = dict(producer=lambda: state[tp[i], tj[i]], own=lambda: state[tp[i], (tj[i] + 1).clamp_max(J - 1)] * (tj[i] < J - 1)[:, None], target=lambda: target[tp[i]], token=lambda: emb[i], before=lambda: emb_before[i])
    return [unit(EXTRA[w](i) if w in EXTRA else all_[w]()) for w in which]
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
