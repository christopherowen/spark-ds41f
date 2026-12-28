"""usage: fit_experts.py RECORDING.pkl CLIENT.json MODEL_DIR OUT.npz    A small model, FITTED OFFLINE, that names the experts of a
draft from what is known before the step runs: the drafter's states at the draft and before it, the draft's token (fitted), and
three signals the engine learns while serving: the experts of the last token that has run, those the draft's token used before,
and those this answer used lately. It does not touch the drafter. Each signal is also tested alone. Learns on the prompts called "fit" (every eighth of
them decides when to stop) and writes, for the drafts of the test prompts, the chance of every expert at every layer.
Needs torch and a GPU; the engine must be stopped.
"""
import json, pickle, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

REC, CLIENT, MODEL, OUT = sys.argv[1:5]
DEV, LAYERS, E, DRAFTS = "cuda", 40, 384, 5
torch.manual_seed(0); t0 = time.time()
say = lambda *a: print(f"[{time.time() - t0:6.1f}]", *a, flush=True)

asked = json.load(open(CLIENT))["requests"]
starts = np.array([q["started"] for q in asked])
ids, states, routes, last, ask, at, hist, late = [], [], [], [], [], [], [], []
by_token, recent = {}, {}  # what each token used so far, over all requests; what each request used, halved every 16 tokens
def learn_from(q, token, r):  # one row that ran: [layer, 6]
    c = by_token.setdefault(int(token), np.zeros((LAYERS, E), np.float32)); np.put_along_axis(c, r.astype(np.int64), np.take_along_axis(c, r.astype(np.int64), 1) + 1, 1)
    u = recent.setdefault(q, np.zeros((LAYERS, E), np.float32)); u *= 0.5 ** (1 / 16); np.put_along_axis(u, r.astype(np.int64), np.take_along_axis(u, r.astype(np.int64), 1) + 1, 1)
before = {}  # the experts of the token that ran last, by request
with open(REC, "rb") as f:
    while True:
        try:
            kind, t, *rest = pickle.load(f)
        except EOFError:
            break
        q = int(np.searchsorted(starts, t)) - 1
        if kind != "step" or q < 0 or not rest[0]["staged"]:
            continue
        s = rest[0]; seq, n, _ = (int(v) for v in s["misc"])
        r = np.stack([x[:n] for x in s["routes"]])
        if seq == n:
            for j in range(min(n, len(s["ids"]))): learn_from(q, s["ids"][j], r[:, j])
            before[q] = r[:, -1]; continue
        if q in before and n >= 1 + DRAFTS and (r[:, :1 + DRAFTS] >= 0).all():
            ids.append(s["ids"][:1 + DRAFTS]); states.append(s["state"][:DRAFTS]); routes.append(r[:, :1 + DRAFTS]); last.append(before[q]); ask.append(q); at.append(seq - n)
            none = np.zeros((LAYERS, E), np.float32); seen = [by_token.get(int(x), none) for x in s["ids"][1:1 + DRAFTS]]
            hist.append(np.stack([np.log((c + 0.02) / (max(c.sum() / LAYERS / 6, 0) + 0.5)) - np.log(0.04) for c in seen]).astype(np.float16)); late.append((recent[q] / 23).astype(np.float16) if q in recent else none.astype(np.float16))
        learn_from(q, s["ids"][0], r[:, 0]); before[q] = r[:, 0]  # one token a step is kept
ids, ask, at = np.stack(ids).astype(np.int64), np.array(ask), np.array(at)
states = torch.from_numpy(np.stack(states)).view(torch.bfloat16).to(DEV)  # [step, draft, width]
routes = torch.from_numpy(np.stack(routes).astype(np.int64)).to(DEV)  # [step, layer, row, 6]
last = torch.from_numpy(np.stack(last).astype(np.int64)).to(DEV)  # [step, layer, 6]
hist = torch.from_numpy(np.stack(hist)).to(DEV)  # [step, draft, layer, expert]
late = torch.from_numpy(np.stack(late)).to(DEV)  # [step, layer, expert]
is_test = np.array([asked[q]["name"] != "fit" for q in ask]); stop = ~is_test & (ask % 8 == 7); learn = ~is_test & ~stop
say(len(ids), "steps:", learn.sum(), "to learn from,", stop.sum(), "to stop by,", is_test.sum(), "to test on")

index = json.load(open(f"{MODEL}/model.safetensors.index.json"))["weight_map"]
name = next(k for k in index if k.endswith(("embed.weight", "embed_tokens.weight", "embedding.weight")) and "layers" not in k)
with safe_open(f"{MODEL}/{index[name]}", "pt") as f:
    table = f.get_tensor(name).float()
tokens = torch.from_numpy(ids[:, 1:]).long()
token = table[tokens].to(DEV).to(torch.bfloat16); say("token table", name, tuple(table.shape)); del table

unit = lambda x: F.normalize(x.float(), dim=-1) * x.shape[-1] ** 0.5
# A draft's row: the state that produced it, the state at its own place (none for the last), its token, which draft it is.
def inputs(i):
    own = torch.cat([states[i, 1:], torch.zeros_like(states[i, :1])], 1)
    place = torch.eye(DRAFTS, device=DEV).expand(len(i), -1, -1) * 32
    return torch.cat([unit(states[i]), unit(own), unit(token[i]), place], -1).flatten(0, 1)

SIGNALS = ("last token", "token before", "answer lately")
def ran(i):  # [signal, row, layer, expert]
    a = torch.zeros(len(i), LAYERS, E, device=DEV).scatter_(2, last[i], 1.0).repeat_interleave(DRAFTS, 0)
    return torch.stack([a, hist[i].flatten(0, 1).float(), late[i].repeat_interleave(DRAFTS, 0).float()])

def truth(i):
    y = torch.zeros(len(i), DRAFTS, LAYERS, E, device=DEV)
    return y.scatter_(3, routes[i][:, :, 1:].permute(0, 2, 1, 3), 1.0).flatten(0, 1)

everywhere = lambda mask: torch.from_numpy(np.flatnonzero(mask)).to(DEV)
learn, stop, test = everywhere(learn), everywhere(stop), everywhere(is_test)
use = sum(truth(i).sum(0) for i in learn.split(256)) + 0.5
prior = torch.log(use / (len(learn) * DRAFTS + 1 - use).clamp_min(0.5))


class Namer(nn.Module):
    def __init__(self, width, rank, hidden, drop, signals=(1, 1, 1), fitted=True):
        super().__init__()
        self.register_buffer("on", torch.tensor(signals, dtype=torch.float32).view(-1, 1, 1)); self.fitted = fitted
        self.drop, self.hidden = nn.Dropout(drop), hidden
        self.down, self.up = nn.Linear(width, rank), nn.Linear(rank, LAYERS * E, bias=False)
        nn.init.zeros_(self.up.weight)
        self.prior = nn.Parameter(prior.clone()); self.again = nn.Parameter(torch.tensor([1.0, 0.5, 1.0]).view(-1, 1, 1).repeat(1, LAYERS, 1))

    def forward(self, x, r):
        base = self.prior + torch.einsum("slx,srle->rle", self.again * self.on, r)
        if not self.fitted:
            return base
        h = self.down(self.drop(x))
        h = self.drop(F.gelu(h)) if self.hidden else h
        return base + self.up(h).view(-1, LAYERS, E)


def loss_on(net, idx):
    with torch.no_grad():
        return float(np.mean([F.binary_cross_entropy_with_logits(net(inputs(i), ran(i)), truth(i)).item() for i in idx.split(256)]))


def recall6(net, idx):
    with torch.no_grad():
        return float(np.mean([truth(i).gather(2, net(inputs(i), ran(i)).topk(6).indices).mean().item() for i in idx.split(256)]))


width, best = inputs(learn[:1]).shape[-1], None
one = lambda k: tuple(int(j == k) for j in range(3))
PLANS = [(False, 8, 0.0, 0.0, one(k), False) for k in range(3)] + [(False, 8, 0.0, 0.0, (1, 1, 1), False)]  # serving signals only
PLANS += [(False, 512, 0.2, 0.1, (0, 0, 0), True), (False, 512, 0.2, 0.1, (1, 0, 0), True), (False, 128, 0.2, 0.1, (1, 1, 1), True), (False, 512, 0.2, 0.1, (1, 1, 1), True),
          (False, 512, 0.5, 0.3, (1, 1, 1), True), (True, 1024, 0.5, 0.3, (1, 1, 1), True)]
for hidden, rank, drop, decay, signals, fitted in PLANS:
    net = Namer(width, rank, hidden, drop, signals, fitted).to(DEV); opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=decay)
    low, kept, worse = loss_on(net.eval(), stop), None, 0
    start = low
    for epoch in range(60):
        net.train()
        for i in learn[torch.randperm(len(learn), device=DEV)].split(64):
            opt.zero_grad(); F.binary_cross_entropy_with_logits(net(inputs(i), ran(i)), truth(i)).backward(); opt.step()
        now = loss_on(net.eval(), stop)
        if now < low - 1e-6:
            low, kept, worse = now, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            worse += 1
            if worse == 4: break
    if kept: net.load_state_dict(kept)
    size = sum(p.numel() for p in net.parameters()); print("signals", [n for n, on in zip(SIGNALS, signals) if on], "with the drafter's states" if fitted else "alone", end=" ")
    say(f"{'one hidden layer' if hidden else 'linear'}, rank {rank}, dropout {drop}, decay {decay}: {size / 1e6:.1f} M numbers, {epoch + 1} passes, loss to stop by {start:.5f} -> {low:.5f}; "
        f"of the first six named, right: {100 * recall6(net, stop):.1f}% there, {100 * recall6(net, test):.1f}% on the test prompts")
    if best is None or low < best[0]: best = (low, net, f"{'hidden' if hidden else 'linear'}-{rank}-{drop}")
net = best[1]; say("kept", best[2])
with torch.no_grad():
    chance = torch.cat([net(inputs(i), ran(i)).sigmoid().half().cpu() for i in test.split(128)])
    popular = prior.sigmoid().half().cpu()
i = test.cpu().numpy()
np.savez(OUT, chance=chance.view(-1, DRAFTS, LAYERS, E).numpy(), popular=popular.numpy(), request=ask[i], at=at[i], ids=ids[i],
         routes=routes[test].cpu().numpy().astype(np.int16), questions=np.array([asked[q]["question"] for q in ask[i]]), chosen=best[2])
say("written", OUT)
