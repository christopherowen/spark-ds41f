"""usage: fit.py RECORDING.pkl CLIENT.json MODEL_DIR OUT.npz    A small model, FITTED OFFLINE, that names the experts of a
draft from what is known before the step runs: the drafter's states at the draft and before it, the draft's token, and the
experts of the last token that has run. It does not touch the drafter. Learns on the prompts called "fit" (every eighth of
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
seen, ids, states, routes, last, ask, at = 0, [], [], [], [], [], []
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
            before[q] = r[:, -1]; continue
        if q in before and n == 1 + DRAFTS and (r >= 0).all():
            ids.append(s["ids"][:n]); states.append(s["state"][:DRAFTS]); routes.append(r); last.append(before[q]); ask.append(q); at.append(seq - n)
        before[q] = r[:, 0]  # one token a step is kept
ids, ask, at = np.stack(ids).astype(np.int64), np.array(ask), np.array(at)
states = torch.from_numpy(np.stack(states)).view(torch.bfloat16).to(DEV)  # [step, draft, width]
routes = torch.from_numpy(np.stack(routes).astype(np.int64)).to(DEV)  # [step, layer, row, 6]
last = torch.from_numpy(np.stack(last).astype(np.int64)).to(DEV)  # [step, layer, 6]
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

def ran(i):  # [row, layer, expert]: 1 where the last token that ran used the expert
    return torch.zeros(len(i), LAYERS, E, device=DEV).scatter_(2, last[i], 1.0).repeat_interleave(DRAFTS, 0)

def truth(i):
    y = torch.zeros(len(i), DRAFTS, LAYERS, E, device=DEV)
    return y.scatter_(3, routes[i][:, :, 1:].permute(0, 2, 1, 3), 1.0).flatten(0, 1)

everywhere = lambda mask: torch.from_numpy(np.flatnonzero(mask)).to(DEV)
learn, stop, test = everywhere(learn), everywhere(stop), everywhere(is_test)
use = sum(truth(i).sum(0) for i in learn.split(256)) + 0.5
prior = torch.log(use / (len(learn) * DRAFTS + 1 - use).clamp_min(0.5))


class Namer(nn.Module):
    def __init__(self, width, rank, hidden, drop):
        super().__init__()
        self.drop, self.hidden = nn.Dropout(drop), hidden
        self.down, self.up = nn.Linear(width, rank), nn.Linear(rank, LAYERS * E, bias=False)
        nn.init.zeros_(self.up.weight)
        self.prior = nn.Parameter(prior.clone()); self.again = nn.Parameter(torch.ones(LAYERS, 1))

    def forward(self, x, r):
        h = self.down(self.drop(x))
        h = self.drop(F.gelu(h)) if self.hidden else h
        return self.prior + self.again * r + self.up(h).view(-1, LAYERS, E)


def loss_on(net, idx):
    with torch.no_grad():
        return float(np.mean([F.binary_cross_entropy_with_logits(net(inputs(i), ran(i)), truth(i)).item() for i in idx.split(256)]))


def recall6(net, idx):
    with torch.no_grad():
        return float(np.mean([truth(i).gather(2, net(inputs(i), ran(i)).topk(6).indices).mean().item() for i in idx.split(256)]))


width, best = inputs(learn[:1]).shape[-1], None
for hidden, rank, drop, decay in ((False, 128, 0.2, 0.1), (False, 512, 0.2, 0.1), (False, 512, 0.5, 0.3), (True, 512, 0.2, 0.1), (True, 1024, 0.5, 0.3)):
    net = Namer(width, rank, hidden, drop).to(DEV); opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=decay)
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
    size = sum(p.numel() for p in net.parameters())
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
