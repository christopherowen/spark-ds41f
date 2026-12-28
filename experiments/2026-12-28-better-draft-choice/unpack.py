"""usage: unpack.py RECORDING.pkl CLIENT.json MODEL_DIR OUT.npz    The new recording as arrays for the replay: seven drafts at
every position, their confidences and experts, and numbers from the drafter's states and the model's last state:
    own[step, draft, k]     k = log of the drafter's highest chance, its gap to the second, its entropy, the draft's rank, log of its chance
    sure[step, k]           the same of the model for the token before the drafts
Runs on the node, in the image, with the engine stopped (needs the head and the Markov tensors of the checkpoint)."""
import json, pickle, sys
import numpy as np
import torch
from safetensors import safe_open

rec, client, model, out = sys.argv[1:5]
ROWS = 8
asked = json.load(open(client))["requests"]; starts = np.array([a["started"] for a in asked])
S = {k: [] for k in ("ask", "t", "at", "n", "ids", "conf", "routes", "missing", "state", "target")}; P, prompt = [], {}
with open(rec, "rb") as f:
    while True:
        try: kind, t, *rest = pickle.load(f)
        except EOFError: break
        i = int(np.searchsorted(starts, t)) - 1
        if i < 0: continue
        if kind == "prefill": P.append((i, rest[0], rest[2])); continue
        s = rest[0]
        if not s["staged"]: continue
        seq, n, _ = (int(v) for v in s["misc"])
        if seq == n: prompt[i] = np.stack([x[:n] for x in s["routes"]]); continue
        m = min(n, ROWS); r = np.full((len(s["routes"]), ROWS, 6), -1, np.int16); r[:, :m] = np.stack([x[:m, :6] for x in s["routes"]]); ids = np.full(ROWS, -1, np.int64); ids[:m] = s["ids"][:m]
        for k, v in dict(ask=i, t=s["t"], at=seq - n, n=n, ids=ids, conf=s["conf"][:ROWS - 1].astype(np.float32), routes=r, missing=[len(x) for x in s["missing"]], state=s["state"], target=s["target"][0]).items(): S[k].append(v)
S = {k: np.array(v) for k, v in S.items()}; print(len(S["ask"]), "steps", {k: v.shape for k, v in S.items()}, flush=True)
index = json.load(open(f"{model}/model.safetensors.index.json"))["weight_map"]
def tensor(name):
    with safe_open(f"{model}/{index[name]}", "pt") as f: return f.get_tensor(name)
head = tensor("head.weight").float().cuda(); before, after = (tensor(f"mtp.2.markov_head.{k}.weight").float().cuda() for k in ("embed", "head"))
def numbers(state, token, previous=None):
    """[n, width] bf16 bits -> log of the highest chance, gap to the second, entropy, rank of ``token`` and the log of its chance.
    The drafter's chances also depend on the token before the draft, ``previous``."""
    got = []
    previous = token if previous is None else previous; markov = previous is not token
    for a, b, c in zip(*(torch.from_numpy(v).split(512) for v in (state, token, previous))):
        x = a.view(torch.bfloat16).cuda().float() @ head.T
        if markov: x += before[c.cuda().clamp_min(0)] @ after.T
        p = x.log_softmax(-1); top = p.topk(2).values; own = p.gather(1, b.cuda()[:, None].clamp_min(0))
        got.append(torch.stack([top[:, 0], top[:, 0] - top[:, 1], -(p.exp() * p).sum(-1), (p > own).sum(-1).float(), own[:, 0]], 1).cpu())
    return torch.cat(got).numpy()
steps, drafts, width = S["state"].shape
S["own"] = numbers(S["state"].reshape(-1, width), S["ids"][:, 1:1 + drafts].reshape(-1), S["ids"][:, :drafts].reshape(-1)).reshape(steps, drafts, -1)
S["sure"] = numbers(S.pop("target"), S["ids"][:, 0]); S.pop("state")
print("the model's own token is its first choice in", (S["sure"][:, 3] == 0).mean().round(4), "of the steps; the draft is the drafter's in", (S["own"][:, :, 3] == 0).mean(0).round(3), flush=True)
pre = {f"pre_{j}": np.concatenate([[i, layer], ids]).astype(np.int32) for j, (i, layer, ids) in enumerate(P)} | {f"prompt_{i}": r for i, r in prompt.items()}
np.savez(out, names=np.array([a["name"] for a in asked]), tps=np.array([a["tps"] for a in asked]), sha=np.array([a["sha"] for a in asked]), **S, **pre); print("written", out)
