"""usage: unpack.py RECORDING.pkl RECORDING.inputs CLIENT.json MODEL_DIR|- OUT_DIR    The recording as arrays, one row for each recorded position:
    steps.npz     ask, at, n, ids[8], conf[7], routes[40, 8, 6], missing[40], input (its record in the inputs file), t, drop[40, 6] (the experts that row 6 went without; -2 in all layers before its first); prompt_I, pre_J, names, texts
    state.npy     the drafter's states that produced the drafts, [position, 7, width], the bits of BF16
    target.npy    the model's last state that produced the position's token, [position, width]
    own.npy       with MODEL_DIR: of the drafter for each draft: log of its highest chance, gap to the second, entropy, rank and log chance of the draft
    sure.npy      the same of the model for the position's token
The router inputs stay where they are: [record, 40, 8, width]. Runs in the image; MODEL_DIR needs the GPU, so no engine may run then."""
import json, os, pickle, sys
import numpy as np

rec, inputs, client, model, out = sys.argv[1:6]
ROWS, DRAFTS = 8, 7
os.makedirs(out, exist_ok=True)
asked = json.load(open(client))["requests"]; starts = np.array([a["started"] for a in asked]); ends = starts + [a["ttft"] + (a["out"] - 1) / a["tps"] + .3 for a in asked]
def drops(d):
    x = np.full((40, 6), -1, np.int16); x[:d[0]] = -2
    for l, k, e in d[1]: x[l, k] = e
    return x
S = {k: [] for k in ("ask", "t", "at", "n", "ids", "conf", "routes", "missing", "input", "state", "target", "cutoff", "price", "drop")}; P, prompt, odd, four, whole = [], {}, [], [], []
shape = None
with open(rec, "rb") as f:
    while True:
        try: kind, t, *rest = pickle.load(f)
        except (EOFError, pickle.UnpicklingError): break
        i = int(np.searchsorted(starts, t)) - 1
        if i < 0 or t > ends[i]: continue  # not of a finished answer
        if asked[i]["name"].startswith("four"): four.append((kind, t, *rest)); continue  # several at once: routes only
        if asked[i]["name"].startswith("whole "):  # asked twice: only to compare
            if kind == "step" and rest[0]["staged"]: whole.append((asked[i]["name"][6:], int(rest[0]["misc"][0]) - int(rest[0]["misc"][1]), int(rest[0]["ids"][0]), rest[0]["target"][0]))
            continue
        if kind == "prefill": P.append((i, rest[0], rest[2])); continue
        s = rest[0]; shape = s["inputs_shape"]
        if not s["staged"]:  # a short prompt runs like a decode step, without drafts
            r = np.stack([x[:, :6] for x in s["routes"]]); prompt[i] = np.concatenate([prompt[i], r], 1) if i in prompt else r; odd.append((i, s["rows"])); continue
        seq, n, _ = (int(v) for v in s["misc"])
        m = min(n, ROWS); r = np.full((len(s["routes"]), ROWS, 6), -1, np.int16); r[:, :m] = np.stack([x[:m, :6] for x in s["routes"]])
        ids = np.full(ROWS, -1, np.int64); ids[:m] = s["ids"][:m]
        for k, v in dict(ask=i, t=s["t"], at=seq - n, n=n, ids=ids, conf=s["conf"][:DRAFTS].astype(np.float32), routes=r, missing=[len(x) for x in s["missing"]], input=s["inputs"],
                         state=s["state"], target=s["target"][0], cutoff=s["plan"].get("cutoff", np.nan), price=s["plan"].get("price", np.nan), drop=drops(s.get("drop", (40, [])))).items(): S[k].append(v)
S = {k: np.array(v) for k, v in S.items()}
print(len(S["ask"]), "positions of", len(set(S["ask"])), "answers;", {k: v.shape for k, v in S.items()}, "inputs", shape, flush=True); print("steps without drafts, (answer, rows):", odd[:20], len(odd))
for name in dict.fromkeys(w[0] for w in whole):  # the model's last state of every position, bit for bit
    a = {w[1]: w for w in whole if w[0] == name}; b = {int(at): k for k, at in enumerate(S["at"]) if asked[S["ask"][k]]["name"] == name}; both = sorted(set(a) & set(b))
    print("asked twice:", name, len(both), "positions, the same token in", sum(a[t][2] == S["ids"][b[t]][0] for t in both), "the same state bit for bit in", sum(bool((a[t][3] == S["target"][b[t]]).all()) for t in both))
np.save(f"{out}/state.npy", S["state"]); np.save(f"{out}/target.npy", S["target"])
pre = {f"pre_{j}": np.concatenate([[i, layer], ids]).astype(np.int32) for j, (i, layer, ids) in enumerate(P)} | {f"prompt_{i}": r for i, r in prompt.items()}
np.savez(f"{out}/steps.npz", names=np.array([a["name"] for a in asked]), questions=np.array([a["question"] for a in asked]), tps=np.array([a["tps"] for a in asked]), sha=np.array([a["sha"] for a in asked]),
         inputs_shape=np.array(shape), **{k: v for k, v in S.items() if k not in ("state", "target")}, **pre)
if model == "-": sys.exit()

import torch
from safetensors import safe_open
index = json.load(open(f"{model}/model.safetensors.index.json"))["weight_map"]
def tensor(name):
    with safe_open(f"{model}/{index[name]}", "pt") as f: return f.get_tensor(name).clone()  # a GPU that reads the pages of a mapped file can hang for good
head = tensor("head.weight").float().cuda(); before, after = (tensor(f"mtp.2.markov_head.{k}.weight").float().cuda() for k in ("embed", "head"))
def numbers(state, token, previous=None):
    """[n, width] bf16 bits -> the five numbers for ``token``. The drafter's chances also depend on the token before the draft."""
    got = []; markov = previous is not None; previous = token if previous is None else previous
    for a, b, c in zip(*(torch.from_numpy(v).split(512) for v in (state, token, previous))):
        x = a.view(torch.bfloat16).cuda().float() @ head.T
        if markov: x += before[c.cuda().clamp_min(0)] @ after.T
        p = x.log_softmax(-1); top = p.topk(2).values; own = p.gather(1, b.cuda()[:, None].clamp_min(0))
        got.append(torch.stack([top[:, 0], top[:, 0] - top[:, 1], -(p.exp() * p).sum(-1), (p > own).sum(-1).float(), own[:, 0]], 1).cpu())
    return torch.cat(got).numpy()
steps, drafts, width = S["state"].shape
own = numbers(S["state"].reshape(-1, width), S["ids"][:, 1:1 + drafts].reshape(-1), S["ids"][:, :drafts].reshape(-1)).reshape(steps, drafts, -1)
sure = numbers(S["target"], S["ids"][:, 0]); np.save(f"{out}/own.npy", own); np.save(f"{out}/sure.npy", sure)
print("the model's own token is its first choice in", (sure[:, 3] == 0).mean().round(4), "of the positions; the draft is the drafter's in", (own[:, :, 3] == 0).mean(0).round(3), flush=True)
