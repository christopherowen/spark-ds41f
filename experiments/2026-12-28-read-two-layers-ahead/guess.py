"""usage: guess.py RECORDING.pkl CLIENT.json MODEL_DIR OUT_DIR [absent|all]    How well can the experts of layer T be named at layer T-d?

Reads the recording of route_log.patch and scores three guessers for d = 1, 2, 3 on prompts they were not fitted on:
  a  the router of layer T on the state of layer T-d, scaled by the ratio of the norm weights, as the engine does for d = 1
  b  a plus a correction per expert, a moving average of its earlier errors, learned in the order the steps were served
  c  a plus a linear correction fitted on the fit prompts (ridge); cb is c with b's moving average on top
"Missing" is an expert of layer T that is not in memory when layer T-d runs. Writes guesses.pkl for replay.py and
guess.json. The chance that a guess is right is learned from guessed experts that are not in memory ("absent"), or from all
of them. Needs torch and a GPU; the engine must be stopped.
"""
import glob, json, pickle, sys, time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

REC, CLIENT, MODEL, OUT = sys.argv[1:5]
FROM = sys.argv[5] if len(sys.argv) > 5 else "absent"
DEV, E, K, TOP = "cuda", 384, 6, 16
torch.set_grad_enabled(False)
t0 = time.time()
say = lambda *a: print(f"[{time.time() - t0:6.1f}]", *a, flush=True)

# --- the routers
index = json.load(open(f"{MODEL}/model.safetensors.index.json"))["weight_map"]
def tensor(name):
    with safe_open(f"{MODEL}/{index[name]}", "pt") as f:
        return f.get_tensor(name)
layers = sorted({int(k.split(".")[1]) for k in index if k.startswith("layers.") and k.endswith(".ffn.gate.weight")})
nL = len(layers)
gate = torch.stack([tensor(f"layers.{l}.ffn.gate.weight").float() for l in layers]).to(DEV)
bias = torch.stack([tensor(f"layers.{l}.ffn.gate.bias").float() for l in layers]).to(DEV)
norm = torch.stack([tensor(f"layers.{l}.ffn_norm.weight").float() for l in layers]).to(DEV)
say("routers", tuple(gate.shape), "first layers", layers[:3])

def scaled_gate(L, d):
    p, n = norm[L], norm[L + d]
    return gate[L + d] * torch.where(p.abs() >= 1e-3, (n / p).clamp(-8, 8), torch.ones_like(n))

def score(logits, T):
    return torch.sqrt(torch.where(logits > 20, logits, F.softplus(logits))) + bias[T]

# --- the recording
asked = json.load(open(CLIENT))["requests"]
kinds = defaultdict(int)
for q in asked:
    q["nth"] = kinds[q["name"]]; kinds[q["name"]] += 1
    q["test"] = q["name"] in ("prose", "code") and q["nth"] >= 6
starts = np.array([q["started"] for q in asked])
steps, prompts, skipped = [], defaultdict(list), defaultdict(int)
with open(REC, "rb") as f:
    while True:
        try:
            r = pickle.load(f)
        except EOFError:
            break
        q = int(np.searchsorted(starts, r[1], "right")) - 1
        if r[0] == "prompt":
            prompts[r[2]].append((r[5], r[4], r[3], q)); continue
        s = r[2]
        if q < 0 or len(s["layers"]) != nL:
            skipped["incomplete"] += 1; continue
        if steps and steps[-1]["q"] != q and s["rows"] >= 8 or not steps:
            skipped["short prompt"] += 1; steps.append(dict(q=q, drop=True)); continue
        live = s["layers"][0]["live"]
        if not len(live) or any(not np.array_equal(live, x["live"]) for x in s["layers"]):
            skipped["rows differ"] += 1; continue
        s["q"] = q; steps.append(s)
steps = [s for s in steps if not s.get("drop")]
main = steps[0]["main"]
say(len(steps), "steps,", sum(len(s["layers"][0]["live"]) for s in steps), "live rows; left out", dict(skipped), "prompt chunks", {len(v) for v in prompts.values()})

bf = lambda a: torch.from_numpy(np.ascontiguousarray(a)).view(torch.bfloat16).to(DEV).float()
row_step = np.concatenate([np.full(len(s["layers"][0]["live"]), i) for i, s in enumerate(steps)])
row_test = np.array([asked[steps[i]["q"]]["test"] for i in row_step])
step_rows = [np.flatnonzero(row_step == i) for i in range(len(steps))]
state = [np.concatenate([s["layers"][l]["state"] for s in steps]) for l in range(nL)]
routes = [np.concatenate([s["layers"][l]["routes"][s["layers"][l]["live"]] for s in steps]) for l in range(nL)]
for s in steps:
    for x in s["layers"]:
        x["state"] = None

# --- the recording is what it says: a layer's own router gives its routes, and the scaled one gives today's guesses
own = today = n_own = n_today = 0
for l in range(nL):
    x = bf(state[l]); top = score(x @ gate[l].T, l).topk(K).indices.cpu().numpy()
    own += sum(len(set(a) & set(b)) for a, b in zip(top.tolist(), routes[l].tolist())); n_own += top.size
    if l + 1 < nL:
        top = score(x @ scaled_gate(l, 1).T, l + 1).topk(K).indices.cpu().numpy()
        named = np.concatenate([s["layers"][l]["named"][s["layers"][l]["live"]][:, :K] for s in steps])
        today += sum(len(set(a) & set(b)) for a, b in zip(top.tolist(), named.tolist())); n_today += top.size
say(f"own router gives the routes: {own / n_own:.4f}; scaled router gives the engine's guesses: {today / n_today:.4f}")

# --- c: ridge from the state at L to what the scaled router gets wrong at L+d. The fit prompts are split in two halves:
# each half is guessed by a fit on the other, so limits and chances chosen on fit prompts are not chosen on what was
# learned. The test prompts are guessed by a fit on all fit prompts.
half = np.array([asked[steps[i]["q"]]["nth"] % 2 for i in row_step])
fit_rows = np.flatnonzero(~row_test)
PEN = (3.0, 10.0, 30.0, 100.0, 300.0)
fix, lam_used = {}, {}
def prompt_rows(l, other, part):
    """Prompt rows of layer l whose state layer ``other`` has too: the last layers see only the end of a prompt."""
    a, b = prompts[main[l]], prompts[main[other]]
    keep = [x[0] for x, y in zip(a, b) if x[2] == y[2] and np.array_equal(x[1], y[1]) and asked[max(0, x[3])]["nth"] % 2 == part] if len(a) == len(b) else []
    return bf(np.concatenate(keep)) if keep else torch.zeros((0, 5120), device=DEV)
rows_used = {}
eye = torch.eye(5120, device=DEV, dtype=torch.float64)
for L in range(nL - 1):
    x = bf(state[L]); ds = [d for d in (1, 2, 3) if L + d < nL]
    G, R, M, S = {}, {}, {}, {}
    for d in ds:
        sw = scaled_gate(L, d); S[d] = sw; own_t = bf(state[L + d])
        for part in (0, 1):
            pick = fit_rows[half[fit_rows] == part]
            xl = torch.cat([x[pick], prompt_rows(L, L + d, part)]); M[d, part] = xl.shape[0]
            G[d, part] = G[1, part] if d > 1 and M[d, part] == M[1, part] else (xl.T @ xl).double()
            want = torch.cat([own_t[pick], prompt_rows(L + d, L, part)]) @ gate[L + d].T
            R[d, part] = (xl.T @ (want - xl @ sw.T)).double()
    chol = {}
    def solve(d, parts, lam):
        g = sum(G[d, p] for p in parts); key = (parts, sum(M[d, p] for p in parts), lam)
        if key not in chol:
            chol[key] = torch.linalg.cholesky(g + eye * lam * float(g.diagonal().mean()) / 100)
        return torch.cholesky_solve(sum(R[d, p] for p in parts), chol[key]).float()
    for d in ds:
        r = torch.from_numpy(routes[L + d].astype(np.int64)).to(DEV); best = None
        for lam in PEN:
            b = [solve(d, (1,), lam), solve(d, (0,), lam)]; hit = 0.0  # b[part]: learned on the other half
            for part in (0, 1):
                pick = torch.from_numpy(fit_rows[half[fit_rows] == part]).to(DEV)
                top = score(x[pick] @ (S[d].T + b[part]), L + d).topk(K).indices
                hit += (top[:, :, None] == r[pick][:, None, :]).any(-1).float().sum().item()
            if best is None or hit > best[0]:
                best = (hit, lam, b)
        lam_used[f"{L},{d}"] = best[1]; rows_used[f"{L},{d}"] = M[d, 0] + M[d, 1]
        fix[L, d] = [*best[2], solve(d, (0, 1), best[1])]
    if L % 13 == 0:
        say("ridge", L, {d: (lam_used[f"{L},{d}"], rows_used[f"{L},{d}"]) for d in ds})

# --- scores of every live row, for each guesser: logits first, then the moving average in serving order
RATES = (0.1, 0.3, 0.5)
def averaged(logits, true, rate):
    """logits, true: [rows, E] in serving order; the correction of a step comes from the steps before it."""
    out, c = torch.empty_like(logits), torch.zeros(E, device=DEV)
    for rows in step_index:
        out[rows] = logits[rows] + c
        c = c + rate * ((true[rows] - logits[rows]).mean(0) - c)
    return out
step_index = [torch.from_numpy(r).to(DEV) for r in step_rows]
is_test = torch.from_numpy(row_test).to(DEV)
held_at = {}  # (L, d) -> [steps, E] in memory or on its way when L runs
for L in range(nL - 1):
    for d in (1, 2, 3):
        if L + d >= nL:
            continue
        h = np.stack([np.unpackbits(s["layers"][L]["held"][d - 1])[:E] for s in steps]).astype(bool)
        for i, s in enumerate(steps):
            for v, e in s["layers"][L]["under_way"]:
                if v == main[L + d]:
                    h[i, e] = True
        held_at[L, d] = h

NAMES = ("a", "b", "c", "cb")
row_step_t = torch.from_numpy(row_step).to(DEV)
table = {}  # (d, guesser) -> counts
guesses = {n: {d: [None] * nL for d in (1, 2, 3)} for n in NAMES}
rate_votes = defaultdict(lambda: defaultdict(float))
cache = {}
for d in (1, 2, 3):
    for L in range(nL - d):
        T = L + d
        x = bf(state[L]); true = bf(state[T]) @ gate[T].T
        r = torch.from_numpy(routes[T].astype(np.int64)).to(DEV)
        a = x @ scaled_gate(L, d).T; c = a + x @ fix[L, d][2]
        for part in (0, 1):
            pick = torch.from_numpy(np.flatnonzero(~row_test & (half == part))).to(DEV)
            c[pick] = a[pick] + x[pick] @ fix[L, d][part]
        cand = {("a", 0): a, ("c", 0): c}
        for rate in RATES:
            cand["b", rate] = averaged(a, true, rate); cand["cb", rate] = averaged(c, true, rate)
        for (n, rate), lg in cand.items():
            if rate:
                top = score(lg[~is_test], T).topk(K).indices
                rate_votes[n][rate] += (top[:, :, None] == r[~is_test][:, None, :]).any(-1).float().mean().item()
        cache[d, L] = {k: score(v, T).topk(TOP + 1) for k, v in cand.items()}
    say("scored distance", d)
rate = {n: max(v, key=v.get) for n, v in rate_votes.items()}
rate.update(a=0, c=0)
say("rates of the moving average", rate, {n: {k: round(x / (3 * nL - 6), 4) for k, x in v.items()} for n, v in rate_votes.items()})

# --- the chance that a guess is right, from rank and distance to the sixth place, fitted on the fit prompts
def logistic(X, y, rounds=30):
    X = X.double(); y = y.double(); w = torch.zeros(X.shape[1], device=DEV, dtype=torch.float64)
    for _ in range(rounds):
        p = torch.sigmoid(X @ w); g = X.T @ (p - y) + 1e-2 * w
        H = (X * (p * (1 - p))[:, None]).T @ X + 1e-2 * torch.eye(X.shape[1], device=DEV, dtype=torch.float64)
        w = w - torch.linalg.solve(H, g)
    return w
result = dict(prompts=dict(fit=sum(not q["test"] for q in asked), test=sum(q["test"] for q in asked)), steps=len(steps),
              test_steps=int(sum(asked[s["q"]]["test"] for s in steps)), rates=rate, penalties=lam_used, rows=rows_used, tables=[])
test_step = np.array([asked[s["q"]]["test"] for s in steps])
for n in NAMES:
    for d in (1, 2, 3):
        rows = []
        for L in range(nL - d):
            T = L + d; val, idx = cache[d, L][n, rate[n]]
            r = torch.from_numpy(routes[T].astype(np.int64)).to(DEV)
            held = torch.from_numpy(held_at[L, d]).to(DEV)
            needed = torch.zeros((len(steps), E), dtype=torch.bool, device=DEV)
            needed[row_step_t[:, None].expand_as(r)[r >= 0], r[r >= 0]] = True
            edge = (val[:, K - 1] + val[:, K]) / 2
            gap = val[:, :TOP] - edge[:, None]; spread = (val[:, 0] - val[:, TOP - 1]).clamp_min(1e-3)
            e = idx[:, :TOP]; st = row_step_t[:, None].expand_as(e)
            rank = torch.arange(TOP, device=DEV)[None].expand_as(e)
            own_row = (e[:, :, None] == r[:, None, :]).any(-1)
            rows.append(dict(T=T, e=e, st=st, rank=rank, gap=gap, rel=gap / spread[:, None], hit=own_row, free=~held[st, e],
                             needed=needed, missing=needed & ~held))
        cat = lambda k: torch.cat([q[k].reshape(-1) for q in rows])
        g, rel, rk, hit, free, st = cat("gap"), cat("rel"), cat("rank"), cat("hit"), cat("free"), cat("st")
        lay = torch.cat([torch.full((q["e"].numel(),), q["T"], device=DEV) for q in rows])
        fitting = torch.from_numpy(~test_step).to(DEV)[st] & (free if FROM == "absent" else torch.ones_like(free))
        X = torch.cat([torch.stack([torch.ones_like(g), g * 10, rel * 4, (g * 10).clamp(-3, 3) ** 2 * g.sign()], 1), F.one_hot(rk, TOP).float(), F.one_hot(lay, nL).float() * 0.5], 1)
        w = logistic(X[fitting], hit[fitting])
        prob = torch.sigmoid(X.double() @ w).float()
        at = 0
        T_miss = torch.zeros((nL, 2), device=DEV)  # missing experts of the test steps: all, and named in the top six of a row
        for q in rows:
            m = q["e"].numel(); q["prob"] = prob[at : at + m].reshape(q["e"].shape); at += m
            # an expert's chance over all rows of the step
            keep = torch.zeros((len(steps), E), device=DEV); keep.view(-1).index_add_(0, (q["st"] * E + q["e"]).reshape(-1), torch.log1p(-q["prob"].clamp(max=0.999)).reshape(-1))
            p = 1 - keep.exp();
            held = torch.from_numpy(held_at[q["T"] - d, d]).to(DEV); p[held] = 0
            best = p.topk(24)
            guesses[n][d][q["T"]] = (best.indices.cpu().numpy().astype(np.int16), best.values.cpu().numpy().astype(np.float32))
            q["p"] = p
        ts = torch.from_numpy(test_step).to(DEV)
        tst = ts[st] & free
        by_rank = []
        for k in range(12):
            z = tst & (rk == k)
            by_rank.append((round(hit[z].float().mean().item(), 3), int(z.sum())))
        miss = torch.stack([q["missing"][ts].sum() for q in rows]).float()
        curve = []
        for lim in (0.8, 0.72, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1):
            named = torch.stack([(q["p"][ts] >= lim).sum() for q in rows]).float()
            right = torch.stack([((q["p"][ts] >= lim) & q["missing"][ts]).sum() for q in rows]).float()
            curve.append(dict(limit=lim, named=round((right.sum() / miss.sum()).item(), 3), right=round((right.sum() / named.sum().clamp_min(1)).item(), 3), per_step=round(named.sum().item() / int(ts.sum()), 1)))
        bands = []
        for lo in range(0, nL, 8):
            sel = [i for i, q in enumerate(rows) if lo <= q["T"] < lo + 8]
            nm = sum(((rows[i]["p"][ts] >= 0.5)).sum().item() for i in sel); rt = sum(((rows[i]["p"][ts] >= 0.5) & rows[i]["missing"][ts]).sum().item() for i in sel)
            bands.append((f"{lo}-{lo + 7}", round(rt / max(1, sum(miss[i].item() for i in sel)), 3), round(rt / max(1, nm), 3)))
        # calibration on the test prompts
        cal = []
        for lo in (0.1, 0.3, 0.5, 0.7, 0.9):
            z = [((q["p"][ts] >= lo) & (q["p"][ts] < lo + 0.2)) for q in rows]
            c0 = sum(v.sum().item() for v in z); c1 = sum((v & q["missing"][ts]).sum().item() for v, q in zip(z, rows))
            cal.append((lo, round(c1 / max(1, c0), 3)))
        result["tables"].append(dict(guesser=n, distance=d, missing_per_step=round(miss.sum().item() / int(ts.sum()), 1), by_rank=by_rank, curve=curve, bands=bands, calibration=cal))
        say(n, d, "missing", result["tables"][-1]["missing_per_step"], "rank", [v[0] for v in by_rank[:8]])
        for v in curve: print("      ", v, flush=True)
        print("       bands", bands, "calibration", cal, flush=True)
json.dump(result, open(f"{OUT}/guess.json", "w"), indent=1)
light = []
for i, s in enumerate(steps):
    light.append(dict(t=s["t"], q=s["q"], rows=s["rows"], live=len(s["layers"][0]["live"]), bytes=s["bytes"], spent=s["spent"], files=s["files"], main=s["main"], calls=s["calls"],
                      layers=[dict(entry=x["entry"], routes_at=x["routes_at"], used=np.unique(x["routes"][x["routes"] >= 0]), missing=x["missing"], under_way=x["under_way"],
                                   held=x["held"]) for x in s["layers"]]))
pickle.dump(dict(steps=light, asked=asked, guesses=guesses), open(f"{OUT}/guesses.pkl", "wb"), protocol=5)
say("done")
