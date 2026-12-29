"""Pack a recording into flat arrays: one row per decode step, in order."""
import pickle, json, sys, numpy as np
rec, client, out = sys.argv[1:4]
asked = json.load(open(client))["requests"]; starts = np.array([a["started"] for a in asked])
S = dict(ask=[], t=[], at=[], n=[], live=[], cut=[], ids=[], conf=[], routes=[], missing=[], price=[], cutoff=[], rate=[], shift=[], stale=[], held=[], hits=[], best=[])
P = []; prompt = {}
f = open(rec, "rb")
while True:
    try: kind, t, *rest = pickle.load(f)
    except EOFError: break
    i = int(np.searchsorted(starts, t)) - 1
    if i < 0: continue
    if kind == "prefill": P.append((i, rest[0], rest[2].astype(np.int16))); continue
    s = rest[0]
    if not s["staged"]: continue
    seq, n, cut = (int(v) for v in s["misc"]); r = np.stack([x[:6] for x in s["routes"]]) # layer,row,6
    if r.shape[1] < 6: r = np.concatenate([r, np.full((r.shape[0], 6 - r.shape[1], 6), -1, r.dtype)], 1)
    if seq == n: prompt[i] = np.stack([x[:n] for x in s["routes"]]); continue
    p = s["plan"]; S["ask"].append(i); S["t"].append(s["t"]); S["at"].append(seq - n); S["n"].append(n); S["cut"].append(cut)
    S["live"].append(int((s["routes"][0][:, 0] >= 0).sum())); ids = np.full(6, -1, np.int64); m = min(n, 6); ids[:m] = s["ids"][:m]; S["ids"].append(ids)
    S["conf"].append(s["conf"][:5].astype(float)); S["routes"].append(r); S["missing"].append([len(x) for x in s["missing"]])
    for k in ("price", "cutoff", "rate", "shift", "best"): S[k].append(float(p.get(k) if p.get(k) is not None else np.nan))
    st = p.get("stale"); S["stale"].append(np.zeros(5) if st is None or not len(st) else np.pad(np.asarray(st[0], float)[:5], (0, max(0, 5 - len(st[0])))))
    S["held"].append(s["held"]); S["hits"].append(s["guess_hits"])
S = {k: np.array(v) for k, v in S.items()}
pre = {}
for j, (i, layer, ids) in enumerate(P): pre[f"pre_{j}"] = np.concatenate([[i, layer], ids]).astype(np.int32)
for i, r in prompt.items(): pre[f"prompt_{i}"] = r
np.savez(out, names=np.array([a["name"] for a in asked]), tps=np.array([a["tps"] for a in asked]), sha=np.array([a["sha"] for a in asked]), **S, **pre)
print(out, len(S["ask"]), "steps,", {k: v.shape for k, v in S.items() if v.ndim > 1})
