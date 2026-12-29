"""usage: check.py RECORDING.pkl RECORDING.inputs   What a recording holds, step by step for the first ones, and whether its parts agree."""
import os, pickle, sys
import numpy as np
steps, prefills, bad = [], 0, []
with open(sys.argv[1], "rb") as f:
    while True:
        try: kind, t, *rest = pickle.load(f)
        except (EOFError, pickle.UnpicklingError): break
        if kind == "step": steps.append(rest[0])
        else: prefills += 1
print(len(steps), "steps,", prefills, "prefill layers,", os.path.getsize(sys.argv[1]) / 1e6, "MB pickle,", os.path.getsize(sys.argv[2]) / 1e6, "MB inputs")
s = steps[min(5, len(steps) - 1)]
print({k: (v.shape, str(v.dtype)) if isinstance(v, np.ndarray) else v if not isinstance(v, list) else len(v) for k, v in s.items()})
shape = s["inputs_shape"]; x = np.memmap(sys.argv[2], np.int16, "r").reshape(-1, *shape)
def bf16(a): return (a.astype(np.int32) << 16).view(np.float32)
staged = [k for k, s in enumerate(steps) if s["staged"]]
print("staged", len(staged), "layers a step", sorted({len(s["routes"]) for s in steps}), "rows", np.unique([s["rows"] for s in steps], return_counts=True))
right = np.zeros(8); seen = np.zeros(8)
for k in staged:
    s = steps[k]; seq, n, cut = s["misc"]
    if k < staged[0] + 6:
        print(k, "seq,n,cut", s["misc"], "ids", s["ids"][:8], "conf", s["conf"][:8].round(3), "live rows", [(int((r >= 0).all(1).sum())) for r in s["routes"][::13]], "missing", sum(map(len, s["missing"])),
              "|state|", np.linalg.norm(bf16(s["state"]), axis=1).round(1), "|target|", None if s["target"] is None else np.linalg.norm(bf16(s["target"])).round(1),
              "|inputs| of layers 0, 20, 39", np.linalg.norm(bf16(np.array(x[s["inputs"]][[0, 20, 39]])), axis=2).round(1).tolist())
    if s["inputs"] != k: bad.append(k)
    if n > 1 and seq != n:
        for j in range(1, min(n, 8)):
            m = k + j
            if m < len(steps) and steps[m]["staged"] and steps[m]["misc"][0] - steps[m]["misc"][1] == seq - n + j:
                seen[j] += 1; right[j] += steps[m]["ids"][0] == s["ids"][j]
            else: break
print("inputs out of step:", len(bad)); print("draft j is the text's token:", (right / np.maximum(seen, 1)).round(3)[1:], seen[1:])
t = np.array([s["t"] for s in steps]); d = np.diff(t); print("ms a step, median", np.median(d) * 1000, "written by the log, ms a step", (steps[-1]["spent_ns"] - steps[0]["spent_ns"]) / len(steps) / 1e6)
