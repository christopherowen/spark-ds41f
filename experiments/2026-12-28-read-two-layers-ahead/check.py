"""usage: check.py GUESSES.pkl    Three checks of replay.py against the recording: the bytes a step reads, the time of each kind
of layer, and whether the way to layer 1's routes, which includes waiting for token-table rows, grows with guesses."""
import os, sys
import numpy as np

src = sys.argv[1]; sys.argv = ["replay.py", src, "/dev/null"]
here = os.path.dirname(os.path.abspath(__file__))
code = open(f"{here}/replay.py").read().split("\nif __name__")[0].replace("        t = end\n", "        LAYERS.append(end - t); t = end\n")
g = dict(LAYERS=[], __name__="replayed"); exec(compile(code, "replay.py", "exec"), g)
steps, work, nL, LAYERS = g["steps"], g["work"], g["nL"], g["LAYERS"]
c = g["fit"]([s for s in work if not s["test"]]); c.update(rate=c["mib_per_ms"], lat=c["latency"], over=0.0, per_missing=1.12, own2=0.02, own13=0.04)
today = g["build"](dict(kind="today", pump="calls")); test = [s for s in work if s["test"]]
read = np.mean([(steps[s["i"] + 1]["bytes"] - steps[s["i"]]["bytes"]) / 2**20 for s in test]); need = 17.0 * np.mean([sum(map(len, s["cold"])) for s in test])
rows, z = [], []
for s in test:
    LAYERS.clear(); z.append(g["replay"](s, c, today)); real = np.diff(s["T"]); a = steps[s["i"]]
    for l in range(1, nL - 1):
        x = a["layers"][l]; used = set(x["used"].tolist()); way = [e for v, e in x["under_way"] if v == a["main"][l]]; r = sum(e in used for e in way)
        rows.append((s["missing"][l], r > 0, len(way) > r, LAYERS[l], real[l]))
print(f"test prompts: a step read {read:.0f} MiB, needed {need:.0f}; replayed {np.mean([v[5] for v in z]):.0f}")
r = np.array(rows, float)
for m in range(5):
    for right in (0, 1):
        for wrong in (0, 1):
            q = r[(r[:, 0] == m) & (r[:, 1] == right) & (r[:, 2] == wrong)]
            if len(q) > 60: print(f"missing {m}, a right guess on its way {right}, a wrong one {wrong}: {len(q):6d} layers, replayed {q[:, 3].mean():6.3f} ms, measured {q[:, 4].mean():6.3f}")
for l in (0, 13, 5, 20):
    q = np.array([(len(s["ahead"][l]), s["T"][l + 1] - s["T"][l] - c["res_row"] * min(s["live"], 8)) for s in work if not s["missing"][l]])
    print(f"layer {l} to the next routes, nothing missing, by guesses sent:", {k: (int((q[:, 0] == k).sum()), round(float(np.median(q[q[:, 0] == k, 1])), 3)) for k in range(4) if (q[:, 0] == k).sum() > 20})
