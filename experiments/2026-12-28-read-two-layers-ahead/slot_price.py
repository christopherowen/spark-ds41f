"""usage: slot_price.py GUESSES.pkl    How many more experts a step reads when a few slots hold wrong guesses.

Replays the recorded routes through a cache that keeps the experts with the highest fading use count, at several sizes.
Only the slope is used: missing experts a step per slot.
"""
import pickle, sys
import numpy as np

steps = pickle.load(open(sys.argv[1], "rb"))["steps"]
nL, E = len(steps[0]["layers"]), 384
held = np.zeros((nL, E), bool)
for l in range(1, nL):
    held[l] = np.unpackbits(steps[0]["layers"][l - 1]["held"][0])[:E]
SIZE = int(held.sum() * nL / (nL - 1))
real = np.mean([sum(len(x["missing"]) for x in s["layers"]) for s in steps[200:]])
print("slots", SIZE, "measured missing", round(real, 1))
for fade in (0.97, 0.985, 0.993):
    out = []
    for size in (SIZE - 200, SIZE - 60, SIZE, SIZE + 60, SIZE + 200):
        score = held * 1.0; here = held.copy(); miss = []
        for s in steps:
            m = 0
            for l, x in enumerate(s["layers"]):
                u = x["used"]; score[l, u] += 1; new = u[~here[l, u]]; m += len(new); here[l, new] = True
                over = int(here.sum()) - size
                if over > 0:
                    v = np.where(here, score, np.inf); v[l, u] = np.inf
                    here.reshape(-1)[np.argpartition(v.reshape(-1), over)[:over]] = False
            score *= fade; miss.append(m)
        out.append(np.mean(miss[200:]))
    print("fade", fade, "missing", np.round(out, 2), "per slot", round((out[0] - out[-1]) / 400, 4))
