"""usage: learned_from.py GUESSES.pkl OUT.json [CPUS]    The next layer's guesses of one chance model in the replay: run it on
the guesses.pkl of `guess.py ... absent` and of `guess.py ... all` (what the chance of a guess was learned from)."""
import json, sys
from multiprocessing import Pool

import numpy as np

import replay as R

if __name__ == "__main__":
    train, test = [s for s in R.work if not s["test"]], [s for s in R.work if s["test"]]
    c = R.fit(train); c.update(rate=c["mib_per_ms"], lat=c["latency"], over=0.0, per_missing=1.12)
    c["own2"] = max(0.0, c["after2"][2]); c["own13"] = 2 * c["own2"]
    today = dict(kind="today", pump="calls")
    r = np.mean([R.replay(s, c, R.build(today))[0] for s in train])
    c["over"] = float((np.mean([s["T"][-1] - s["T"][0] for s in train]) - r) / np.mean([sum(1 for m in s["missing"] if m) for s in train]))
    plan = lambda limit: dict(kind="guess", guesser="b", far=(), near="b", limit=1.0, limit1=limit, most=2, pump="always", window=8, launch_first=True, gpu=0.010)
    cost = lambda z: float(z[:, 0].mean() + R.SLOT * z[:, 3].mean() * c["per_missing"])
    limits = (0.1, 0.2, 0.3, 0.45, 0.6, 0.72); rows = []
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 16) as pool:
        z = pool.map(R.job, [(t, p, c, 1) for t in (False, True) for p in [today] + [plan(x) for x in limits]], chunksize=1)
    k = len(limits) + 1
    print(f"today {cost(z[k]):.1f} ms")
    for j, x in enumerate(limits, 1):
        rows.append(dict(limit=x, fit=1 - cost(z[j]) / cost(z[0]), test=1 - cost(z[k + j]) / cost(z[k]), asked=float(z[k + j][:, 4].mean()), wrong=float(z[k + j][:, 3].mean())))
        print("from {limit:.2f}: fit prompts {fit:.2%} shorter, test prompts {test:.2%}; asked {asked:.1f} a step, wrong {wrong:.1f}".format(**rows[-1]))
    json.dump(rows, open(sys.argv[2], "w"), indent=1)
