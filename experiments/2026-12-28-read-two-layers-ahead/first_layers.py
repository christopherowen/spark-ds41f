"""usage: first_layers.py GUESSES.pkl OUT.json [CPUS]    What would guesses for the first layers with experts give, read while
the drive idles between two steps (head, drafter, first layers)?

On top of the best plan for the next layer (replay.py, guesser b, sent while the CPU waits). Guesses that land before the
first routes are known are simply in memory: the drive reads what fits in the recorded gap. Which missing experts are named
is drawn at random with the share a guesser finds, and wrong names are added until its share of right ones is met.
"""
import json, sys
from multiprocessing import Pool

import numpy as np

import replay as R

# share of the missing experts named, share of the names that are right
GUESSERS = {"perfect": (1.0, 1.0), "b, one layer before": (0.59, 0.495), "b, three layers before": (0.32, 0.56), "a token's own history, 23% right": (0.23, 0.23), "a token's own history, 15% right": (0.15, 0.15)}


def gaps(use):
    """ms from the last read of a step, or its last routes, to the first routes of the next."""
    return np.array([s["T"][-1] - max(v for v in (s["w2"][-1], s["w13"][-1], s["T"][-2]) if v) for s in use])


def before(s, c, first, named, right, gap, rng):
    """The step with the guesses for its ``first`` layers that landed in time in memory; and how many were wrong."""
    room = int(max(0.0, (gap - c["lat"]) * c["rate"] / (R.P13 + R.P2)))
    wanted = [(l, e) for l in range(first) for e in s["cold"][l] if rng.random() < named]
    wrong = rng.binomial(max(0, round(len(wanted) / right)), 1 - right) if right < 1 else 0
    order = wanted + [None] * wrong
    rng.shuffle(order); order = order[:room]
    there = {tuple(w) for w in order if w is not None}
    return dict(s, cold=[[e for e in cold if (l, e) not in there] for l, cold in enumerate(s["cold"])], there=there), sum(w is None for w in order)


def job(a):
    first, name, gap, c, policy = a
    named, right = GUESSERS[name]; pol = R.build(policy); inner = pol["guess"]; rng = np.random.default_rng(7); out = []
    for s in R.work:
        if not s["test"]:
            continue
        s2, wrong = before(s, c, first, named, right, gap, rng) if first else (dict(s, there=set()), 0)
        pol["guess"] = lambda q, l, behind, queued: [g for g in inner(q, l, behind, queued) if (g[0], g[1]) not in q["there"]]
        z = R.replay(s2, c, pol)
        out.append((z[0] + R.SLOT * (z[3] + wrong) * c["per_missing"], len(s2["there"]), wrong))
    return np.array(out, float).mean(0)


def main():
    train, test = [s for s in R.work if not s["test"]], [s for s in R.work if s["test"]]
    c = R.fit(train); c.update(rate=c["mib_per_ms"], lat=c["latency"], over=0.0, per_missing=1.12)
    c["own2"] = max(0.0, c["after2"][2]); c["own13"] = 2 * c["own2"]
    r = np.mean([R.replay(s, c, R.build(dict(kind="today", pump="calls")))[0] for s in train])
    c["over"] = float((np.mean([s["T"][-1] - s["T"][0] for s in train]) - r) / np.mean([sum(1 for m in s["missing"] if m) for s in train]))
    today = dict(kind="today", pump="calls")
    best = dict(kind="guess", guesser="b", far=(), near="b", limit=1.0, limit1=0.2, most=2, pump="always", window=8, launch_first=True, gpu=0.010)
    g = gaps(R.work)
    print("gap between the last read or routes of a step and the first routes of the next, ms: median, p10, p90", np.round(np.quantile(g, (0.5, 0.1, 0.9)), 2).tolist())
    print("missing experts of layers 0, 1, 2, 3 and all, test prompts:", [round(float(np.mean([len(s["cold"][l]) for s in test])), 2) for l in range(4)], round(float(np.mean([sum(map(len, s["cold"])) for s in test])), 1))
    print("share of the steps with nothing missing in layer 0:", round(float(np.mean([not s["cold"][0] for s in test])), 2))
    items = [(0, "perfect", 0.0, c, today), (0, "perfect", 0.0, c, best)] + [(k, n, gap, c, best) for gap in (10.0, 5.0) for n in GUESSERS for k in (1, 2, 3)]
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 16) as pool:
        out = pool.map(job, items, chunksize=1)
    rows = []
    for (k, n, gap, _, p), (ms, right, wrong) in zip(items, out):
        label = ("today" if p is today else "best plan for the next layer") if not k else f"  and {n}, first {k} layers, {gap:.0f} ms"
        rows.append(dict(label=label, ms=ms, right=right, wrong=wrong))
        print(f"{label:62s} {ms:6.1f} ms, {100 * (1 - ms / out[0][0]):4.1f}% shorter than today, {100 * (1 - ms / out[1][0]):4.1f}% than the best plan; right {right:4.1f} wrong {wrong:4.1f}", flush=True)
    json.dump(rows, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
