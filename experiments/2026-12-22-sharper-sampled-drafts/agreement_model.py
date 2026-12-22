"""How often a sharpened drafter picks the target's own draw under shared noise.

Synthetic target and drafter distributions are searched until they reproduce what was
recorded for this drafter. The kept settings then say what each sharpening would do. The
agreement of one pair is exact: P(argmax(log p + g) == argmax(log q + g)) is
sum_x 1 / sum_y max(p_y / p_x, q_y / q_x). Standard library only, about 30 s a fit:

    python3 -I agreement_model.py SEED SHARED_OVER_TOP

SHARED_OVER_TOP is acceptance with shared noise over acceptance of the drafter's top token.
The recorded releases put it near 0.985, but their checkpoints differ, so try 0.92 and 1.04.
"""

import math
import random
import sys

VOCAB = 48
SCALES = (0.8, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0)
RANGES = {"mu": (0.0, 1.8), "spread": (0.5, 1.6), "decay": (0.5, 3.0), "slope": (0.6, 2.2), "error": (0.2, 2.5)}
# experiments/2026-11-18-draft-accuracy-sizing and 2026-11-17-draft-calibration-sizing.
RIGHT = 0.67
GAP_AT_HIT = (2.0, 4.8, 9.5)
GAP_AT_MISS = (0.39, 0.92, 1.77)
MISS_RANKS = (0.34, 0.30, 0.215, 0.14)  # rank 2, 3-5, 6-20, later


def log_softmax(logits):
    top = max(logits)
    total = top + math.log(sum(math.exp(x - top) for x in logits))
    return [x - total for x in logits]


def agreement(p, q):
    return sum(
        1.0 / sum(math.exp(max(p[y] - p[x], q[y] - q[x])) for y in range(VOCAB))
        for x in range(VOCAB)
        if p[x] >= -9 or q[x] >= -9  # the tokens left out hold under 0.6%
    )


def pairs(n, rng, mu, spread, decay, slope, error):
    """Drafter logits that fall with rank, and target logits slope * drafter + error."""
    out = []
    for _ in range(n):
        gap = math.exp(rng.gauss(mu, spread))
        q = [0.0] + [-gap - decay * math.log(r) - 0.25 * abs(rng.gauss(0, 1)) for r in range(1, VOCAB)]
        p = [slope * x + error * rng.gauss(0, 1) for x in q]
        out.append((log_softmax(p), log_softmax(q)))
    return out


def quartiles(values):
    values = sorted(values) or [0.0]
    return [values[int(len(values) * f)] for f in (0.25, 0.5, 0.75)]


def describe(sample, rng):
    hit, miss, ranks, top, plain, shared = [], [], [0] * 4, 0.0, 0.0, 0.0
    for p, q in sample:
        order = sorted(range(VOCAB), key=lambda i: -q[i])
        gap = q[order[0]] - q[order[1]]
        top += math.exp(p[order[0]])
        plain += sum(math.exp(min(a, b)) for a, b in zip(p, q))
        shared += agreement(p, q)
        rank = order.index(rng.choices(range(VOCAB), [math.exp(x) for x in p])[0]) + 1
        (hit if rank == 1 else miss).append(gap)
        if rank > 1:
            ranks[0 if rank == 2 else 1 if rank <= 5 else 2 if rank <= 20 else 3] += 1
    n = len(sample)
    return {
        "right": len(hit) / n, "hit": quartiles(hit), "miss": quartiles(miss),
        "ranks": [r / max(1, len(miss)) for r in ranks],
        "top": top / n, "plain": plain / n, "shared": shared / n,
    }


def loss(seen, shared_over_top):
    error = ((seen["right"] - RIGHT) / 0.03) ** 2
    for values, recorded in ((seen["hit"], GAP_AT_HIT), (seen["miss"], GAP_AT_MISS)):
        error += sum((math.log(max(a, 1e-3) / b) / 0.25) ** 2 for a, b in zip(values, recorded))
    error += sum(((a - b) / 0.06) ** 2 for a, b in zip(seen["ranks"], MISS_RANKS))
    # Drafts sampled from the drafter's own distribution added 0.1 to 0.5% tokens a step.
    error += ((seen["plain"] / seen["top"] - 1.0) / 0.03) ** 2
    return error + ((seen["shared"] / seen["top"] - shared_over_top) / 0.02) ** 2


def tokens_a_step(accept, rows=2.5):
    """One token plus the drafts kept, at the recorded 2.5 verified drafts a step."""
    total = survive = 1.0
    for draft in range(5):
        survive *= accept
        total += min(1.0, max(0.0, rows - draft)) * survive
    return total


def main(seed, shared_over_top):
    rng, best = random.Random(seed), None
    for trial in range(200):
        if trial < 50:
            setting = {k: rng.uniform(*r) for k, r in RANGES.items()}
        else:
            setting = {k: max(0.05, v * math.exp(rng.gauss(0, 0.12))) for k, v in best[1].items()}
        draw = random.Random(seed * 1000 + 7)
        score = loss(describe(pairs(200, draw, **setting), draw), shared_over_top)
        if best is None or score < best[0]:
            best = (score, setting)
    draw = random.Random(seed + 99)
    sample = pairs(1000, draw, **best[1])
    seen = describe(sample, draw)
    accept = {
        s: sum(agreement(p, log_softmax([s * x for x in q])) for p, q in sample) / len(sample) for s in SCALES
    }
    gains = " ".join(f"{s}:{100 * (tokens_a_step(a) / tokens_a_step(accept[1.0]) - 1):+.1f}%" for s, a in accept.items())
    print(f"seed {seed} shared/top {seen['shared'] / seen['top']:.3f} loss {best[0]:.1f} right {seen['right']:.2f} | {gains}")


if __name__ == "__main__":
    main(int(sys.argv[1]), float(sys.argv[2]))
