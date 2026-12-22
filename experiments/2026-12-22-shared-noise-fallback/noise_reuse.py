"""What a verifier commits when the drafts were picked with the target's own noise.

Standard library only: python3 -I noise_reuse.py
"""

import math
import random

CASES = (
    ("drafter equals target", (0.6, 0.3, 0.1), (0.6, 0.3, 0.1)),
    ("drafter flatter", (0.8, 0.15, 0.05), (0.4, 0.35, 0.25)),
    ("drafter prefers another token", (0.6, 0.3, 0.1), (0.2, 0.7, 0.1)),
    ("grammar bans the drafter's top", (0.0, 0.6, 0.4), (0.7, 0.25, 0.05)),
    ("the GPU test's pair", (0.6, 0.3, 0.08, 0.02), (0.2, 0.55, 0.1, 0.15)),
)
RULES = (
    ("top-token draft, accept or redraw", False, False),
    ("shared-noise draft, accept or redraw", True, False),
    ("shared-noise draft, target's own draw", True, True),
)


def best(probs, noise, without=None):
    return max(
        (i for i, p in enumerate(probs) if p > 0 and i != without),
        key=lambda i: math.log(probs[i]) + noise[i],
    )


def commit(target, drafter, shared, own, rng):
    noise = [-math.log(-math.log(1.0 - rng.random())) for _ in target]
    if own:
        return best(target, noise)
    draft = best(drafter, noise if shared else [0.0] * len(drafter))
    if rng.random() < target[draft]:
        return draft
    return best(target, noise, without=draft)


def main(draws=200_000):
    rng = random.Random(20261222)
    for name, target, drafter in CASES:
        print(f"{name}: target {target}")
        for rule, shared, own in RULES:
            counts = [0] * len(target)
            for _ in range(draws):
                counts[commit(target, drafter, shared, own, rng)] += 1
            seen = [c / draws for c in counts]
            off = sum(abs(a - b) for a, b in zip(seen, target)) / 2
            print(f"  {rule:38s} {' '.join(f'{x:.3f}' for x in seen)}  off by {off:.3f}")


if __name__ == "__main__":
    main()
