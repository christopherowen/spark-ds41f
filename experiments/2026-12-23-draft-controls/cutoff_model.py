#!/usr/bin/env python3
"""Tokens for the time at one stream under three rules for cutting a step's drafts.

usage: python3 cutoff_model.py [STEPS]

Needs numpy. Confidences are synthetic: each step draws five from a logistic normal whose
mean drifts from step to step, and a draft is accepted with its own confidence, so they are
calibrated by construction. A step costs 1 plus the true price per live row and a tenth of
it per dead row. The result says which rule is better and where the gain comes from, not
what a served model gains.

  fixed     the cutoff in use until now: 2p / (1 + 3p), 0.139 at a price p of 0.0875
  per step  keep the drafts that maximize the step's own tokens per cost (tp1 and tp2 until now)
  average   survival >= p x the running average of tokens per cost (this branch)
"""
import sys

import numpy as np

DRAFTS = 5
CONFIGURED = 0.035 * 2.5  # tp4-ring's price of a row at one stream
ALPHA = 0.05
# Mean and spread of the logits, the share of the spread a step's drafts have in common,
# and how much of that carries over to the next step.
TEXTS = {"prose": (0.55, 1.6, 0.40, 0.60), "agent": (1.05, 2.1, 0.45, 0.72), "code": (3.3, 2.2, 0.50, 0.70)}


def trace(rng, steps, mean, spread, shared, carry):
    drift = rng.standard_normal(steps)
    drift[1:] *= np.sqrt(1 - carry * carry)
    for step in range(1, steps):
        drift[step] += carry * drift[step - 1]
    own = rng.standard_normal((steps, DRAFTS))
    logits = mean + spread * (np.sqrt(shared) * drift[:, None] + np.sqrt(1 - shared) * own)
    confidence = 1 / (1 + np.exp(-logits))
    accepted = np.cumprod(rng.random((steps, DRAFTS)) < confidence, axis=1).sum(axis=1)
    return np.cumprod(confidence, axis=1), accepted


def tokens_per_cost(survival, price):
    """Per step, for 0 to DRAFTS live drafts."""
    tokens = 1 + np.cumsum(survival, axis=1)
    tokens = np.concatenate([np.ones((len(survival), 1)), tokens], axis=1)
    return tokens / (1 + price * (1 + np.arange(DRAFTS + 1)))


def live_drafts(rule, survival, price):
    if rule == "fixed":
        return (survival >= 2 * CONFIGURED / (1 + 3 * CONFIGURED)).sum(axis=1)
    rates = tokens_per_cost(survival, price).max(axis=1)
    if rule == "per step":
        return tokens_per_cost(survival, price).argmax(axis=1)
    live = np.empty(len(survival), int)
    average = rates[0]
    for step in range(len(survival)):
        # The host knows the confidences of the step before.
        average += ALPHA * (rates[max(step - 1, 0)] - average)
        live[step] = (survival[step] >= average * price).sum()
    return live


def speed(live, accepted, price):
    cost = 1 + price * (1 + live) + 0.1 * price * (DRAFTS - live)
    return (1 + np.minimum(accepted, live)).sum() / cost.sum()


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 60000
    print("text   true price  configured  per step  average  live drafts fixed -> average")
    for text, shape in TEXTS.items():
        survival, accepted = trace(np.random.default_rng(7), steps, *shape)
        for true in (CONFIGURED, 0.16, 0.30):
            for configured in dict.fromkeys((CONFIGURED, true)):
                live = {rule: live_drafts(rule, survival, configured) for rule in ("fixed", "per step", "average")}
                base = speed(live["fixed"], accepted, true)
                gain = [100 * (speed(live[rule], accepted, true) / base - 1) for rule in ("per step", "average")]
                print(f"{text:6s} {true:10.4f}  {configured:10.4f}  {gain[0]:+7.2f}%  {gain[1]:+6.2f}%"
                      f"  {live['fixed'].mean():.2f} -> {live['average'].mean():.2f}")


if __name__ == "__main__":
    main()
