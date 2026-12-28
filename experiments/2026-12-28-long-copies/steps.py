#!/usr/bin/env python3
"""steps.py RUN_DIR: a recorded boot (arm.sh ... record) by group of requests.

Rows, copied rows, missing experts, time and the price of a row in each group's steps, then the price as other rules of the
fit would have had it (a replay: the drafts a step then would have had are not known). Needs numpy."""
import json, pickle, sys
from pathlib import Path
import numpy as np

RUN = Path(sys.argv[1])
SHORT = 7  # more drafts than the drafter's own block can only be a copy


def records(path):
    with open(path, "rb") as f:
        while True:
            try:
                yield pickle.load(f)
            except EOFError:
                return


def load(run):
    """[(group, [step])]: a step has its plan, its time to the next plan, and per layer the routes and the missing experts."""
    groups = json.load(open(run / "client.json"))["groups"]
    ends = [max(r["last"] for r in g["requests"] if "last" in r) for g in groups]
    out, at = [(g, []) for g in groups], 0
    step = None
    for r in records(run / "steps.pkl"):
        if r[0] == "plan":
            if step is not None:
                step["dt"] = r[1] - step["t"]
            while at < len(ends) and r[1] > ends[at] + 0.05:
                at += 1
            if at == len(ends):
                break
            step = dict(zip(("t", "slots", "drafts", "others", "budget", "cutoff", "pure", "price", "sums"), r[1:]), layers=[], dt=None)
            if r[1] >= min(q["t0"] for q in groups[at]["requests"]):
                out[at][1].append(step)
        elif r[0] == "layer" and step is not None:
            step["layers"].append(r[2:])
    return out


class Fit:
    """OnlineStepCostModel's arithmetic, with the sums kept by whatever key the rule gives."""

    def __init__(self, prior=0.38, decay=0.97):
        self.prior, self.decay, self.sums = prior, decay, {}

    def add(self, key, x, dt):
        s, g = self.sums.setdefault(key, [0.0] * 5), self.decay
        for i, v in enumerate((1.0, x, x * x, dt, x * dt)):
            s[i] = s[i] * g + v

    def price(self, key, n):
        s = self.sums.get(key)
        if s is None or s[0] < 1:
            return self.prior
        w, xm, ym = s[0], s[1] / s[0], s[3] / s[0]
        sxx, sxy = max(0.0, s[2] - w * xm * xm), s[4] - w * xm * ym
        pxx = 2.0 * n * n
        b = (sxy + pxx * ym / (1 + self.prior * xm) * self.prior) / (sxx + pxx)
        a = ym - b * xm
        if a <= 0.005 or b <= 0:
            return 0.02 if b <= 0 else self.prior
        return max(0.02, min(0.5, b / a))


RULES = {  # what a step is filed under, None to leave it out
    "as it is": lambda n, copied: (n, 0),
    "no copies": lambda n, copied: None if copied else (n, 0),
    "copies apart": lambda n, copied: (n, copied > 0),
}


if __name__ == "__main__":
    fits = {k: Fit() for k in RULES}
    print(f"{'group':12s} steps  rows  copied   ms/step  missing  price |" + "".join(f"{k:>14s}" for k in RULES))
    for g, steps in load(RUN):
        rows_, table = [], []
        for s in steps:
            n, copied = len(s["slots"]), int((s["drafts"] > SHORT).sum())
            main = [l for l in s["layers"] if l[1] == "decode" or len(l[2]) <= 256]
            live = max((int((l[2][:, 0] >= 0).sum()) for l in main if l[2].ndim == 2), default=0)
            if s["pure"]:
                rows_.append((live, copied, s["dt"] or np.nan, sum(len(l[3]) for l in s["layers"]), s["price"]))
                table.append([f.price(RULES[k](n, copied) or (n, 0), n) for k, f in fits.items()])
                if s["dt"] and 0.005 <= s["dt"] <= 1.5:
                    for k, f in fits.items():
                        key = RULES[k](n, copied)
                        if key is not None:
                            f.add(key, live, s["dt"])
        if rows_:
            m = np.nanmean(np.array(rows_, float), 0)
            print(f"{g['name']:12s} {len(rows_):5d} {m[0]:5.1f} {m[1]:7.2f} {1000 * m[2]:9.0f} {m[3]:8.1f} {m[4]:6.3f} |"
                  + "".join(f"{v:14.3f}" for v in np.mean(table, 0)))
