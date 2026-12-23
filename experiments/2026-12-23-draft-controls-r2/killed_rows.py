#!/usr/bin/env python3
"""Do prompts differ in how often a killed row would have been accepted?

usage: python3 killed_rows.py --control FILE [FILE ...] --cut FILE [FILE ...]

Reads the ``sweep`` files of a recorded run (scripts/acceptance_sweep.py, one JSON line a
prompt), several boots a side. It needs no GPU and no new run. Greedy output is the same on
both sides, so for a prompt

    killed rows = steps x (verified a step, control - cut)
    lost        = steps x (accepted a step, control - cut)

and lost / killed is how often the killed rows were right. The correction for each request
can only help if that differs between prompts by more than the counts explain.
"""
import argparse
import json
from collections import defaultdict


def boots(paths):
    prompts = defaultdict(list)
    for path in paths:
        with open(path, encoding="utf-8") as lines:
            for line in lines:
                row = json.loads(line) if line.strip() else {}
                if "prompt" in row:
                    prompts[row["prompt"]].append(row)
    return {
        prompt: {
            key: sum(row[key] for row in rows) / len(rows)
            for key in ("tokens", "verified_per_draft", "accepted_per_draft")
        }
        for prompt, rows in prompts.items()
    }


def compare(control, cut):
    rows = []
    for prompt in sorted(control.keys() & cut.keys()):
        a, b = control[prompt], cut[prompt]
        steps = a["tokens"] / (1.0 + a["accepted_per_draft"])
        killed = steps * (a["verified_per_draft"] - b["verified_per_draft"])
        lost = steps * (a["accepted_per_draft"] - b["accepted_per_draft"])
        if killed >= 1.0:
            rows.append((prompt, killed, lost))
    return rows


def spread(rows):
    """The overall share, and Cochran's Q of the prompts' shares against it."""
    killed, lost = sum(r[1] for r in rows), sum(r[2] for r in rows)
    share = lost / killed
    expected = max(share * (1.0 - share), 1e-9)
    return share, sum(k * (right / k - share) ** 2 for _, k, right in rows) / expected


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--control", nargs="+", required=True)
    parser.add_argument("--cut", nargs="+", required=True)
    args = parser.parse_args()
    rows = compare(boots(args.control), boots(args.cut))
    if len(rows) < 3:
        raise SystemExit("fewer than three prompts lost a row: nothing to compare")
    print(f"{'prompt':>6} {'killed':>8} {'right':>7}")
    for prompt, killed, lost in rows:
        print(f"{prompt:>6} {killed:>8.1f} {lost / killed:>7.0%}")
    share, q = spread(rows)
    freedom = len(rows) - 1
    # The 95% point of chi-squared, by Wilson and Hilferty's approximation.
    limit = freedom * (1 - 2 / (9 * freedom) + 1.645 * (2 / (9 * freedom)) ** 0.5) ** 3
    print(f"\nall prompts: {share:.0%} of the killed rows were right")
    print(f"spread between prompts: Q = {q:.1f}, chance alone stays under {limit:.1f} 19 times in 20")
    print("prompts differ" if q > limit else "no difference between prompts beyond chance")


if __name__ == "__main__":
    main()
