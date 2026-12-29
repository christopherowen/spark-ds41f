#!/usr/bin/env python3
"""usage: nearer.py BEFORE.json AFTER.json   Which build's next turns are nearer to every row through every layer?

Two runs of turns.py with the same conversations. The distance at a word is half the sum of the differences between the
probabilities of the most likely words (0: the same, 1: nothing in common). It is taken at the first word, and as the mean over the
words up to and including the first one where the two builds part, because up to there both answer the same tokens. "whole" is
the same conversation with nothing cached, as DeepSeek serves a prompt."""
import json
import sys
from math import comb, exp

before, after = ({(row["text"], row["second"]): row for row in json.load(open(path))["rows"]} for path in sys.argv[1:3])
both = [(before[key], after[key]) for key in before if key in after]


def distance(got, word):
    mine, reference = ({k: exp(v) for k, v in top.items()} for top in (got["top"][word], got["reference"][word]))
    return sum(abs(mine.get(k, 0) - reference.get(k, 0)) for k in mine.keys() | reference.keys()) / 2


def chance(better, worse):
    """How likely a split at least this uneven is if neither side were nearer."""
    n = better + worse
    return min(1.0, 2 * sum(comb(n, k) for k in range(max(better, worse), n + 1)) / 2 ** n) if n else 1.0


print("tokens  new  same words | first word: before  after  whole | mean to where they part: before  after")
pairs = []
for b, a in both:
    if b["prompt"] != a["prompt"]:
        print(len(b["prompt"]), "the first turns differ, not compared")
        continue
    x, y, whole = b["got"]["0"], a["got"]["0"], a["got"].get("whole")
    same = [p == q for p, q in zip(x["ids"], y["ids"])]
    part = same.index(False) if False in same else len(same)
    upto = range(min(part + 1, len(same)))
    first = [distance(g, 0) if g else None for g in (x, y, whole)]
    mean = [sum(distance(g, w) for w in upto) / len(upto) for g in (x, y)]
    pairs.append((part < len(same), first, mean))
    print(f"{len(b['prompt']):6} {b['added']:4} {part:6} of {len(same)} | {first[0]:18.4f} {first[1]:6.4f} {'' if first[2] is None else format(first[2], '.4f'):>6} | "
          f"{mean[0]:31.4f} {mean[1]:6.4f}")
for name, chosen in (("all conversations", pairs), ("answers that differ", [p for p in pairs if p[0]])):
    if not chosen:
        continue
    for what, k in (("first word", 1), ("mean to where they part", 2)):
        nearer, farther = sum(p[k][1] < p[k][0] for p in chosen), sum(p[k][1] > p[k][0] for p in chosen)
        middle = [sum(p[k][i] for p in chosen) / len(chosen) for i in (0, 1)]
        print(f"{name}, {what}: the repair is nearer in {nearer}, farther in {farther}, equal in {len(chosen) - nearer - farther} "
              f"(by chance {chance(nearer, farther):.3f}); mean distance {middle[0]:.4f} before, {middle[1]:.4f} after")
near = [(p[1][1], p[1][2]) for p in pairs if p[1][2] is not None]
print(f"continued against whole, first word: continued nearer in {sum(c < w for c, w in near)}, farther in {sum(c > w for c, w in near)}; "
      f"mean distance {sum(c for c, _ in near) / len(near):.4f} and {sum(w for _, w in near) / len(near):.4f}")
for name, run in (("before", before), ("after", after)):
    took = sorted(run[key]["got"]["0"]["seconds"] for key in before if key in after)
    print(f"{name}: a next turn of 48 words took {took[len(took) // 2]:.3f} s in the middle, {sum(took) / len(took):.3f} s on average")
