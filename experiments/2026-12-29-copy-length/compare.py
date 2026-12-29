#!/usr/bin/env python3
"""compare.py [--answers] RUNS_DIR BOOT...: what client.py measured, by group, for each boot.

A boot's arm is its name up to the last dash. The first boot's arm is the reference. The last columns give each other arm's change of the mean,
marked * if all its boots are on one side of all of the reference's. A plain boot has no copying groups; its other groups are compared.
--answers: only whether the answers are the first boot's, group by group; exit status 1 if not."""
import json, sys

only_answers = sys.argv[1] == "--answers"
runs, *boots = sys.argv[1 + only_answers:]
data = {b: json.load(open(f"{runs}/{b}/client.json"))["groups"] for b in boots}
arms = {}
for b in boots:
    arms.setdefault(b.rsplit("-", 1)[0], []).append(b)
reference, *others = arms
names = [n for n in dict.fromkeys(g["name"] for b in boots for g in data[b]) if n != "warm"]


def table(title, value, form):
    print(f"\n{title:18s}" + "".join(f"{b:>11s}" for b in boots) + "".join(f"{a:>10s}" for a in others))
    for name in names:
        v = {b: value([g for g in data[b] if g["name"] == name]) if any(g["name"] == name for g in data[b]) else None for b in boots}
        line = f"{name:18s}" + "".join(f"{v[b]:11{form}}" if v[b] is not None else f"{'-':>11s}" for b in boots)
        ref = [v[b] for b in arms[reference] if v[b] is not None]
        for a in others:
            mine = [v[b] for b in arms[a] if v[b] is not None]
            if not mine or not ref or not sum(ref):
                line += " " * 10; continue
            apart = len(mine) + len(ref) > 2 and (min(mine) > max(ref) or max(mine) < min(ref))
            line += f"{100 * (sum(mine) / len(mine) / (sum(ref) / len(ref)) - 1):+8.1f}%{'*' if apart else ' '}"
        print(line)


if not only_answers:
    table("decode, tok/s", lambda gs: sum(r["out"] - 1 for g in gs for r in g["requests"])
          / sum(g["last"] - min(r["first"] for r in g["requests"]) for g in gs), ".2f")
    table("first token, s", lambda gs: sum(r["first"] - r["t0"] for g in gs for r in g["requests"]) / sum(len(g["requests"]) for g in gs), ".3f")
    table("GB, first token", lambda gs: sum(g["gb_first"] for g in gs), ".1f")
    table("GB, decode", lambda gs: sum(g["gb_decode"] for g in gs), ".1f")
    table("whole group, s", lambda gs: sum(g["last"] - g["t0"] for g in gs), ".1f")
    print(f"\n{'lowest free, GiB':18s}" + "".join(f"{min(g['available_gib'] for g in data[b]):11.2f}" for b in boots))
wrong = False
first = {}
for g in data[boots[0]]:
    first.setdefault(g["name"], []).append([r["sha"] for r in g["requests"]])
for b in boots[1:]:
    mine, differ, asked = {}, [], 0
    for g in data[b]:
        mine.setdefault(g["name"], []).append([r["sha"] for r in g["requests"]])
    for name in set(mine) & set(first):
        pairs = [(x, y) for p, q in zip(first[name], mine[name]) for x, y in zip(p, q)]
        asked += len(pairs); differ += [name] * sum(x != y for x, y in pairs)
    wrong |= bool(differ)
    print(f"{b}: same answers {asked - len(differ)} of {asked}, different: {sorted(differ)}")
sys.exit(1 if only_answers and wrong else 0)
