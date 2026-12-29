#!/usr/bin/env python3
"""compare.py RUNS_DIR BOOT...: what client.py measured, by group, for each boot.

A boot's arm is its name up to the last dash: `with-2` is a boot of `with`. The first boot's arm is the reference. The last columns
give each other arm's change of the mean, marked * if all its boots are on one side of all of the reference's.
With --answers before RUNS_DIR only the last lines, and exit status 1 if an answer is not the first boot's."""
import json, sys

only_answers = sys.argv[1] == "--answers"
runs, *boots = sys.argv[1 + only_answers:]
whole = {b: json.load(open(f"{runs}/{b}/client.json")) for b in boots}
data = {b: whole[b]["groups"] for b in boots}
arms = {}
for b in boots:
    arms.setdefault(b.rsplit("-", 1)[0], []).append(b)
reference, *others = arms
names = [n for n in dict.fromkeys(g["name"] for g in data[boots[0]]) if n != "warm"]


def table(title, value, form, chosen=names):
    if only_answers:
        return
    print(f"\n{title:24s}" + "".join(f"{b:>12s}" for b in boots) + "".join(f"{a:>12s}" for a in others))
    for name in chosen:
        v = {b: value(b, [g for g in data[b] if g["name"] == name]) for b in boots}
        line, ref = f"{name:24s}" + "".join(f"{v[b]:12{form}}" for b in boots), [v[b] for b in arms[reference]]
        for a in others:
            mine = [v[b] for b in arms[a]]
            apart = len(mine) + len(ref) > 2 and (min(mine) > max(ref) or max(mine) < min(ref))
            line += f"{100 * (sum(mine) / len(mine) / (sum(ref) / len(ref)) - 1):+10.1f}%{'*' if apart else ' '}" if sum(ref) else " " * 12
        print(line)


def counted(g, name):
    return sum(v for k, v in g["counters"].items() if k.endswith(name))


table("decode, tok/s", lambda b, gs: sum(r["out"] - 1 for g in gs for r in g["requests"])
      / sum(g["last"] - min(r["first"] for r in g["requests"]) for g in gs), ".2f")
table("first token, s", lambda b, gs: sum(r["first"] - r["t0"] for g in gs for r in g["requests"]) / sum(len(g["requests"]) for g in gs), ".3f")
table("GB, first token", lambda b, gs: sum(g["gb_first"] for g in gs), ".1f")
table("GB, decode", lambda b, gs: sum(g["gb_decode"] for g in gs), ".1f")
parts = [n for n in names if any("at_60" in g for g in data[boots[0]] if g["name"] == n)]
if parts:  # the answers after long prompts: up to the 60th token, and from there to the end
    table("tok/s to the 60th", lambda b, gs: sum(g["at_60"]["tokens"] - g["at_60"]["first_tokens"] for g in gs)
          / sum(g["at_60"]["t"] - g["first"] for g in gs), ".2f", parts)
    table("tok/s from the 60th on", lambda b, gs: sum(g["requests"][0]["out"] - g["at_60"]["tokens"] for g in gs)
          / sum(g["last"] - g["at_60"]["t"] for g in gs), ".2f", parts)
    table("GB, to the 60th", lambda b, gs: sum(g["at_60"]["gb"] for g in gs), ".1f", parts)
    table("GB, from the 60th on", lambda b, gs: sum(g["gb_decode"] - g["at_60"]["gb"] for g in gs), ".1f", parts)
table("drive, GB/s in decode", lambda b, gs: sum(g["gb_decode"] for g in gs) / sum(g["last"] - g["first"] for g in gs), ".2f")
table("GB/1000 tokens, decode", lambda b, gs: 1000 * sum(g["gb_decode"] for g in gs) / sum(r["out"] - 1 for g in gs for r in g["requests"]), ".1f")
table("drafts a request, step", lambda b, gs: sum(counted(g, "num_draft_tokens_total") for g in gs) / max(1, sum(counted(g, "num_drafts_total") for g in gs)), ".2f")
table("whole group, s", lambda b, gs: sum(g["last"] - g["t0"] for g in gs), ".1f")
if not only_answers:
    print(f"\n{'all groups, s':24s}" + "".join(f"{sum(g['last'] - g['t0'] for g in data[b] if g['name'] != 'warm'):12.1f}" for b in boots))
    print(f"{'lowest free, GiB':24s}" + "".join(f"{min(g['available_gib'] for g in data[b]):12.2f}" for b in boots))

wrong = False
answers = {b: [(g["name"], r["sha"]) for g in data[b] for r in g["requests"]] for b in boots}
for b in boots[1:]:
    differ = [x[0] for x, y in zip(answers[boots[0]], answers[b]) if x != y]
    wrong |= bool(differ)
    print(f"{b}: same answers {len(answers[b]) - len(differ)} of {len(answers[b])}, different: {differ}")
sys.exit(1 if only_answers and wrong else 0)
