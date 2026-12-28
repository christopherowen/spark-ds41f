#!/usr/bin/env python3
"""compare.py RUNS_DIR BOOT...: decode, first token, reads and drafts by group, and whether the answers are the same as in the
first boot. A boot's arm is its name up to the last dash: `with-2` is a boot of `with`; the first boot's arm is the reference.

The last columns give each other arm's change of the mean, marked * if all its boots are on one side of all of the reference's."""
import json, sys

runs, boots = sys.argv[1], sys.argv[2:]
data = {b: json.load(open(f"{runs}/{b}/client.json"))["groups"] for b in boots}
arms = {}
for b in boots:
    arms.setdefault(b.rsplit("-", 1)[0], []).append(b)
reference, *others = arms
names = list(dict.fromkeys(g["name"] for g in data[boots[0]]))


def decode(groups):
    """Tokens after the first ones over the time from the first token of a group to its last."""
    return (sum(r["out"] - 1 for g in groups for r in g["requests"])
            / sum(max(r["last"] for r in g["requests"]) - min(r["first"] for r in g["requests"]) for g in groups))


def first(groups):
    return sum(r["first"] - r["t0"] for g in groups for r in g["requests"]) / sum(len(g["requests"]) for g in groups)


def whole(groups):
    return sum(max(r["last"] for r in g["requests"]) - min(r["t0"] for r in g["requests"]) for g in groups)


def count(groups, kind):
    return sum(v for g in groups for k, v in g["counters"].items() if f"num_{kind}_total" in k)


def table(title, value, form, chosen=names):
    print(f"\n{title:18s}" + "".join(f"{b:>12s}" for b in boots) + "".join(f"{a:>12s}" for a in others))
    for name in chosen:
        v = {b: value([g for g in data[b] if g["name"] == name]) for b in boots}
        line = f"{name:18s}" + "".join(f"{v[b]:12{form}}" for b in boots)
        ref = [v[b] for b in arms[reference]]
        for a in others:
            mine = [v[b] for b in arms[a]]
            apart = min(mine) > max(ref) or max(mine) < min(ref)
            line += f"{100 * (sum(mine) / len(mine) / (sum(ref) / len(ref)) - 1):+10.1f}%{'*' if apart else ' '}" if sum(ref) else " " * 12
        print(line)


table("decode, tok/s", decode, ".2f")
table("first token, s", first, ".3f")
table("whole group, s", whole, ".1f")
table("GB, first token", lambda gs: sum(g["gb_first"] for g in gs), ".1f")
table("GB, decode", lambda gs: sum(g["gb_decode"] for g in gs), ".1f")
EXPERT_MB = 17.846272  # on the drive; its few other reads count in
table("experts read, /1000", lambda gs: 1e6 * sum(g["gb_decode"] for g in gs) / EXPERT_MB / sum(r["out"] - 1 for g in gs for r in g["requests"]), ".0f")
table("request-steps", lambda gs: count(gs, "drafts"), ".0f")
table("drafts a step", lambda gs: count(gs, "draft_tokens") / max(1, count(gs, "drafts")), ".3f")
table("accepted a step", lambda gs: count(gs, "accepted_tokens") / max(1, count(gs, "drafts")), ".3f")
print("\nall groups, s     " + "".join(f"{whole(data[b]):12.1f}" for b in boots))
print("lowest free, GiB  " + "".join(f"{min(g['available_gib'] for g in data[b]):12.2f}" for b in boots))
answers = {b: [(g["name"], r["sha"]) for g in data[b] for r in g["requests"]] for b in boots}
for b in boots[1:]:
    differ = [x[0] for x, y in zip(answers[boots[0]], answers[b]) if x != y]
    print(b, "same answers", len(answers[b]) - len(differ), "of", len(answers[b]), "different:", differ)
