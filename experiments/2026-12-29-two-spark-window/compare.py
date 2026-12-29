#!/usr/bin/env python3
"""compare.py RUNS_DIR BOOT...: decode, first token, reads of both nodes and drafts by kind of request, and whether the answers are the same.
A boot's arm is its name up to the last dash; the first boot's arm is the reference. The last columns give each other arm's change of the
mean, marked * if all its boots are on one side of all of the reference's (with one boot of an arm this says little)."""
import bisect, json, sys
from statistics import mean

EXPERT = 8925184  # bytes of an expert's half on a node's drive
runs, boots = sys.argv[1], sys.argv[2:]


def samples(path):
    rows = [l.split() for l in open(path) if not l.startswith("gpu")]
    rows = [(float(r[0]), int(r[1]), int(r[2])) for r in rows if len(r) == 3]
    return [r[0] for r in rows], rows


def between(node, a, b):
    """Bytes read from a to b, and the lowest MemAvailable in GiB."""
    times, rows = node
    i, j = max(bisect.bisect(times, a) - 1, 0), min(bisect.bisect(times, b), len(rows) - 1)
    return rows[j][1] - rows[i][1], min(r[2] for r in rows[i:j + 1]) / 1048576


data = {}
for b in boots:
    nodes = [samples(f"{runs}/{b}/{n}.samples") for n in ("head", "peer")]
    data[b] = json.load(open(f"{runs}/{b}/client.json"))["groups"]
    for g in data[b]:
        r = g["requests"]
        start, first, end = min(x["start"] for x in r), max(x["first"] for x in r), max(x["last"] for x in r)
        g["ttft"] = mean(x["first"] - x["start"] for x in r)
        g["time"], g["tokens"] = end - min(x["first"] for x in r), sum(x["out"] - 1 for x in r)
        g["before"] = [between(n, start, first)[0] / EXPERT for n in nodes]
        g["after"] = [between(n, first, end)[0] / EXPERT for n in nodes]
        g["free"] = [between(n, start, end)[1] for n in nodes]

arms = {}
for b in boots:
    arms.setdefault(b.rsplit("-", 1)[0], []).append(b)
reference, *others = arms
names = [n for n in dict.fromkeys(g["name"] for g in data[boots[0]]) if n not in ("longest", "warm", "chat")]
answers = [n for n in names if not n.isdigit() and n != "short"]


def table(title, value, form, chosen):
    print(f"\n{title:26s}" + "".join(f"{b:>12s}" for b in boots) + "".join(f"{a:>12s}" for a in others))
    for name in chosen:
        v = {b: value([g for g in data[b] if g["name"] == name]) for b in boots}
        ref, line = [v[b] for b in arms[reference]], f"{name:26s}" + "".join(f"{v[b]:12{form}}" for b in boots)
        for a in others:
            mine = [v[b] for b in arms[a]]
            apart = min(mine) > max(ref) or max(mine) < min(ref)
            line += f"{100 * (mean(mine) / mean(ref) - 1):+10.1f}%{'*' if apart else ' '}" if mean(ref) else " " * 12
        print(line)


count = lambda gs, kind: sum(v for g in gs for k, v in g["counters"].items() if f"num_{kind}_total" in k)
table("decode, tok/s", lambda gs: sum(g["tokens"] for g in gs) / sum(g["time"] for g in gs), ".2f", answers)
table("first token, s", lambda gs: mean(g["ttft"] for g in gs), ".3f", names)
for k, node in enumerate(("head", "peer")):
    table(f"experts before it, {node}", lambda gs: mean(g["before"][k] for g in gs), ".0f", names)
    table(f"experts/1000 tokens, {node}", lambda gs: 1000 * sum(g["after"][k] for g in gs) / sum(g["tokens"] for g in gs), ".0f", answers)
table("drafts a step", lambda gs: count(gs, "draft_tokens") / max(1, count(gs, "drafts")), ".3f", answers)
table("accepted a step", lambda gs: count(gs, "accepted_tokens") / max(1, count(gs, "drafts")), ".3f", answers)
print("\nlowest MemAvailable after the first prompt, GiB   " + "   ".join(f"{b} {min(g['free'][0] for g in data[b][1:]):.1f} {min(g['free'][1] for g in data[b][1:]):.1f}" for b in boots))
shas = {b: [(g["name"], x["sha"]) for g in data[b] for x in g["requests"]] for b in boots}
for b in boots[1:]:
    differ = [x[0] for x, y in zip(shas[boots[0]], shas[b]) if x != y]
    print(f"answers of {b} against {boots[0]}: {len(shas[b]) - len(differ)} of {len(shas[b])} the same", differ or "")
for b in boots:
    twice = {}
    for g in data[b]:
        if g["name"].startswith(("one ", "again ")):
            when, kind = g["name"].split()
            twice.setdefault((kind, when), []).append(g["requests"][0]["sha"])
    same = sum(x == y for kind in ("prose", "code") for x, y in zip(twice[kind, "one"], twice[kind, "again"]))
    print(f"{b}: {same} of 4 questions got the same answer again at the end")
