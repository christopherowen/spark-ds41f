#!/usr/bin/env python3
"""compare.py RUNS_DIR BOOT...: decode, first token, reads and drafts by group, and whether the answers are the same.

A group is named by its kind and its place in the order, so work before and after the copying stays apart."""
import json, sys

runs, boots = sys.argv[1], sys.argv[2:]
data = {b: json.load(open(f"{runs}/{b}/client.json"))["groups"] for b in boots}
keys = list(dict.fromkeys((g["at"], g["name"]) for g in data[boots[0]]))


def of(boot, key):
    return [g for g in data[boot] if (g["at"], g["name"]) == key]


def decode(groups):
    """Tokens after the first ones over the time from the first token of a group to its last."""
    ok = [[r for r in g["requests"] if "error" not in r] for g in groups]
    return sum(r["out"] - 1 for g in ok for r in g) / sum(max(r["last"] for r in g) - min(r["first"] for r in g) for g in ok)


def table(title, value, form):
    print(f"\n{title:16s}" + "".join(f"{b:>16s}" for b in boots))
    for k in keys:
        print(f"{k[0]} {k[1]:14s}" + "".join(f"{value(of(b, k)):16{form}}" for b in boots))


def per(groups, a, b):
    return sum(g["counters"].get(a, 0) for g in groups) / max(1, sum(g["counters"].get(b, 0) for g in groups))


table("decode, tok/s", decode, ".2f")
table("first token, s", lambda gs: sum(g["ttft"] for g in gs) / len(gs), ".3f")
table("read, GB", lambda gs: sum(g["gb"] for g in gs), ".1f")
table("request-steps", lambda gs: sum(g["counters"].get("drafts", 0) for g in gs), ".0f")
table("drafts a step", lambda gs: per(gs, "draft_tokens", "drafts"), ".2f")
table("accepted a step", lambda gs: per(gs, "accepted_tokens", "drafts"), ".2f")
print("\nlowest memory available, GiB", {b: min(g["lowest_available_gib"] for g in data[b]) for b in boots})
first = [(g["name"], r.get("sha")) for g in data[boots[0]] for r in g["requests"]]
for b in boots[1:]:
    other = [(g["name"], r.get("sha")) for g in data[b] for r in g["requests"]]
    differ = [x[0] for x, y in zip(first, other) if x != y]
    print(b, "same answers", len(first) - len(differ), "of", len(first), "different:", differ)
