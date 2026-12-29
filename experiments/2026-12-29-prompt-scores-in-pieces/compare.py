#!/usr/bin/env python3
"""compare.py BEFORE/client.json AFTER/client.json: equal answers and scores, and what the prompts with scores took of the memory."""
import json, sys

before, after = (json.load(open(p))["requests"] for p in sys.argv[1:3])
key = lambda r: (r["group"], r["prompt"])
level = lambda r: r["available_gib"] + r["lists_gib"]


def taken(rows, group):
    """The level before the group's first prompt and after its last."""
    at = [i for i, r in enumerate(rows) if r["group"] == group]
    return (level(rows[at[0] - 1]), level(rows[at[-1]]), len(at)) if at and at[0] else None


pairs, left = [], list(before)
for r in after:
    match = next((b for b in left if key(b) == key(r)), None)
    if match:
        left.remove(match); pairs.append((match, r))
for name, kind in (("answers", False), ("scores", True)):
    some = [(a, b) for a, b in pairs if a["group"].startswith("scores") == kind]
    print(f"{name}: {sum(a['sha'] == b['sha'] for a, b in some)} of {len(some)} equal")
    for a, b in some:
        if a["sha"] != b["sha"]: print("  differs:", key(b))
for name, rows in (("before", before), ("after", after)):
    for group in ("scores", "scores-rising"):
        got = taken(rows, group)
        if got: print(f"{name}, {group}: {got[2]} prompts, available plus lists {got[0]:.2f} -> {got[1]:.2f} GiB ({got[1] - got[0]:+.2f})")
for r in after:
    if r["group"].startswith(("41K", "138K")): print(f"{r['group']}: {r['prompt']} tokens, first token after {r['first_s']} s, {r['tok_s']} tok/s, answer {r['sha']}")
