#!/usr/bin/env python3
"""copies.py RUNS_DIR BOOT...: the groups of four copying requests, one line a group, for the boots that exist.

Is a slower group slower because fewer drafts were verified (the price of a draft) or because more experts were missing (the choice of slots)?
`drafts`: verified drafts a request and step; `s a step` and `GB a step`: of the decode. The last lines compare the arms: all groups, and pairs of groups
with nearly the same drafts. Exit status 1 if a copied text did not get the same answer everywhere."""
import json, os, sys

runs, *boots = sys.argv[1:]
boots = [b for b in boots if os.path.exists(f"{runs}/{b}/client.json")]
lines, answers = {}, {}
print(f"{'boot':12s}{'group':12s}{'tok/s':>8s}{'drafts':>8s}{'right':>8s}{'s a step':>10s}{'GB a step':>10s}{'GB/1000 tok':>12s}{'first, s':>10s}{'GB, first':>10s}")
for boot in boots:
    for g in json.load(open(f"{runs}/{boot}/client.json"))["groups"]:
        if not g["name"].startswith("copy"):
            continue
        for r in g["requests"]:
            answers.setdefault((r.get("asked", r["prompt"]), g["name"] == "copy-four"), {}).setdefault(r["sha"], []).append(f"{boot} {g['name']}")
        count = {k.split(":")[-1]: v for k, v in g["counters"].items()}
        plans, drafts = count["spec_decode_num_drafts_total"], count["spec_decode_num_draft_tokens_total"]
        seconds, tokens = g["last"] - min(r["first"] for r in g["requests"]), sum(r["out"] - 1 for r in g["requests"])
        steps = plans / len(g["requests"])  # a little too few: requests end at different steps
        line = dict(rate=tokens / seconds, drafts=drafts / plans, right=count["spec_decode_num_accepted_tokens_total"] / drafts, step=seconds / steps,
                    gb=g["gb_decode"] / steps, per=1000 * g["gb_decode"] / tokens, first=g["first"] - g["t0"], before=g["gb_first"])
        lines[boot, g["name"]] = line
        print(f"{boot:12s}{g['name']:12s}{line['rate']:8.2f}{line['drafts']:8.2f}{line['right']:8.3f}{line['step']:10.3f}{line['gb']:10.2f}{line['per']:12.1f}"
              f"{line['first']:10.2f}{line['before']:10.1f}")

arms = list(dict.fromkeys(b.rsplit("-", 1)[0] for b in boots))
if len(arms) == 2:
    mine = [[(k, v) for k, v in lines.items() if k[0].rsplit("-", 1)[0] == a and k[1].startswith("copying")] for a in arms]
    mean = lambda rows, key: sum(v[key] for _, v in rows) / max(1, len(rows))
    print(f"\ncopying-1 to -3, {arms[1]} against {arms[0]}, {len(mine[1])} and {len(mine[0])} groups: " + ", ".join(
        f"{name} {mean(mine[0], key):.2f} to {mean(mine[1], key):.2f} ({100 * (mean(mine[1], key) / mean(mine[0], key) - 1):+.1f}%)"
        for name, key in (("tok/s", "rate"), ("drafts", "drafts"), ("GB/1000 tok", "per"), ("first token", "first"))) if all(mine) else "")
    for (b0, n0), v0 in mine[0]:
        for (b1, n1), v1 in mine[1]:
            if n0 == n1 and b0[-2:] == b1[-2:]:
                same = abs(v0["drafts"] - v1["drafts"]) <= 0.5
                print(f"  {b1} {n1}: {100 * (v1['rate'] / v0['rate'] - 1):+.1f}% tok/s, {100 * (v1['per'] / v0['per'] - 1):+.1f}% GB a token, "
                      f"{v1['drafts'] - v0['drafts']:+.2f} drafts{' (nearly the same)' if same else ''}")
wrong = {k: v for k, v in answers.items() if len(v) > 1}
print(f"\ncopied texts: {len(answers)}, with more than one answer: {len(wrong)}", *(f"\n  {k}: {v}" for k, v in wrong.items()))
sys.exit(1 if wrong else 0)
