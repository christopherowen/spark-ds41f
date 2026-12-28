"""usage: PYTHONPATH=packages/spark_ds41 count.py RUNS OUT.json    What the experts of the drafts that a step does not
verify say about the next step's missing experts, if they were known exactly.

Walks the rows that the engine ran (`natural`) through the real pool. The recording `all` has the routes of every draft at
the same position of the same text. After a step, the experts of its unverified drafts that are not in memory are "named".
"""
import json, sys

import numpy as np

import pool as P

RUNS, OUT = sys.argv[1:3]
natural, every = P.load(RUNS, "natural"), P.load(RUNS, "all")
SLOTS = int(np.median([s["held"] for a in natural for s in a["steps"]]))
(fixed, row, each), mean = P.step_time(natural)


def pairs(pool, routes):
    """(layer, expert) not in memory, in the order of the rows, each once."""
    out = {}
    for r in range(routes.shape[1]):
        for l in range(P.LAYERS):
            for e in routes[l, r]:
                if e >= 0 and pool.views[l].expert_to_slot_np[e] < 0:
                    out.setdefault((l, int(e)))
    return list(out)


def walk(drafts, most, read, slots=SLOTS):
    """``drafts``: how many unverified drafts name experts; ``most``: how many experts at most; ``read``: read them."""
    pool, rows = P.new_pool(slots), []
    for a, b in zip(natural, every):
        at = {}
        for s in b["steps"]:
            at.setdefault(s["at"], s)
        P.prompt(pool, a)
        last, named = None, []
        for s, nxt in zip(a["steps"], a["steps"][1:]):
            if last:
                P.rejected(pool, *last)
            early = {}
            if read and named:
                for l in sorted({l for l, _ in named}):
                    new = [e for m, e in named if m == l]
                    _, got = pool.allocate_slots(l, new, protected_slots=set(early), probationary=True, stream_synced=True, tick=pool.call_counter)
                    early.update(dict.fromkeys(got, l))
            verified = s["routes"][:, : s["live"]]
            missed = P.step(pool, verified, early)
            miss = {(l, int(e)) for l, m in enumerate(missed) for e in m}
            first = {(l, int(e)) for l in range(P.LAYERS) for e in verified[l, 0]}
            used = {(l, int(e)) for l in range(P.LAYERS) for e in verified[l].reshape(-1)}
            if last and a["name"] != "warm":
                n = set(named)
                rows.append((len(miss), len(miss & first), len(n), len(n & used), len(n & first), s["live"], whole))
            last = s["live"], nxt["at"] - s["at"]
            whole = last[0] == last[1]  # every verified draft was accepted, so the next step starts at the first unverified one
            full = at.get(s["at"])
            known = full is not None and full["ids"][0] == s["ids"][0] and len(full["ids"]) >= s["live"]
            named = pairs(pool, full["routes"][:, s["live"]: s["live"] + drafts])[:most] if known else []
        pool._step_heat_journal.clear()
    pool.close()
    return np.array(rows, float)


ms = lambda v: fixed + row * v[5] + cost * v[0]
base = walk(0, 0, False)
cost = (mean - fixed - row * base[:, 5].mean()) / base[:, 0].mean()  # a missing expert of a replay that reads nothing ahead
print(f"{len(base)} steps, {SLOTS} slots, missing per step {base[:, 0].mean():.1f}, of them in the first row {base[:, 1].mean():.1f}; step {ms(base.mean(0)):.1f} ms, {cost:.3f} ms per missing expert")
report = dict(slots=SLOTS, missing=base[:, 0].mean(), first=base[:, 1].mean(), counts=[], reads=[])
print("\nnamed but not read: covered = share of the next step's missing experts that were named; right = share of the named ones it used")
for drafts, label in ((1, "first unverified draft"), (2, "first two"), (5, "all")):
    v = walk(drafts, 10**6, False)
    for which, r in (("every step", v), ("after a step with all drafts accepted", v[v[:, 6] == 1]), ("after a rejected draft", v[v[:, 6] == 0])):
        s = r.sum(0)
        line = dict(drafts=label, steps=len(r), which=which, named=s[2] / len(r), first_covered=s[4] / s[1], first_right=s[4] / s[2], all_covered=s[3] / s[0], all_right=s[3] / s[2])
        report["counts"].append(line)
        print(f"{label:23s} {which:38s} {len(r):5d} steps, named {line['named']:5.1f}; next step's first row: covered {100 * line['first_covered']:4.1f}%, right {100 * line['first_right']:4.1f}%; "
              f"all its rows: covered {100 * line['all_covered']:4.1f}%, right {100 * line['all_right']:4.1f}%")
print("\nread into slots before the next step, which no drive limit slows down")
for drafts in (1, 2, 5):
    for most in (12, 34, 60):
        v = walk(drafts, most, True).mean(0)
        line = dict(drafts=drafts, most=most, read=v[2], used=v[3], missing=v[0], shorter=100 * (1 - ms(v) / ms(base.mean(0))))
        report["reads"].append(line)
        print(f"drafts {drafts}, at most {most}: read {v[2]:.1f}, used {v[3]:.1f}, missing {v[0]:.1f}, step {line['shorter']:+.1f}% shorter")
json.dump(report, open(OUT, "w"), indent=1)
