"""usage: PYTHONPATH=packages/spark_ds41 rejected_experts.py RUNS OUT.json    Should an expert that was read only for a
rejected draft lose its slot at once?

Today it goes on probation when the draft is rejected: it is the next to go. The other rule lets it stay until its layer has
run once more, without credit for the use; then it goes on probation if that step did not use it. The real pool replays the
recordings that ../2026-12-28-expert-half-life uses, as its replay.py does.
"""
import json, sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "2026-12-28-expert-half-life"))
import pool as P

RUNS, OUT = sys.argv[1:3]
NATURAL = P.load(RUNS, "natural")
SLOTS = int(np.median([s["held"] for a in NATURAL for s in a["steps"]]))
kinds = [a["name"] for a in NATURAL]
warm, prose, code = ([i for i, k in enumerate(kinds) if k == n] for n in ("warm", "prose", "code"))


def only_rejected(pool, rows, kept):
    """{slot: layer} of the experts that the step before read, and only for rows that were rejected."""
    out = {}
    for layer, (routes, before) in pool._step_heat_journal.items():
        used = set(routes[:kept].reshape(-1).tolist())
        for e in set(routes[kept:rows].reshape(-1).tolist()) - used:
            snap = before.get(int(e))
            slot = int(pool.views[layer].expert_to_slot_np[e]) if e >= 0 else -1
            if snap is not None and snap[1] < 0 and slot >= 0:
                out[slot] = layer
    return out


def walk(job):
    rule, slots = job
    pool, out = P.new_pool(slots), {}
    for i, a in enumerate(NATURAL):
        last, total = None, np.zeros(5)
        P.prompt(pool, a)
        for s, nxt in zip(a["steps"], a["steps"][1:]):
            stay = {}
            if last:
                stay = only_rejected(pool, *last)
                if rule == "as if used":
                    pool._step_heat_journal.clear()
                else:
                    P.rejected(pool, *last)
            routes = s["routes"][:, : s["live"]]
            again = sum(int(pool.slot_owner_expert[slot]) in routes[layer] for slot, layer in stay.items())
            total += 1, s["live"], sum(map(len, P.step(pool, routes, stay if rule == "one more visit" else None))), len(stay), again
            last = s["live"], nxt["at"] - s["at"]
        pool._step_heat_journal.clear()
        out[i] = total.tolist()
    pool.close()
    return out


if __name__ == "__main__":
    (fixed, row, each), mean = P.step_time(NATURAL)
    jobs = [(r, n) for n in (SLOTS, SLOTS - 250) for r in ("on probation at once", "one more visit", "as if used")]
    with get_context("fork").Pool(len(jobs)) as workers:
        done = dict(zip(jobs, workers.map(walk, jobs, chunksize=1)))
    total = lambda job, part: np.sum([done[job][i] for i in part], 0)
    n = total(jobs[0], prose + code)
    cost = (mean * n[0] - fixed * n[0] - row * n[1]) / n[2]  # the replay reads nothing ahead: as much as gives today's step time
    print(f"{int(n[0])} steps, {n[1] / n[0]:.2f} rows; step {fixed:.1f} ms + {row:.2f} per row + {each:.3f} per missing expert, mean {mean:.1f}; each missing expert of the replay {cost:.3f}")
    print(f"experts read only for rejected drafts: {n[3] / n[0]:.2f} a step, of which the next step uses {n[4] / n[0]:.2f} in the same layer")
    report = []
    for rule, slots in jobs:
        line = dict(rule=rule, slots=slots)
        for name, part in (("all", prose + code), ("prose", prose), ("code", code)):
            a, b = total((rule, slots), part), total((jobs[0][0], slots), part)
            ms = lambda v, c: fixed + (row * v[1] + c * v[2]) / v[0]
            line[name] = dict(missing=a[2] / a[0], ms=ms(a, cost), shorter=100 * (1 - ms(a, cost) / ms(b, cost)), shorter_full=100 * (1 - ms(a, each) / ms(b, each)))
        report.append(line)
        print(f"{slots} slots, {rule:22s}: missing {line['all']['missing']:6.2f}, step {line['all']['ms']:.1f} ms, shorter "
              + ", ".join(f"{k} {line[k]['shorter']:+.2f}%" for k in ("all", "prose", "code")) + f"; at the full price {line['all']['shorter_full']:+.2f}%")
    json.dump(report, open(OUT, "w"), indent=1)
