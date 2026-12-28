"""usage: PYTHONPATH=packages/spark_ds41 replay.py RUNS OUT.json    Missing experts and step time by the pool's half-life
and by the share of its slots that ranks by use (lru_window_frac), over the rows that the engine really ran."""
import json, sys
from multiprocessing import get_context

import numpy as np

import pool as P

RUNS, OUT = sys.argv[1:3]
HALF_LIVES, WINDOWS = (256.0, 128.0, 64.0, 32.0, 16.0, 8.0), (0.5, 0.25, 1.0)
NATURAL = P.load(RUNS, "natural")
SLOTS = int(np.median([s["held"] for a in NATURAL for s in a["steps"]]))
kinds = [a["name"] for a in NATURAL]
warm = [i for i, k in enumerate(kinds) if k == "warm"]
prose, code = ([i for i, k in enumerate(kinds) if k == n] for n in ("prose", "code"))
ORDERS = {"as recorded": list(range(len(NATURAL))), "all prose, then all code": warm + prose + code, "all code, then all prose": warm + code + prose}
HALF = {i: ("first" if n < 6 else "last") for group in (prose, code) for n, i in enumerate(group)}


def walk(job):
    half_life, window, order, slots = job
    pool, out = P.new_pool(slots, half_life, window), {}
    for i in ORDERS[order]:
        a, last, total = NATURAL[i], None, np.zeros(3)
        P.prompt(pool, a)
        for s, nxt in zip(a["steps"], a["steps"][1:]):
            if last:
                P.rejected(pool, *last)
            total += 1, s["live"], sum(map(len, P.step(pool, s["routes"][:, : s["live"]])))
            last = s["live"], nxt["at"] - s["at"]
        pool._step_heat_journal.clear()
        out[i] = total.tolist()
    pool.close()
    return out


if __name__ == "__main__":
    (fixed, row, each), mean = P.step_time(NATURAL)
    jobs = [(h, w, o, SLOTS) for o in ORDERS for w in WINDOWS for h in HALF_LIVES] + [(h, 0.5, "as recorded", SLOTS - 250) for h in HALF_LIVES]
    with get_context("fork").Pool(16) as workers:
        done = dict(zip(jobs, workers.map(walk, jobs, chunksize=1)))
    pick = dict(all=prose + code, prose=prose, code=code, first=[i for i in HALF if HALF[i] == "first"], last=[i for i in HALF if HALF[i] == "last"])
    total = lambda job, part: np.sum([done[job][i] for i in pick[part]], 0)
    real = sum(s["missing"] for i in pick["all"] for s in NATURAL[i]["steps"][:-1]); n = total(jobs[1], "all")
    hits = sum(NATURAL[i]["steps"][-1]["hits"] - NATURAL[i]["steps"][0]["hits"] for i in pick["all"] if NATURAL[i]["steps"])
    print(f"{int(n[0])} steps, {n[1] / n[0]:.2f} rows; {SLOTS} slots; missing per step: engine {real / n[0]:.1f} and {hits / n[0]:.1f} read ahead in time or in part, replay {n[2] / n[0]:.1f}")
    # The replay reads nothing ahead, so its missing experts cost less each: as much as gives today's step time.
    cost = (mean * n[0] - fixed * n[0] - row * n[1]) / n[2]
    print(f"step: {fixed:.1f} ms + {row:.2f} per row + {each:.3f} per missing expert, mean {mean:.1f}; each missing expert of the replay {cost:.3f}")
    report = dict(slots=SLOTS, time=[fixed, row, each, mean, cost], runs=[])
    for job in jobs:
        half_life, window, order, slots = job
        base, line = (128.0, 0.5, order, slots), dict(half_life=half_life, window=window, order=order, slots=slots)
        for part in pick:
            a, b = total(job, part), total(base, part)
            ms = lambda v, c: fixed + (row * v[1] + c * v[2]) / v[0]
            line[part] = dict(missing=a[2] / a[0], shorter=100 * (1 - ms(a, cost) / ms(b, cost)), shorter_full=100 * (1 - ms(a, each) / ms(b, each)))
        report["runs"].append(line)
        print(f"{order:26s} slots {slots} window {window:4.2f} half-life {half_life:5.0f}: missing {line['all']['missing']:5.1f}, step shorter "
              + ", ".join(f"{p} {line[p]['shorter']:+5.1f}%" for p in pick) + f"; at the full price {line['all']['shorter_full']:+5.1f}%")
    json.dump(report, open(OUT, "w"), indent=1)
