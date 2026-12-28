#!/usr/bin/env python3
"""Tables from replay.py's output: steps and time against today's rules, by class.

  report.py RUN.jsonl [--json OUT] [--clock ms|"ms price"|"ms one"]

"saved" is positive when the arm needs less. The interval resamples whole conversations (or recorded
replies), 95%. A reply loses when its time, the mean of its seeds, is over 1% worse.
"""
import argparse
import json
import random
from collections import defaultdict


def load(path):
    """rows[class][arm][conversation, reply] = summed counters over the seeds."""
    rows = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(float))))
    for line in open(path):
        r = json.loads(line)
        for arm, by in r["arms"].items():
            for kind, v in by.items():
                for name in ([kind, "all agent replies"] if r["set"] == "transcripts" else
                             [kind, "all tool use"] if kind.startswith("tool use") else [kind]):
                    for k, x in v.items():
                        rows[name][arm][r["id"], r["turn"]][k] += x
                    rows[name][arm][r["id"], r["turn"]]["seeds"] = max(rows[name][arm][r["id"], r["turn"]]["seeds"], r["seed"] + 1)
    return rows


def saved(base, new, key, picks):
    b = sum(base[c][key] for c in picks)
    return 100 * (b - sum(new[c][key] for c in picks)) / b if b else 0.0


def interval(base, new, key, rng, n=400):
    groups = defaultdict(lambda: [0.0, 0.0])
    for k, v in base.items():
        groups[k[0]][0] += v[key]
        groups[k[0]][1] += new[k][key]
    groups = list(groups.values())
    out = []
    for _ in range(n):
        pick = rng.choices(groups, k=len(groups))
        b = sum(x[0] for x in pick)
        out.append(100 * (b - sum(x[1] for x in pick)) / b if b else 0.0)
    out.sort()
    return out[int(0.025 * n)], out[int(0.975 * n) - 1]


def table(rows, clock):
    rng, result = random.Random(1), {}
    for kind in sorted(rows):
        base = rows[kind]["today"]
        seeds = max(v["seeds"] for v in base.values())
        steps, tokens = sum(v["steps"] for v in base.values()), sum(v["tokens"] for v in base.values())
        entry = result[kind] = {
            "conversations": len({k[0] for k in base}), "replies": len(base), "steps": round(steps / seeds),
            "tokens_per_step": round(tokens / steps, 3), "ms_per_step": round(sum(v[clock] for v in base.values()) / steps, 2),
            "copy_steps_pct": round(100 * sum(v["copy"] for v in base.values()) / steps, 2), "refused_copy_steps_pct": round(100 * sum(v["refused"] for v in base.values()) / steps, 2), "arms": {}}
        for arm, new in rows[kind].items():
            if arm == "today":
                continue
            each = sorted(100 * (v[clock] - new[k][clock]) / v[clock] for k, v in base.items() if v[clock])
            q = lambda f: round(each[min(len(each) - 1, int(f * len(each)))], 2)  # noqa: E731
            lost = [k for k, v in base.items() if new[k][clock] > 1.01 * v[clock]]
            middle = lambda x: round(sorted(x)[len(x) // 2]) if x else None  # noqa: E731
            entry["arms"][arm] = {
                "steps_saved_pct": round(saved(base, new, "steps", base), 2),
                "steps_ci": [round(x, 2) for x in interval(base, new, "steps", rng)],
                "time_saved_pct": round(saved(base, new, clock, base), 2),
                "time_ci": [round(x, 2) for x in interval(base, new, clock, rng)],
                "reply_time_p5_p50_p95": [q(0.05), q(0.5), q(0.95)],
                "worst_reply": round(each[0], 2) if each else None,
                "winners": sum(new[k][clock] < 0.99 * v[clock] for k, v in base.items()),
                "losers": len(lost), "losers_added_ms": round(sum(new[k][clock] - base[k][clock] for k in lost) / seeds),
                "tokens_of_the_median_loser": middle([base[k]["tokens"] / seeds for k in lost]),
                "tokens_of_the_median_reply": middle([v["tokens"] / seeds for v in base.values()]),
                "added_live_rows_per_step_saved": None,
                "learner_steps_pct": round(100 * sum(v["edit"] + v["find"] for v in new.values()) / sum(v["steps"] for v in new.values()), 2),
                "edit_steps_pct": round(100 * sum(v["edit"] for v in new.values()) / sum(v["steps"] for v in new.values()), 2),
                "worse_than_dspark_steps_pct": round(100 * sum(v["worse than dspark"] for v in new.values()) / sum(v["steps"] for v in new.values()), 2)}
            fewer = steps - sum(v["steps"] for v in new.values())
            if fewer > 0:
                more = sum(v["rows"] for v in new.values()) - sum(v["rows"] for v in base.values())
                entry["arms"][arm]["added_live_rows_per_step_saved"] = round(more / fewer, 1)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--json")
    ap.add_argument("--clock", default="ms")
    ap.add_argument("--arms", nargs="*")
    args = ap.parse_args()
    result = table(load(args.run), args.clock)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=1)
            f.write("\n")
    for kind, e in result.items():
        print(f"\n{kind}: {e['conversations']} conversations, {e['replies']} replies, {e['steps']} steps, "
              f"{e['tokens_per_step']} tokens/step, {e['ms_per_step']} ms/step, copies {e['copy_steps_pct']}% of steps, refused {e['refused_copy_steps_pct']}%")
        for arm, a in e["arms"].items():
            if args.arms and arm not in args.arms:
                continue
            print(f"  {arm:24} steps {a['steps_saved_pct']:6.2f}% [{a['steps_ci'][0]:.2f}, {a['steps_ci'][1]:.2f}]  time "
                  f"{a['time_saved_pct']:6.2f}% [{a['time_ci'][0]:.2f}, {a['time_ci'][1]:.2f}]  reply p5/50/95 "
                  f"{'/'.join(map(str, a['reply_time_p5_p50_p95']))} worst {a['worst_reply']}  better {a['winners']} losers {a['losers']} (+{a['losers_added_ms']} ms)"
                  f"  learner {a['learner_steps_pct']}% (edits {a['edit_steps_pct']}%), wrong {a['worse_than_dspark_steps_pct']}%")


if __name__ == "__main__":
    main()
