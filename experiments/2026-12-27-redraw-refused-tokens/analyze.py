#!/usr/bin/env python3
"""Joins load.py's rounds with the probe's steps: milliseconds a step and in sampling.

Only steps that decode every stream of the round, with no prefill in the batch, count.
``step`` is the time between two such consecutive steps' sampling calls.
"""

import argparse
import bisect
import collections
import json
import statistics as st


def rows_of(path):
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def mean(values):
    return st.fmean(values) if values else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("rounds")
    parser.add_argument("probe", nargs="+")
    parser.add_argument("--json")
    options = parser.parse_args()
    steps = sorted((r for p in options.probe for r in rows_of(p)), key=lambda r: r["t"])
    times = [s["t"] for s in steps]
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    shas = collections.defaultdict(dict)
    for rnd in rows_of(options.rounds):
        key = (rnd["label"], rnd["streams"], rnd["arm"])
        lo, hi = bisect.bisect(times, rnd["start"]), bisect.bisect(times, rnd["end"])
        window = steps[lo:hi]
        g = groups[key]
        kept = []
        for before, step in zip(window, window[1:]):
            if step["reqs"] != rnd["streams"] or step["prefill"] or not step["drafts"]:
                continue
            kept.append(step)
            g["sample"].append(step["sample_ms"])
            g["host"].append(step["host_ms"])
            g["rows"].append(step["rows"])
            if before["reqs"] == rnd["streams"] and not before["prefill"] and "step_ms" in step:
                g["step"].append(step["step_ms"])
        g["round_step"].append(mean([s["step_ms"] for s in kept if "step_ms" in s]))
        g["round_sample"].append(mean([s["sample_ms"] for s in kept]))
        for s in kept:
            g["path:" + s["path"]].append(1)
            for name in ("grammar", "control"):
                for field in ("committed", "refused", "refused_reqs", "reqs"):
                    if f"{name}_{field}" in s:
                        g[f"{name}_{field}"].append(s[f"{name}_{field}"])
                if s.get(f"{name}_refused"):
                    g[f"{name}_steps_hit"].append(1)
        g["tokens"].append(sum(r.get("tokens", 0) for r in rnd["replies"]))
        g["seconds"].append(rnd["end"] - rnd["start"])
        g["errors"].append(sum("error" in r for r in rnd["replies"]))
        shas[(rnd["label"], rnd["streams"], rnd["round"])][rnd["arm"]] = [
            r.get("sha") for r in rnd["replies"]
        ]
    out = []
    print(f"{'label':<12}{'x':>3} {'arm':<22}{'steps':>6}{'rows':>7}{'sample ms':>11}"
          f"{'p50':>8}{'host ms':>9}{'step ms':>9}{'p50':>8}  path")
    for key in sorted(groups):
        g = groups[key]
        paths = {k[5:]: len(v) for k, v in g.items() if k.startswith("path:")}
        row = {
            "label": key[0], "streams": key[1], "arm": key[2], "steps": len(g["sample"]),
            "rows": mean(g["rows"]), "sample_ms": mean(g["sample"]),
            "sample_ms_p50": st.median(g["sample"]) if g["sample"] else None,
            "host_ms": mean(g["host"]), "step_ms": mean(g["step"]),
            "step_ms_p50": st.median(g["step"]) if g["step"] else None,
            "round_sample_ms": g["round_sample"], "round_step_ms": g["round_step"],
            "tok_s": sum(g["tokens"]) / sum(g["seconds"]), "errors": sum(g["errors"]),
            "paths": paths,
        }
        text = ""
        for name in ("grammar", "control"):
            if g[f"{name}_committed"]:
                total, hit = sum(g[f"{name}_committed"]), sum(g[f"{name}_refused"])
                req_steps, bad = sum(g[f"{name}_reqs"]), sum(g[f"{name}_refused_reqs"])
                row[f"{name}_refused_of_committed"] = [hit, total]
                row[f"{name}_req_steps_refused"] = [bad, req_steps]
                row[f"{name}_steps_refused"] = [len(g[f"{name}_steps_hit"]), len(g[f"{name}_reqs"])]
                text += (f" {name}: refused {hit}/{total} tokens, {bad}/{req_steps} request-steps,"
                         f" {row[f'{name}_steps_refused'][0]}/{row[f'{name}_steps_refused'][1]} steps")
        out.append(row)
        print(f"{key[0]:<12}{key[1]:>3} {key[2]:<22}{row['steps']:>6}{row['rows']:>7.1f}"
              f"{row['sample_ms']:>11.3f}{row['sample_ms_p50'] or 0:>8.3f}{row['host_ms']:>9.3f}"
              f"{row['step_ms']:>9.2f}{row['step_ms_p50'] or 0:>8.2f}  {paths}{text}"
              + (f" ERRORS {row['errors']}" if row["errors"] else ""))
    same = collections.Counter()
    seen = collections.Counter()
    for arms in shas.values():
        for base in ("greedy", "sampled"):
            for arm, got in arms.items():
                if base in arms and arm.startswith(base) and arm != base and "json" not in arm:
                    seen[arm] += len(got)
                    same[arm] += sum(a == b for a, b in zip(got, arms[base]))
    for arm in seen:
        print(f"{arm}: {same[arm]} of {seen[arm]} outputs equal the unconstrained arm's")
    if options.json:
        with open(options.json, "w") as handle:
            json.dump(out, handle, indent=1)


if __name__ == "__main__":
    main()
