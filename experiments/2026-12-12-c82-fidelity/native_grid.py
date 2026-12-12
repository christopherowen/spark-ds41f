"""Cross three BF16 rounding points on identical synthetic 1017 requests."""
import argparse
import hashlib
from itertools import product
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import native_answers as answers
import native_folds
import native_reductions
from hosted import Invalid, digest, require

# Bit order: WO-B shard, expert W2 shard, rank-local MoE sum.
# 0 rounds the value to BF16, 1 carries FP32 until the next boundary.
MODES = {(0, 0): "early", (1, 0): "local", (0, 1): "rank", (1, 1): "global"}
GRID = {f"{a}{e}{r}": ("global" if a else "early", MODES[e, r])
        for a, e, r in product((0, 1), repeat=3)}
ARMS = {"native": ("whole", "whole"), **GRID}


def setup(net, stack):
    # Keep every other batch-sensitive computation in its single-request
    # shape. The untouched full-width arm must match a separate solo run.
    single = native_reductions.ARMS["both"]
    stack.enter_context(patch.object(native_reductions, "ARMS", dict.fromkeys(ARMS, single)))
    stack.enter_context(patch.object(native_folds, "ARMS", ARMS))
    names, checks = native_reductions.setup(net, stack)
    labels, routes = native_folds.setup(net, stack)
    require(names == labels == list(ARMS), "misaligned arithmetic arms")
    return labels, lambda: dict(operations=checks(), changes=routes())


def read(path):
    data = answers.fidelity.read(path)
    require(data["baseline"] == answers.BASELINE and data["revision"] == answers.fidelity.REVISION,
            f"{path}: wrong reference or baseline")
    return data


def verify(rows, standard):
    pairs = answers.matched(standard, rows)
    for i, row in enumerate(rows):
        a, b, d = row["a"], row["b"], row["offset"]
        done = row["stopped"]
        require(type(done) is bool and type(row["length"]) is int and
                (0 <= row["length"] < answers.OUTPUT_LIMIT if done else row["length"] == answers.OUTPUT_LIMIT)
                and math.isfinite(row["target_lp"]) and row["target_lp"] <= row["top_lp"] <= 0,
                f"case {i}: invalid completion length, stop condition or probability")
        require(row["correct"] is (done and row["answer"] == digest(str(a * b))) and
                row["distractor"] is (done and d is not None and row["answer"] == digest(str((a + d) * b))),
                f"case {i}: grade differs from exact product digest, inspect whitespace and EOS")
    return pairs


def audit(standard, folder):
    """Check that splitting the remaining operations actually restores the solo control."""
    require(hashlib.sha256(standard.read_bytes()).hexdigest() == answers.BASELINE, "wrong TP4 baseline")
    data = answers.fidelity.read(standard)["rows"]
    solo = read(folder / "canonical.json")["rows"]
    print("TP4 to independent single-request", verify(solo, data))
    prior = read(folder / "individual.json")["rows"]
    require(set(prior) == set(map(str, (5, 6, 7, 0, 33, 44, 52, 69, 64, 13, 12, 34))),
            "incomplete solo repeat")
    changed = [i for i in prior if prior[i] != solo[int(i)]]
    print("solo repeat changes", changed)
    trials = {name: read(folder / f"{name}.json")["runs"]
              for name in ("native", "folds", "shapes", "reductions")}
    for name, runs in trials.items():
        for label, rows in runs.items():
            verify(rows, data)
            paired = answers.matched(solo, rows)
            exact = sum(x == y for x, y in zip(solo, rows, strict=True))
            print(name, label, "exact", exact, "same answer", paired["same"],
                  "correct", paired["right"], "fixed", paired["fixed"], "lost", paired["lost"])
    require("both" in trials["reductions"], "combined control missing")
    drift = [i for i, row in enumerate(trials["reductions"]["both"]) if row != solo[i]]
    print("combined control changes", drift)
    return int(bool(changed or drift or any(not row["correct"] for row in solo)))


def scores(left, rows):
    pairs = answers.matched(left, rows)
    return dict(correct=pairs["right"], fixed=pairs["fixed"], lost=pairs["lost"],
                distractor=pairs["distractor"], unfinished=sum(not row["stopped"] for row in rows),
                sentence_only=answers.sentences(rows), first=sum(row["first_correct"] for row in rows),
                nll=-math.fsum(row["target_lp"] for row in rows) / len(rows))


def effects(values):
    # Mixed finite differences relative to 000, without assuming additivity.
    require(set(values) == set(GRID), "missing accumulation combination")
    return {key: math.fsum((-1) ** (key.count("1") - other.count("1")) * x
                           for other, x in values.items() if (int(other, 2) & int(key, 2)) == int(other, 2))
            for key in GRID if key != "000"}


def report(standard, canonical, trial, repeat=None):
    require(hashlib.sha256(standard.read_bytes()).hexdigest() == answers.BASELINE, "wrong TP4 baseline")
    data = answers.fidelity.read(standard)["rows"]
    solo = read(canonical)["rows"]
    print("TP4 to independent single-request", verify(solo, data))
    results = []
    failed = False
    if repeat is not None:
        require(not trial.samefile(repeat), "two distinct runs required")
    for path in ([trial, repeat] if repeat is not None else [trial]):
        runs = read(path)["runs"]
        require(set(runs) == set(ARMS), f"{path}: missing accumulation combinations")
        for group in runs.values():
            verify(group, data)
        drift = [i for i, (x, y) in enumerate(zip(solo, runs["native"], strict=True)) if x != y]
        print(path.name, "changed native controls", drift)
        require(not drift, f"{path.name}: unchanged control drifted, invalid for attribution")
        stats = {k: scores(runs["000"], rows) for k, rows in runs.items()}
        for name, result in stats.items():
            print(name, result)
        for key in ("correct", "nll"):
            print(key, "effects vs 000", effects({arm: stats[arm][key] for arm in GRID}))
        failed |= any(not row["correct"] for group in runs.values() for row in group)
        results.append(runs)
    if len(results) == 2:
        for name in ARMS:
            diff = [i for i, (x, y) in enumerate(zip(results[0][name], results[1][name], strict=True)) if x != y]
            print(name, "changed on repeat", diff)
            failed |= bool(diff)
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    for name, paths in (("run", "snapshot standard out"), ("audit", "standard folder"),
                        ("report", "standard canonical trial")):
        p = modes.add_parser(name)
        for key in paths.split():
            p.add_argument(key, type=Path)
        if name == "report":
            p.add_argument("repeat", type=Path, nargs="?")
    args = parser.parse_args()
    if args.action == "audit":
        return audit(args.standard, args.folder)
    if args.action == "report":
        return report(args.standard, args.canonical, args.trial, args.repeat)
    return answers.run(args.snapshot, args.standard, args.out, setup=setup, arms=len(ARMS))


if __name__ == "__main__":
    os.umask(0o077)
    try:
        sys.exit(main())
    except (Invalid, OSError, KeyError, ValueError) as exc:
        print(f"accumulation grid stopped: {exc}", file=sys.stderr)
        sys.exit(2)
