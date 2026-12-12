"""Run or audit both frozen 1017 fidelity suites without contacting DeepSeek."""
import argparse
import math
import os
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity
from hosted import Invalid, require
from rsi_cases import OUTPUT
import rsi_long
from rsi_reference import read, sha
import rsi_score

# Pin the actual samples, in addition to the public prompt plans. The
# files themselves stay private. A different draw is a different test.
MANIFESTS = {
    "reference": "595ab7fc2e76e63a522277ba208aa2d738566a7cc651fb9ae991613a9b589b44",
    "register": "36eb0eb39f77baf99f0761b6e61495baa599550deb3b7883eedf0cbc47d195c1",
}


def check_samples(root):
    for name, expected in MANIFESTS.items():
        folder = root / name
        manifest = folder / "manifest.json"
        require(sha(manifest) == expected, f"{manifest}: expected frozen v1 samples")
        for key, checksum in read(manifest)["files"].items():
            path = folder / (key + ".json")
            require(sha(path) == checksum, f"{path}: sample checksum changed")


def validate_run(root, folder, suite, profile):
    summary = read(folder / "summary.json")
    require(summary["profile_sha256"] == profile and summary["reference"] == MANIFESTS[suite],
            f"{folder}: reference or profile differs from this run")
    short = suite == "reference"
    layout = read(Path(__file__).with_name("rsi_layout.json" if short else "rsi_register_layout.json"))
    records = {}
    for key, case in layout["cases"].items():
        n = case["prompt_tokens"]
        if not short and n + OUTPUT > summary["max_model_len"]:
            continue
        path = folder / (key + ".json")
        row = read(path)
        scores = [lp for _, lp in read(root / suite / path.name)["tokens"]]
        require(row["input_sha256"] == case["ids_sha256"] and row["reference"] == scores
                and len(row["ids"]) == len(row["actual"]) == len(scores) == OUTPUT,
                f"{path}: incomplete or inconsistent history")
        actual = [r["target_lp"] for r in row["actual"]] if short else row["actual"]
        require(all(math.isfinite(x) and -9999 < x <= 0 for x in actual), f"{path}: invalid scores")
        values = [rsi_score.k3(r, a) for r, a in zip(scores, actual, strict=True)]
        require(math.isclose(row["mean_k3"], statistics.mean(values), rel_tol=1e-12)
                and row["worst_position"] == n + values.index(max(values)),
                f"{path}: inconsistent score or position")
        if short:
            require(row["band"] == n + OUTPUT, f"{path}: wrong band")
            records[key] = row
        else:
            require(row["last_position"] == n + OUTPUT - 1 and row["tokens"] == OUTPUT,
                    f"{path}: missing final position")
            records[key] = {k: row[k] for k in ("tokens", "last_position", "mean_k3",
                            "worst_position", "worst_k3", "greedy", "sampled")}
    bands = rsi_score.summary(records) if short else records
    require(bands and bands == summary["bands"], f"{folder}: inconsistent band summary")
    return bands


def report(root, out):
    check_samples(root)
    profile = read(out / "short/summary.json")["profile_sha256"]
    unstable = False
    for name, suite, scorer in (("short", "reference", rsi_score), ("long", "register", rsi_long)):
        first, repeat = out / name, out / (name + "-repeat")
        for folder in (first, repeat):
            validate_run(root, folder, suite, profile)
        print(name, "repeatability", flush=True)
        unstable |= bool(scorer.compare(first, repeat))
    direct = read(out / "direct.json")
    keys = read(root / "reference/manifest.json")["files"]
    require(set(direct) == set(keys), "incomplete direct checks")
    for key, row in direct.items():
        observed = read(out / "short" / (key + ".json"))
        require(row["position"] == observed["worst_position"], f"{key}: wrong direct check position")
        if row["winner_changed"] or row["target_delta"] or row["winner_delta"]:
            print(key, "direct mismatch", row)
            unstable = True
    print(len(direct), "direct checks")
    short = read(out / "short/summary.json")["bands"]
    long = read(out / "long/summary.json")["bands"]
    long_direct = read(out / "long-direct.json")
    require(set(long_direct) == set(long), "incomplete register direct checks")
    answer_errors = []
    for key, row in long_direct.items():
        require(row["position"] == long[key]["worst_position"], f"{key}: wrong register check position")
        print(key, "direct delta", row["target_delta"], "letter correct", row["correct"])
        unstable |= bool(row["target_delta"])
        if row["correct"] is False:
            answer_errors.append((key, row["position"]))
    outside_screen = []
    for size in sorted(short, key=int):
        row = short[size]
        print(size, "median k3", row["median_k3"], "worst sequence", row["worst"])
        if not row["within_bar"]:
            outside_screen.append(size)
    local_misses = hosted_misses = 0
    for size in sorted(long, key=int):
        row = long[size]
        print(size, "mean k3", row["mean_k3"], "local greedy", row["greedy"]["correct"],
              "hosted sample", row["sampled"]["correct"], "of 25",
              "local missed indices", row["greedy"]["missed"])
        local_misses += len(row["greedy"]["missed"])
        hosted_misses += len(row["sampled"]["missed"])
    print("local repeat or direct score changed", unstable)
    print("local wrong answers against register", local_misses, "greedy and", len(answer_errors),
          "direct on sampled histories", answer_errors)
    print("hosted sample wrong answers against register", hosted_misses)
    print("likelihood differences outside historical screen", outside_screen)
    # A provider comparison can warrant investigation but cannot establish
    # answer correctness. Retain the original composite release screen.
    return int(bool(unstable or local_misses or answer_errors or outside_screen))


def run(root, tokenizer, profile, out):
    check_samples(root)
    require(not out.exists(), f"{out}: choose a new result directory")
    out.mkdir(mode=0o700)
    # A failed quality check must not suppress the other measurements.
    # Bad inputs or incomplete responses raise and stop the run immediately.
    failed = 0
    for name in ("short", "short-repeat"):
        failed |= rsi_score.run(root / "reference", tokenizer, profile, out / name)
    failed |= rsi_score.verify(root / "reference", tokenizer, profile, out / "short", out / "direct.json")
    for name in ("long", "long-repeat"):
        failed |= rsi_long.served(root / "register", tokenizer, profile, out / name)
    failed |= rsi_long.verify(root / "register", tokenizer, profile, out / "long", out / "long-direct.json")
    return failed | report(root, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    for name, fields in (("report", ("samples", "results")),
                         ("run", ("samples", "tokenizer", "profile", "results"))):
        command = modes.add_parser(name)
        for field in fields:
            command.add_argument(field, type=Path)
    args = parser.parse_args()
    if args.action == "report":
        return report(args.samples, args.results)
    return run(args.samples, args.tokenizer, args.profile, args.results)


if __name__ == "__main__":
    os.umask(0o077)
    try:
        sys.exit(main())
    except Exception as exc:
        why = str(exc) if isinstance(exc, (Invalid, fidelity.InvalidProbe, OSError)) else type(exc).__name__
        print(f"Flash benchmark stopped: {why}", file=sys.stderr)
        sys.exit(2)
