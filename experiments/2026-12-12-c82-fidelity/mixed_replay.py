"""Compare each alias to itself across concurrent cold and warm prompt replays."""
import argparse
import json
from pathlib import Path
from secrets import token_hex
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity as f
from path_sweep import generate


def compare(post, parallel, models, prompt):
    # A common salt exercises reuse of identical inputs across model aliases.
    # Within each solo control, isolate the cold request from all other aliases.
    salt = token_hex(16)

    def call(model, key):
        return generate(post, prompt, 4, key, model=model)

    controls = {m: call(m, f"{salt}-{i}") for i, m in enumerate(models)}
    f.require(all(r["cached"] == 0 for r in controls.values()),
              f"expected cold solo controls at {len(prompt)} tokens")
    runs = {"alone": controls}
    for phase, group in (("together", models), ("repeat", models), ("after", models[:2])):
        def one(model):
            return model, call(model, salt)
        runs[phase] = dict(parallel(list(group), one, len(group)))
        f.require(set(runs[phase]) == set(group), f"{phase}: incomplete alias group")
    return runs


def summary(runs):
    result = {}
    for phase, group in runs.items():
        for model, record in group.items():
            ref = runs["alone"][model]["rows"]
            pairs = list(zip(ref, record["rows"], strict=True))
            result[f"{phase}/{model}"] = dict(
                cached=record["cached"],
                scores=sum(x != y for x, y in pairs),
                choices=sum(x["top_id"] != y["top_id"] for x, y in pairs),
            )
    return result


def failed(report):
    return any(row["scores"] or (key.startswith(("repeat/", "after/")) and not row["cached"])
               for key, row in report.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cases", "profile", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    f.require(not args.output.exists(), f"choose a new output file, {args.output} exists")
    packet = f.validate(f.read(args.cases))
    cfg = f.configuration(args.profile)
    post = f.live_post(args.profile)
    import study
    sonar = study.client()
    records = {}
    report = {}
    for size in (4096, 8192):
        prompt = packet["code-20480-0@16393"][:size]
        runs = compare(post, sonar._in_parallel, study.ALIASES, prompt)
        records[size] = dict(digest=f.digest(prompt), runs=runs)
        report[size] = summary(runs)
    f.save(args.output, dict(**cfg, revision=f.REVISION, rows=records))
    print(json.dumps(report, indent=2))
    return int(any(failed(row) for row in report.values()))


if __name__ == "__main__":
    raise SystemExit(main())
