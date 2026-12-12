"""Run identical cold requests and compare the response rows across a TP4 trace."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity as f
from path_sweep import generate
from spark_prefill_trace import SIZE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cases", "profile", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--count", type=int, default=64)
    args = parser.parse_args()
    f.require(args.count >= 2, "need a reference and at least one repeat")
    packet = f.validate(f.read(args.cases))
    prompt = packet["code-20480-0@16393"][:SIZE]
    args.output.mkdir(mode=0o700)
    f.save(args.output / "run.json", dict(**f.configuration(args.profile),
                                         digest=f.digest(prompt), trials=args.count))
    post = f.live_post(args.profile)
    groups = Counter()
    reference = None
    changed = False
    for trial in range(1, args.count + 1):
        row = generate(post, prompt, 4, f"{args.output.name}-{trial}")
        f.require(row["cached"] == 0, f"unexpected hit at trial {trial}")
        f.save(args.output / f"{trial}.json", row)
        if reference is None:
            reference = row["rows"]
        changed |= row["rows"] != reference
        signature = f.digest(row["rows"])[:16]
        groups[signature] += 1
        print(trial, signature, flush=True)
    print(json.dumps(dict(groups), sort_keys=True))
    return int(changed)


if __name__ == "__main__":
    raise SystemExit(main())
