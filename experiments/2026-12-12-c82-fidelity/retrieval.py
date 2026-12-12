"""Separate a missed synthetic record from a context length or position boundary."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import context_checks as ctx
import fidelity as f


def variants(prompt, offset):
    """Keep the original score and vary one causal factor at a time."""
    f.require(prompt[offset] in ctx.LETTERS and prompt[-7:-3] == prompt[offset - 5:offset - 1],
              f"query does not match the record at token {offset}")
    yield "original", prompt, offset
    # Ask about the same register on both sides of the source position.
    for delta in (-2, -1, 1, 2):
        pos = offset + 8 * delta
        ids = prompt.copy()
        ids[-7:-3] = ids[pos - 5:pos - 1]
        yield f"neighbor{delta:+}", ids, pos
    # Vary only the answer. Preserve the query, key, length and position.
    for i, letter in enumerate(ctx.LETTERS):
        if letter != prompt[offset]:
            ids = prompt.copy()
            ids[offset] = letter
            yield f"substitution{i}", ids, offset


def collect(case, post):
    name, prompt, offset = case
    records = {}
    for label, ids, pos in variants(prompt, offset):
        row = ctx.measure(f"{name}/{label}", ids, pos, post)
        records[label] = dict(digest=f.digest(ids), answer_at=pos, **row)
    return records


def summary(records):
    base = records["original"]
    return {k: dict(correct=row["correct"], margin=row["margin"],
                    cached=row["cached_tokens"], **ctx.drift(base, row))
            for k, row in records.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("case")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    f.require(not args.output.exists(), f"choose a new output file, {args.output} exists")
    config = f.configuration(args.profile)
    case = next((p for p in ctx.probes(config["max_model_len"]) if p[0] == args.case), None)
    f.require(case is not None, f"unknown register probe {args.case} for {args.profile}")
    records = collect(case, f.live_post(args.profile))
    f.save(args.output, dict(**config, revision=f.REVISION, case=args.case, rows=records))
    print(json.dumps(summary(records), allow_nan=False, indent=2))
    return int(any(not row["correct"] for row in records.values()))


if __name__ == "__main__":
    raise SystemExit(main())
