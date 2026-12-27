#!/usr/bin/env python3
"""Token for token: the same prompts at every rate and in every boot. same_across_rates.py BOOT.jsonl..."""

import collections
import json
import sys


def main() -> None:
    got = collections.defaultdict(dict)
    failed = 0
    for path in sys.argv[1:]:
        with open(path) as handle:
            for n, line in enumerate(handle):
                r = json.loads(line)
                for stream, reply in enumerate(r["replies"]):
                    failed += "error" in reply
                    got[(r["streams"], r["arm"], stream)][(path, n)] = tuple(reply.get("ids") or ())
    total = collections.Counter()
    for (streams, arm, _), runs in got.items():
        total[(streams, arm, "replies")] += len(runs)
        total[(streams, arm, "prompts")] += 1
        total[(streams, arm, "equal")] += len(set(runs.values())) == 1 and () not in runs.values()
    for streams, arm in sorted({k[:2] for k in total}):
        t = {k: total[(streams, arm, k)] for k in ("prompts", "equal", "replies")}
        print(f"x{streams:<3}{arm:<22}{t['equal']} of {t['prompts']} prompts have one reply over {t['replies']} runs")
    print(f"failed requests: {failed}")


if __name__ == "__main__":
    main()
