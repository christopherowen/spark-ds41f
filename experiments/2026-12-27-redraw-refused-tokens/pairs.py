#!/usr/bin/env python3
"""What a constraint adds to a step, against the unconstrained arm of the same boot.

pairs.py BOOT.json...  (the files analyze.py --json writes). Prints a Markdown table of
sampling and step milliseconds over the arm that differs by the constraint alone.
"""

import json
import sys

REFERENCE = {
    "greedy-any": "greedy", "greedy-one-any": "greedy", "greedy-json-schema": "greedy-json",
    "sampled-any": "sampled", "sampled-one-any": "sampled",
    "sampled-json-schema": "sampled-json", "sampled-one-top-p": "sampled",
    "sampled-top-p-0.95": "sampled", "sampled-top-k-40": "sampled",
    "sampled-min-p-0.05": "sampled",
}


def main() -> None:
    boots = []
    for path in sys.argv[1:]:
        with open(path) as handle:
            rows = json.load(handle)
        boots.append((rows[0]["label"], {(r["streams"], r["arm"]): r for r in rows}))
    keys = [(s, a) for s in sorted({k[0] for _, b in boots for k in b}) for a in REFERENCE
            if any((s, a) in b for _, b in boots)]
    print("| streams, arm | " + " | ".join(name for name, _ in boots) + " |")
    print("| --- |" + " ---: |" * len(boots))
    for streams, arm in keys:
        cells = []
        for _, boot in boots:
            one, ref = boot.get((streams, arm)), boot.get((streams, REFERENCE[arm]))
            cells.append("" if not one or not ref else
                         f"{one['sample_ms'] - ref['sample_ms']:+.2f}, "
                         f"{one['step_ms'] - ref['step_ms']:+.2f}")
        print(f"| x{streams} {arm} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
