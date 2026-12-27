#!/usr/bin/env python3
"""Step and sampling time by the rate of the engine's queue, within one boot.

rates.py BOOT.json...  (files of ../2026-12-27-redraw-refused-tokens/analyze.py --json over the
rounds of rates.sh, whose labels are BOOT-RATE). A cell is the mean of the rounds, then each round.
"""

import json
import sys


def main() -> None:
    for path in sys.argv[1:]:
        with open(path) as handle:
            rows = json.load(handle)
        cells = {}
        for r in rows:
            boot, rate = r["label"].rsplit("-", 1)
            cells[(boot, r["streams"], r["arm"], rate)] = r
        rates = sorted({k[3] for k in cells}, key=lambda r: (r == "open", len(r), r))
        print("| boot, streams, arm | " + " | ".join(
            f"{what}, {rate}" for what in ("step ms", "head's sampling ms") for rate in rates) + " |")
        print("| --- |" + " ---: |" * (2 * len(rates)))
        for boot, streams, arm in sorted({k[:3] for k in cells}):
            line = []
            for mean, rounds in (("step_ms", "round_step_ms"), ("sample_ms", "round_sample_ms")):
                for rate in rates:
                    r = cells.get((boot, streams, arm, rate))
                    line.append("" if r is None else
                                f"{r[mean]:.2f} ({', '.join(f'{v:.2f}' for v in r[rounds])})")
            print(f"| {boot}, x{streams}, `{arm}` | " + " | ".join(line) + " |")


if __name__ == "__main__":
    main()
