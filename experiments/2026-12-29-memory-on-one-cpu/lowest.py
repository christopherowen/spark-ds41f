#!/usr/bin/env python3
"""The lowest free memory in a recording of watch.py: lowest.py FILE.jsonl..."""
import json, sys

for path in sys.argv[1:]:
    rows = []
    for line in open(path):
        try:
            rows.append(json.loads(line))
        except ValueError:  # the last line, cut off when the reader stopped
            pass
    low = min(rows, key=lambda r: r["available"])
    long = {f"CPU {c}": m for c, m in low["cpus"].items() if m >= 32}
    print(f"{path}: lowest available {low['available']} MiB at {low['t']} with {low['lists']} MiB on lists {long}; most on lists {max(r['lists'] for r in rows)} MiB")
