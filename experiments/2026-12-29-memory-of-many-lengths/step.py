#!/usr/bin/env python3
"""The allocations of one recorded prompt step for replay.py: step.py SNAPSHOT.pickle ROWS > STEP.json"""
import json, pickle, sys

rows = int(sys.argv[2])
trace = [t for t in pickle.load(open(sys.argv[1], "rb"))["device_traces"] if t][0]
events, alive = [], {}
for i, e in enumerate(trace):
    if e["action"] == "alloc":
        alive[e["addr"]] = i
        # A size that goes by the rows is a multiple of them, before PyTorch rounds it up to 512 bytes.
        scaled = next((s for s in (e["size"], *range(e["size"] - 511, e["size"])) if s % rows == 0 and s >= rows), 0) if e["size"] >= rows else 0
        scaled = scaled if e["size"] % rows == 0 or e["size"] < 2**21 else 0
        events.append((1, i, scaled or e["size"], int(bool(scaled))))
    elif e["action"] == "free_completed" and e["addr"] in alive:
        events.append((0, alive.pop(e["addr"]), 0, 0))
json.dump(dict(rows=rows, events=events), sys.stdout)
