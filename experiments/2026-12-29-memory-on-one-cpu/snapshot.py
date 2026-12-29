#!/usr/bin/env python3
"""What PyTorch held at the highest point of a recorded step: snapshot.py SNAPSHOT.pickle

Replays the recorded allocations and frees, and adds up what was alive at the peak by the place in our code that asked for it.
"""
import collections, pickle, sys

trace = [t for t in pickle.load(open(sys.argv[1], "rb"))["device_traces"] if t][0]
alive, now, peak, at_peak = {}, 0, 0, {}
for event in trace:
    if event["action"] == "alloc":
        alive[event["addr"]] = event; now += event["size"]
        if now > peak:
            peak, at_peak = now, dict(alive)
    elif event["action"] == "free_completed" and event["addr"] in alive:
        now -= alive.pop(event["addr"])["size"]
segments = [(e["action"], e["size"]) for e in trace if e["action"].startswith("segment")]
print(f"{len(trace)} events, {peak / 2**20:.0f} MiB alive at the peak of what the step itself allocated")
print("taken from the driver: %d blocks, %.0f MiB; given back: %.0f MiB" % (
    sum(a == "segment_alloc" for a, _ in segments), sum(s for a, s in segments if a == "segment_alloc") / 2**20, sum(s for a, s in segments if a == "segment_free") / 2**20))
by_place = collections.Counter(); count = collections.Counter()
for event in at_peak.values():
    ours = [f"{f['filename'].rsplit('/', 1)[-1]}:{f['line']} {f['name']}" for f in event["frames"] if "spark_ds41" in f["filename"] or "vllm" in f["filename"]]
    place = " < ".join(ours[:3]) or "?"
    by_place[place] += event["size"]; count[place] += 1
for place, size in by_place.most_common(25):
    print(f"{size / 2**20:8.1f} MiB in {count[place]:3}  {place}")
