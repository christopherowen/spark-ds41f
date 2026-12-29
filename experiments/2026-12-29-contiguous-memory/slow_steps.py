"""slow_steps.py FREE-BLOCKS.jsonl[.gz] TIMES.json: do steps take longer while the kernel compacts memory?

The first file is a log of free_blocks_logger.py at four readings a second over a whole boot, the second the client's `times.json`: a pair
of its clock and the time of day, and for each request (time, tokens so far) of every piece that arrived. A step is the time between two
pieces, divided by the middle step of its request. Compared are the steps that overlap a run of kcompactd with those that overlap the same
stretches 8, 16 and 24 seconds later, where no run is: if those differ as much, it is chance and not the kernel.
"""
import datetime
import gzip
import json
import statistics as st
import sys


def lines(path):
    with (gzip.open if path.endswith(".gz") else open)(path, "rt") as file:
        return [json.loads(line) for line in file if line.strip()]


rows = [row for row in lines(sys.argv[1]) if "ticks" in row]
times = json.load(open(sys.argv[2]))
to_utc = times["utc"] - times["clock"]
steps = []  # begin, end, length against the middle one of its request
for name, requests in times["groups"]:
    for marks in requests:
        gaps = [(a[0], b[0]) for a, b in zip(marks, marks[1:]) if b[0] - a[0] > 1e-3]  # pieces of one step arrive together
        if len(gaps) > 20:
            middle = st.median(b - a for a, b in gaps)
            steps += [(a + to_utc, b + to_utc, (b - a) / middle, name) for a, b in gaps]
assert steps, "no request with more than 20 steps"
low, high = min(s[0] for s in steps), max(s[1] for s in steps)
runs = []
for old, row in zip(rows, rows[1:]):
    spent = 10 * (row["ticks"].get("kcompactd0", 0) - old["ticks"].get("kcompactd0", 0))
    moved = (row["vm"].get("pgmigrate_success", 0) - old["vm"].get("pgmigrate_success", 0)) / 16
    if (spent or moved > 1) and row["t"] - old["t"] < 1.5:
        if runs and old["t"] - runs[-1]["end"] < 0.6:
            runs[-1].update(end=row["t"], ms=runs[-1]["ms"] + spent, moved=runs[-1]["moved"] + moved)
        else:
            runs.append(dict(begin=old["t"], end=row["t"], ms=spent, moved=moved, core=(row.get("core") or {}).get("kcompactd0")))
runs = [run for run in runs if low < run["end"] and run["begin"] < high]


def inside(shift):
    return [s for s in steps if any(s[0] < run["end"] + shift and run["begin"] + shift < s[1] for run in runs)]


print(f"{len(steps)} steps, {len(runs)} runs of kcompactd between them, {sum(run['ms'] for run in runs)} ms of processor time")
for run in runs:
    hit = [s[2] for s in steps if s[0] < run["end"] and run["begin"] < s[1]]
    at = datetime.datetime.fromtimestamp(run["begin"], datetime.timezone.utc).strftime("%H:%M:%S.%f")[:10]
    print(f"  {at} {run['end'] - run['begin']:5.2f} s, {run['ms']:5d} ms, {run['moved']:6.0f} MiB moved, core {run['core']}: "
          + (f"{len(hit)} steps, middle {st.median(hit):.3f}, longest {max(hit):.2f}" if hit else "no step"))
print(f"  {'':18s}{'steps':>6s}{'middle':>8s}{'mean':>8s}{'over 1.5':>10s}")
for name, chosen in (("during a run", inside(0)), ("8 s later", inside(8)), ("16 s later", inside(16)), ("24 s later", inside(24)), ("all", steps)):
    if chosen:
        size = [s[2] for s in chosen]
        print(f"  {name:18s}{len(size):6d}{st.median(size):8.3f}{st.mean(size):8.3f}{100 * sum(x > 1.5 for x in size) / len(size):9.1f}%")
cost = sum((s[2] - 1) * (s[1] - s[0]) / s[2] for s in inside(0)) - st.mean(sum((s[2] - 1) * (s[1] - s[0]) / s[2] for s in inside(k)) for k in (8, 16, 24))
print(f"  time lost to the runs, against the shifted stretches: {1e3 * cost:.0f} ms of {sum(s[1] - s[0] for s in steps):.0f} s = {100 * cost / sum(s[1] - s[0] for s in steps):.2f}%")
