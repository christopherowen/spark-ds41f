#!/usr/bin/env python3
"""How long a start took and the least memory it left: start_numbers.py LISTS.jsonl ENGINE.log CONTAINER_STARTED

LISTS.jsonl is what watch.py records ten times a second, ENGINE.log is `docker logs --timestamps`. Works for a start that the memory guard
has stopped too: then the numbers go to the last line of the log. MiB are MemAvailable, and the same with the free memory on the CPUs' lists.
"""
import datetime, json, re, sys

rows = []
for line in open(sys.argv[1]):
    try:
        rows.append(json.loads(line))
    except ValueError:  # the last line, while watch.py still writes
        pass
log = open(sys.argv[2], errors="replace").read()
clock = lambda stamp: datetime.datetime.fromisoformat(stamp[:19] + "+00:00")
stamps = re.findall(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)", log, flags=re.M)
ready = re.search(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d).*startup complete", log, flags=re.M)
begin, end = clock(sys.argv[3] if sys.argv[3:] and sys.argv[3] else stamps[0]), clock(ready[1] if ready else stamps[-1])
some = [r for r in rows if f"{begin:%H:%M:%S}" <= r["t"] <= f"{end:%H:%M:%S}"]
low, both = min(some, key=lambda r: r["available"]), min(some, key=lambda r: r["available"] + r["lists"])
print(f"{'ready' if ready else 'NOT READY, last line'} {(end - begin).total_seconds():.0f} s after the container started ({begin:%T} to {end:%T})")
print(f"lowest available {low['available'] / 1024:.2f} GiB at {low['t']}, {low['lists'] / 1024:.2f} more on the CPUs' lists; "
      f"lowest of both together {(both['available'] + both['lists']) / 1024:.2f} GiB at {both['t']}")
for left, total, workers in re.findall(r"process compile: (\d+) of (\d+) kernels left, (\d+) worker", log):
    print(f"  compile: {left} of {total} kernels left, {workers} processes")
print("  compile seconds:", " + ".join(re.findall(r"warm index: .* in ([\d.]+) s", log)))
