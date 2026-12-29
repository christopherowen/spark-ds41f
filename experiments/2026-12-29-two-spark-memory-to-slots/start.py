#!/usr/bin/env python3
"""start.py BOOT_DIR...: the lowest MemAvailable of both nodes from the engine's first line of output to the first request, and when it was.
Before that line the launcher joins small free pieces, which takes nearly all free memory for a moment."""
import calendar, json, re, sys, time

for d in sys.argv[1:]:
    first = min(r["start"] for r in json.load(open(f"{d}/client.json"))["groups"][0]["requests"])
    for node in ("head", "peer"):
        stamp = next(m[0] for l in open(f"{d}/{node}.log", errors="replace") if (m := re.match(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", l)))
        begun = calendar.timegm(time.strptime(stamp, "%Y-%m-%dT%H:%M:%S"))
        rows = [l.split() for l in open(f"{d}/{node}.samples") if not l.startswith("gpu")]
        rows = [(int(r[2]), float(r[0])) for r in rows if len(r) == 3 and begun <= float(r[0]) <= first]
        least, at = min(rows)
        print(f"{d.rstrip('/').rsplit('/', 1)[-1]}: {node} lowest {least / 1048576:.2f} GiB while starting, {at - begun:.0f} s after its first line; {rows[-1][0] / 1048576:.2f} GiB before the first request")
