#!/usr/bin/env python3
"""memory.py [--lowest] BOOT_DIR...: MemAvailable of both nodes at each request of client.py: the lowest while it ran, and what was left after it, in GiB.
--lowest: only the least of all boots and both nodes, in MiB, from the end of the first prompt (`longest`) on."""
import bisect, json, sys

short, dirs = sys.argv[1] == "--lowest", [a for a in sys.argv[1:] if a != "--lowest"]
least = []
for d in dirs:
    nodes = []
    for node in ("head", "peer"):
        rows = [l.split() for l in open(f"{d}/{node}.samples") if not l.startswith("gpu")]
        rows = [(float(r[0]), int(r[2])) for r in rows if len(r) == 3]
        nodes.append(([r[0] for r in rows], [r[1] for r in rows]))
    groups = json.load(open(f"{d}/client.json"))["groups"]
    ends = [max(x["last"] for x in g["requests"]) for g in groups]
    starts = [min(x["start"] for x in g["requests"]) for g in groups[1:]] + [ends[-1] + 1]
    if not short:
        print(f"{'':12s}{'prompt':>8s}  head: least  after   peer: least  after")
    for i, g in enumerate(groups):
        line, a, b = f"{g['name']:12s}{max(x['prompt'] for x in g['requests']):8d}", min(x["start"] for x in g["requests"]), ends[i]
        for times, free in nodes:
            now = free[max(bisect.bisect(times, a) - 1, 0):bisect.bisect(times, b) + 1]
            after = free[min(bisect.bisect(times, starts[i]), len(free)) - 1]  # just before the next request
            line += f"{min(now) / 1048576:13.2f}{after / 1048576:7.2f}  "
        if not short:
            print(line.rstrip())
    since = [min(free[bisect.bisect(times, ends[0]) - 1:]) // 1024 for times, free in nodes]  # to the last sample, so that a boot that failed shows why
    least += since
    if not short:
        print(f"least after the first prompt: head {since[0]} MiB, peer {since[1]} MiB")
if short:
    print(min(least))
