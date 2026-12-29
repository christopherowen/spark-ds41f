#!/usr/bin/env python3
"""cpu_lists.py [SECONDS]: wait, five minutes at most, until less than 0.5 GiB of free memory is left on the CPUs' own lists. Changes nothing.

What a process frees stays on the list of its CPU, up to 0.8 GiB each on GB10, and comes back at a few MiB a second. Until then no other CPU gets it and
MemAvailable leaves it out. An engine that starts right after another one ended has that much less for its own start (`cpu_lists.py` of the package)."""
import os, re, sys, time

start, most = time.time(), float(sys.argv[1]) if len(sys.argv) > 1 else 300


def waiting():
    return sum(int(n) for n in re.findall(r"cpu: \d+\s+count:\s+(\d+)", open("/proc/zoneinfo").read())) * os.sysconf("SC_PAGE_SIZE") / 2**30


first = now = waiting()
while now >= 0.5 and time.time() - start < most:
    time.sleep(2)
    now = waiting()
print(f"free memory on the CPUs' own lists: {first:.2f} GiB, after {time.time() - start:.0f} s {now:.2f} GiB")
sys.exit(now >= 0.5)
