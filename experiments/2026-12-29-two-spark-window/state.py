#!/usr/bin/env python3
"""usage: state.py OUT   Until stopped, twice a second: time, MemAvailable, the free pages on the CPUs' own lists and SecPageTables, in KiB, and Linux's free
blocks of the largest size. For the prompts of rising length: MemAvailable does not say where memory went, and the CPUs' lists can hold some GiB of it."""
import os, sys, time

page = os.sysconf("SC_PAGE_SIZE") // 1024
out = open(sys.argv[1], "w", buffering=1)
while True:
    info = {l.split(":")[0]: l.split()[1] for l in open("/proc/meminfo")}
    lists = sum(int(l.split()[1]) for l in open("/proc/zoneinfo") if l.strip().startswith("count:")) * page
    blocks = sum(int(l.split()[-1]) for l in open("/proc/buddyinfo") if "Normal" in l)
    out.write(f"{time.time():.2f} {info['MemAvailable']} {lists} {info['SecPageTables']} {blocks}\n")
    time.sleep(0.5)
