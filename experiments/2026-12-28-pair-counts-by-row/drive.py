#!/usr/bin/env python3
"""drive.py FILE: the drive's rate in GB/s, three times 1.5 s of random direct reads of 1 MiB, 32 at a time. Read-only."""
import mmap, os, random, sys, threading, time

MIB = 1 << 20
file = os.open(sys.argv[1], os.O_RDONLY | os.O_DIRECT)
size = os.fstat(file).st_size // MIB - 1
rates = []
for turn in range(3):
    done, start = [0] * 32, time.perf_counter()

    def reader(k):
        buffer, places = mmap.mmap(-1, MIB), random.Random(100 * turn + k)
        while time.perf_counter() < start + 1.5:
            done[k] += os.preadv(file, [buffer], places.randrange(size) * MIB)

    threads = [threading.Thread(target=reader, args=(k,)) for k in range(32)]
    [t.start() for t in threads]; [t.join() for t in threads]
    rates.append(sum(done) / (time.perf_counter() - start) / 1e9)
print("drive, GB/s:", *(f"{r:.2f}" for r in rates))
