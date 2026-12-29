#!/usr/bin/env python3
"""drive_age.py FILE...   How fast does the drive read whole experts of these files, by when and how they were written? O_DIRECT, 1 MiB pieces, as many at a time as DEPTH; files in turns, random experts."""
import mmap, os, random, sys, time
from concurrent.futures import ThreadPoolExecutor
M = 1 << 20; depth = int(os.environ.get("DEPTH", 34)); pool = ThreadPoolExecutor(depth); buffers = [mmap.mmap(-1, M) for _ in range(depth)]; random.seed(1)
def read(job): fd, at, n, b = job; assert os.preadv(fd, [memoryview(buffers[b])[:n]], at) == n; return n
fds = [os.open(f, os.O_RDONLY | os.O_DIRECT) for f in sys.argv[1:]]; seconds = [0.0] * len(fds); got = [0] * len(fds); one = [[] for _ in fds]
for turn in range(int(os.environ.get("TURNS", 150))):
    order = list(range(len(fds))); random.shuffle(order)
    for i in order:
        size = os.fstat(fds[i]).st_size // 4096 * 4096; experts = depth // 17; jobs = []
        for e in range(experts):
            at = random.randrange(0, (size - 18 * M) // 4096) * 4096; jobs += [(fds[i], at + k * M, M, len(jobs) + k) for k in range(17)]
        t = time.perf_counter(); n = sum(pool.map(read, jobs)); d = time.perf_counter() - t; seconds[i] += d; got[i] += n; one[i].append(n / d / 1e9)
for f, s, n, o in zip(sys.argv[1:], seconds, got, one): o.sort(); print(f"{n / s / 1e9:6.2f} GB/s, middle {o[len(o) // 2]:6.2f}  {time.strftime('%m-%d %H:%M', time.gmtime(os.stat(f).st_mtime))}  {f[-60:]}")
