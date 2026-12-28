"""usage: drive.py EXPERT_FILE ROW_FILE    Read-only. The drive's rate for 1 MiB direct reads at several depths, and how long a
4 KiB read takes meanwhile. One thread per read under way, as many as the depth."""
import mmap, os, random, sys, threading, time
big, small = sys.argv[1:3]
MIB = 1 << 20
fb, fs = os.open(big, os.O_RDONLY | os.O_DIRECT), os.open(small, os.O_RDONLY | os.O_DIRECT)
nb, ns = os.fstat(fb).st_size // MIB - 1, os.fstat(fs).st_size // 4096 - 1
def run(depth, seconds=1.5):
    stop = time.perf_counter() + seconds; lat, done, probe = [], [0] * depth, []
    def reader(k):
        buf = mmap.mmap(-1, MIB); rnd = random.Random(k + depth * 100); own = []
        while time.perf_counter() < stop:
            t = time.perf_counter(); os.preadv(fb, [buf], rnd.randrange(nb) * MIB); own.append(time.perf_counter() - t); done[k] += 1
        lat.extend(own)
    def prober():
        buf = mmap.mmap(-1, 4096); rnd = random.Random(7 + depth)
        while time.perf_counter() < stop:
            t = time.perf_counter(); os.preadv(fs, [buf], rnd.randrange(ns) * 4096); probe.append(time.perf_counter() - t); time.sleep(0.0005)
    th = [threading.Thread(target=reader, args=(k,)) for k in range(depth)] + [threading.Thread(target=prober)]
    [t.start() for t in th]; [t.join() for t in th]
    lat.sort(); probe.sort(); q = lambda a, p: round(1e3 * a[int(len(a) * p)], 3) if a else None
    print(f"depth {depth:3d}  {sum(done) / seconds / 1000:6.2f} MiB/ms  1 MiB read: median {q(lat, .5)} p95 {q(lat, .95)} ms   4 KiB read: median {q(probe, .5)} p95 {q(probe, .95)} p99 {q(probe, .99)} ms ({len(probe)})", flush=True)
for d in (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64):
    run(d)
for d in (16, 8, 4, 2):
    run(d)
