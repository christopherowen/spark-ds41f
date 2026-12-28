#!/usr/bin/env python3
"""What expert copies wait for, from an nsys trace: copies.py TRACE.sqlite

The expert copies are those of the stream that moves the most bytes from pinned to GPU memory. A copy is late by the
time between its call, or the end of the copy before it on that stream, and its start on the GPU. For each late copy
this names what was issued before it on other streams and still had not finished: the copy or memset that ended last
before the expert copy started, and the kernel that was running."""
import bisect, collections, sqlite3, sys

KINDS = {1: "pinned/host to GPU", 2: "GPU to host", 8: "GPU to GPU", 10: "peer"}
LATE = 200_000  # ns


def size(n):
    for limit, name in ((4096, "up to 4 KiB"), (65536, "up to 64 KiB"), (2**20 - 1, "up to 1 MiB"), (2**20, "1 MiB"), (2**26, "up to 64 MiB")):
        if n <= limit:
            return name
    return "over 64 MiB"


d = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
tables = {r[0] for r in d.execute("select name from sqlite_master where type='table'")}
sql = ("select c.start, c.end, c.streamId, {kind}, c.bytes, r.start, r.end from {table} c "
       "join CUPTI_ACTIVITY_KIND_RUNTIME r on r.correlationId = c.correlationId and r.globalTid / 0x1000000 = c.globalPid / 0x1000000")
ops = [(*r, "copy") for r in d.execute(sql.format(kind="c.copyKind", table="CUPTI_ACTIVITY_KIND_MEMCPY"))]
if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
    ops += [(*r, "memset") for r in d.execute(sql.format(kind="0", table="CUPTI_ACTIVITY_KIND_MEMSET"))]
kernels = d.execute("select k.start, k.end, k.streamId, s.value from CUPTI_ACTIVITY_KIND_KERNEL k "
                    "join StringIds s on s.id = k.shortName order by k.start").fetchall()
moved = collections.Counter()
for o in ops:
    if o[7] == "copy" and o[3] == 1:
        moved[o[2]] += o[4]
stream = moved.most_common(1)[0][0]
experts = sorted((o for o in ops if o[2] == stream and o[7] == "copy"), key=lambda o: o[5])
others = sorted((o for o in ops if o[2] != stream), key=lambda o: o[1])
span = (max(o[1] for o in ops) - min(o[0] for o in ops)) / 1e6
print(f"{span:.0f} ms traced; {len(experts)} copies of {sum(o[4] for o in experts) / 1e9:.1f} GB on stream {stream}, "
      f"{sum(o[1] - o[0] for o in experts) / 1e6:.0f} ms of copying; {len(kernels)} kernels")

print("\nCopies and memsets of other streams")
kinds = collections.defaultdict(lambda: [0, 0, 0, 0])
for o in others:
    k = kinds[(o[7], KINDS.get(o[3], str(o[3])) if o[7] == "copy" else "", size(o[4]), o[2])]
    k[0] += 1; k[1] += o[4]; k[2] += o[1] - o[0]; k[3] += max(0, o[0] - o[6])
for key, (n, b, t, w) in sorted(kinds.items(), key=lambda kv: -kv[1][3])[:25]:
    print(f"  {n:7d} x {' '.join(map(str, key[:3])):42s} stream {key[3]:<4d} {b / 1e9:8.3f} GB {t / 1e6:8.1f} ms on the GPU, {w / 1e6 / n:8.2f} ms after the call")

ends, late, by, running = [o[1] for o in others], 0, collections.Counter(), collections.Counter()
starts = [k[0] for k in kernels]
previous = 0
total = 0
for o in experts:
    ready = max(o[6], previous)
    previous = max(previous, o[1])
    wait = o[0] - ready
    if wait < LATE:
        continue
    late += 1; total += wait
    # Issued before this copy, still unfinished when it could have started, and finished when it did start.
    i = bisect.bisect_right(ends, o[0]); found = "nothing on another stream"
    while i > 0 and ends[i - 1] > ready:
        c = others[i - 1]
        if c[5] < o[5]:
            found = f"{c[7]} {KINDS.get(c[3], '') if c[7] == 'copy' else ''} {size(c[4])}, stream {c[2]}, ended {'<20 us' if o[0] - c[1] < 20_000 else '<200 us' if o[0] - c[1] < 200_000 else 'over 200 us'} before"
            break
        i -= 1
    by[found] += wait
    j = bisect.bisect_right(starts, o[0]) - 1
    if j >= 0:
        running[f"{kernels[j][3]} ({'running' if kernels[j][1] > o[0] else 'just ended'})"] += wait
print(f"\n{late} expert copies started more than {LATE / 1e6} ms late, {total / 1e6:.0f} ms in all. Behind:")
for k, v in by.most_common(12):
    print(f"  {v / 1e6:9.1f} ms  {k}")
print("\nThe last kernel started before the late copy did:")
for k, v in running.most_common(12):
    print(f"  {v / 1e6:9.1f} ms  {k}")

# Time without a kernel or with one, from the first to the last kernel.
busy = last = 0
for s, e, _, _ in kernels:
    if e > last:
        busy += e - max(s, last); last = e
print(f"\nGPU with a kernel {busy / 1e6:.0f} ms of {(last - kernels[0][0]) / 1e6:.0f}")
