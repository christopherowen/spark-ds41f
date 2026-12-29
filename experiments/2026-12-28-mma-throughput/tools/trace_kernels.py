"""usage: trace_kernels.py TRACE.sqlite...   GPU time and launches of every kernel in nsys exports, largest first.

A kernel launched early waits inside for the one before it, so a moment with several kernels on one stream counts for the one that started first."""
import collections, sqlite3, sys

total, launches, own = collections.Counter(), collections.Counter(), collections.Counter()
for path in sys.argv[1:]:
    db = sqlite3.connect(path)
    names = dict(db.execute("select id, value from StringIds"))
    rows = sorted(db.execute("select start, end, streamId, shortName from CUPTI_ACTIVITY_KIND_KERNEL"))
    busy = {}
    for start, end, stream, name in rows:
        name = names[name]
        launches[name] += 1; total[name] += end - start
        own[name] += max(0, end - max(start, busy.get(stream, 0)))
        busy[stream] = max(end, busy.get(stream, 0))
everything = sum(own.values())
for name, ns in own.most_common(45):
    print(f"{name[:58]:58s} {launches[name]:7d} {ns / 1e6:9.2f} ms {100 * ns / everything:5.1f}%  {ns / launches[name] / 1e3:8.2f} us a launch (whole {total[name] / launches[name] / 1e3:8.2f})")
