#!/usr/bin/env python3
"""What one layer of layer_bench.py does, from an nsys trace: timeline.py TRACE.sqlite ROWS.json MISSING [one]

Times in microseconds from the first call of the layer. Medians over all layers that miss that many experts; with "one", one of them in full."""
import bisect, collections, json, sqlite3, statistics as st, sys

path, rows, missing = sys.argv[1], json.load(open(sys.argv[2])), int(sys.argv[3])
d = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
names = dict(d.execute("select id, value from StringIds"))
api = [(s, e, c, names[n]) for s, e, c, n in d.execute("select start, end, correlationId, nameId from CUPTI_ACTIVITY_KIND_RUNTIME order by start")]
work = {c: ("kernel", s, e, names[n]) for s, e, n, c in d.execute("select start, end, shortName, correlationId from CUPTI_ACTIVITY_KIND_KERNEL")}
work |= {c: ("copy", s, e, b) for s, e, b, c in d.execute("select start, end, bytes, correlationId from CUPTI_ACTIVITY_KIND_MEMCPY")}
tables = {t for t, in d.execute("select name from sqlite_master")}

# A layer lies between two calls of cudaDeviceSynchronize or an event's wait: find its kernels by moe_dispatch.
sums = [i for i, a in enumerate(api) if a[2] in work and work[a[2]][0] == "kernel" and "reduce" in work[a[2]][3].lower()]
layers = []
for i, j in zip(sums, sums[1:] + [len(api)]):
    calls = api[i + 1:j]
    first = next((k for k, a in enumerate(calls) if "Synchronize" in a[3]), None)
    if first is None:
        continue
    calls = calls[first + 1:]
    if any(a[2] in work and str(work[a[2]][3]).startswith("moe_dispatch") for a in calls):
        layers.append(calls)
layers = layers[len(layers) - len(rows):]
chosen = [c for c, r in zip(layers, rows) if r["missing"] == missing]
print(f"{len(layers)} layers of {len(rows)}, {len(chosen)} with {missing} missing")


def events(calls):
    t0, seen, out = calls[0][0], collections.Counter(), []
    for s, e, c, name in calls:
        w = work.get(c)
        kind = name.split("_v")[0] if w is None else f"{w[0]} {w[3] if w[0] == 'kernel' else 'piece' if w[3] >= 65536 else 'small'}"
        seen[kind] += 1
        out.append((kind, seen[kind], (s - t0) / 1e3, (e - t0) / 1e3, *((None, None) if w is None else ((w[1] - t0) / 1e3, (w[2] - t0) / 1e3))))
    return out


if "one" in sys.argv:
    for kind, n, s, e, a, b in events(chosen[len(chosen) // 2]):
        print(f"{s:8.1f} {e - s:6.1f}  {kind:44s} {n:3d}" + ("" if a is None else f"   on the GPU {a:8.1f} to {b:8.1f} ({b - a:6.1f})"))
    sys.exit()
table = collections.defaultdict(list)
for calls in chosen:
    for kind, n, *times in events(calls):
        table[kind, n].append(times)
for (kind, n), times in sorted(table.items(), key=lambda x: st.median(t[0] for t in x[1])):
    if len(times) * 2 < len(chosen):
        continue
    s, e = (st.median(t[k] for t in times) for k in (0, 1))
    gpu = [t for t in times if t[2] is not None]
    print(f"{s:8.1f} {e - s:6.1f}  {kind:44s} {n:3d}" + ("" if not gpu else f"   on the GPU {st.median(t[2] for t in gpu):8.1f} to {st.median(t[3] for t in gpu):8.1f}"))
