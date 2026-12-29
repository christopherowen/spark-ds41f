#!/usr/bin/env python3
"""Layers of a trace by missing experts: by_missing.py ARM=TRACE.sqlite[,TRACE.sqlite] ...

Each expert that arrives leaves one copy of 640 KiB, the last of its W2 half. A layer's missing experts are those that
arrive between its router and its last expert kernel. Needs steps.py of 2026-12-28-one-spark-step-time beside it."""
import collections, sqlite3, statistics as st, sys

import steps as S

for arg in sys.argv[1:]:
    arm, paths = arg.split("=")
    rows, n = collections.defaultdict(list), 0
    for path in paths.split(","):
        d = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        done = [t for t, in d.execute("select start from CUPTI_ACTIVITY_KIND_MEMCPY where bytes=655360 order by start")]
        last = [t for t, in d.execute("select k.start from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName"
                                      " where s.value like 'moe_%' order by k.start")]
        for step in S.trace(path):
            n += 1
            for layer in step["layers"]:
                if not layer["moe"] or not layer.get("next"):
                    continue
                a, b = layer["router"], layer["next"]
                end = max(t for t in last if a <= t < b)
                missing = max(1, sum(a <= t < end for t in done)) if layer["missing"] else 0
                rows[min(missing, 4)].append(((layer["moe"] - a) / 1e6, (b - a) / 1e6))
    print(f"{arm}: {n} steps")
    for k in sorted(rows):
        gap, whole = zip(*rows[k])
        late = sum(g > 0.25 for g in gap) / len(gap)
        print(f"  {k if k < 4 else '4+'} missing: {len(gap) / n:5.1f} layers a step, to the first expert kernel {st.mean(gap):.3f} ms (over 0.25 in {100 * late:3.0f}%), "
              f"to the end of the layer mean {st.mean(whole):.3f} median {st.median(whole):.3f} ms, in all {sum(whole) / n:6.2f} ms a step")
