"""Layers with missing experts out of an nsys trace, by whether their kernels read frames: framed.py TRACE.sqlite...
Kernels that read slots are let go by a value that the copy stream writes, those that read frames by the CPU."""
import bisect, collections, sqlite3, statistics as st, sys

import steps as S

table = collections.defaultdict(list)
steps = 0
for path in sys.argv[1:]:
    d = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    calls = collections.defaultdict(list)
    for start, name in d.execute("select r.start, s.value from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id = r.nameId "
                                 "where s.value like 'cuStream%Value32%' or s.value like 'cudaStreamWaitEvent%' order by r.start"):
        calls["write" if "Write" in name else "wait" if "WaitValue" in name else "event"].append(start)
    kernels = [(s, e, n) for s, e, n in d.execute("select k.start, k.end, s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.shortName "
                                                  "where s.value like 'moe_%' or s.value like 'copy_valid%' order by k.start")]
    starts = [k[0] for k in kernels]
    inside = lambda what, a, b: bisect.bisect_left(calls[what], b) - bisect.bisect_left(calls[what], a)
    for step in S.trace(path):
        steps += 1
        for layer in step["layers"]:
            if not layer["missing"] or not layer.get("next"):
                continue
            a, b = layer["router"], layer["next"]
            mine = kernels[bisect.bisect_left(starts, a):bisect.bisect_left(starts, b)]
            if not mine:
                continue
            idle, at = 0, a
            for s, e, _ in mine:
                idle, at = idle + max(0, s - at), max(at, e)
            how = "slots" if inside("write", a, b) or not inside("wait", a, b) else "frames"
            table[round(layer["missing"]), how].append(((max(k[1] for k in mine) - a) / 1e3, idle / 1e3))
for (missing, how), rows in sorted(table.items()):
    total, idle = zip(*rows)
    print(f"missing {missing} {how}: {len(rows) / steps:5.2f} layers a step, router to end {st.median(total):6.0f} ({st.mean(total):6.0f}), "
          f"GPU without an expert kernel {st.median(idle):6.0f} ({st.mean(idle):6.0f})")
