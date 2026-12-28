#!/usr/bin/env python3
"""From a missing expert's arrival to its kernels, out of an nsys trace: arrival.py TRACE.sqlite...

Needs steps.py of 2026-12-28-one-spark-step-time beside it or on PYTHONPATH (trace.sh puts it there). For each layer that misses
experts, in microseconds: when the last W1/W3 piece was handed to the copy, when that copy began and ended, when the wait for it
was queued on the kernels' stream, when each kernel of the missing experts was launched and began; the same for W2; and
how long the GPU had nothing to do before the first of them. Layers are grouped by missing experts, from the bytes copied."""
import bisect, collections, sqlite3, statistics as st, sys

import steps as S

PIECE = 65536  # smaller copies are not weights


def rows(path):
    d = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    names = dict(d.execute("select id, value from StringIds"))
    api = {}
    waits = []
    for start, end, corr, name in d.execute("select start, end, correlationId, nameId from CUPTI_ACTIVITY_KIND_RUNTIME order by start"):
        name = names[name]
        api[corr] = (start, end, name)
        if "StreamWaitEvent" in name:
            waits.append((start, end))
    kernels = [(s, e, names[n], c, q) for s, e, n, c, q in d.execute(
        "select start, end, shortName, correlationId, streamId from CUPTI_ACTIVITY_KIND_KERNEL order by start")]
    copies = [(s, e, b, c, q) for s, e, b, c, q in d.execute(
        "select start, end, bytes, correlationId, streamId from CUPTI_ACTIVITY_KIND_MEMCPY order by start")]
    return api, waits, kernels, copies


def layers(path):
    api, waits, kernels, copies = rows(path)
    starts = [k[0] for k in kernels]
    big = collections.Counter(c[4] for c in copies if c[2] >= PIECE)
    stream = big.most_common(1)[0][0] if big else None
    moved = sorted((api[c[3]][0], api[c[3]][1], c[0], c[1], c[2]) for c in copies if c[4] == stream and c[3] in api)
    asked = [m[0] for m in moved]
    for step in S.trace(path):
        for layer in step["layers"]:
            if not layer["missing"] or not layer.get("next"):
                continue
            a, b = layer["router"], layer["next"]
            inside = kernels[bisect.bisect_left(starts, a - 1000):bisect.bisect_left(starts, b)]
            moe = [k for k in inside if k[2].startswith(("moe_", "copy_valid")) and k[3] in api]
            firsts = [i for i, k in enumerate(moe) if k[2].startswith("moe_dispatch")]
            if not firsts:
                continue
            miss = moe[firsts[-1]:]
            grouped = [k for k in miss if k[2].startswith("moe_grouped")]
            if len(grouped) < 2:
                continue
            up, down = grouped[0], grouped[-1]
            swiglu = next((k for k in miss if k[2].startswith("moe_swiglu")), None)
            pieces = moved[bisect.bisect_left(asked, a):bisect.bisect_left(asked, api[down[3]][0])]
            wait = [w for w in waits if a < w[0] < api[down[3]][0]]
            before_up = [w for w in wait if w[0] < api[up[3]][0]]
            before_down = [w for w in wait if w[0] > api[up[3]][0]]
            w13 = [p for p in pieces if before_up and p[0] < before_up[-1][0]]
            w2 = [p for p in pieces if before_down and p[0] < before_down[-1][0] and p not in w13]
            busy_to = max((k[1] for k in inside if k[0] < up[0] and k is not up and not k[2].startswith("moe_dispatch")), default=a)
            yield dict(router=a, end=max(k[1] for k in inside if k[2].startswith("moe_")), next=b, w13=w13, w2=w2, up=up, down=down, swiglu=swiglu,
                       dispatch=miss[0], wait13=before_up[-1] if before_up else None, wait2=before_down[-1] if before_down else None,
                       api=api, busy_to=busy_to, two=len(firsts) > 1)


def main(paths):
    table = collections.defaultdict(lambda: collections.defaultdict(list))
    for path in paths:
        for l in layers(path):
            api = l["api"]
            up, down, disp = l["up"], l["down"], l["dispatch"]
            n = sum(p[4] for p in l["w13"] + l["w2"]) / S.EXPERT
            row = table[min(5, max(0, round(n)))]
            put = lambda k, v: row[k].append(v / 1e3)
            put("router to end of layer", l["end"] - l["router"])
            if l["w13"]:
                last = l["w13"][-1]
                put("W13 router to last piece handed to its copy", last[0] - l["router"])
                put("W13 that call", last[1] - last[0])
                put("W13 call to copy begins", last[2] - last[0])
                put("W13 copy", last[3] - last[2])
                put("W13 last piece handed over to first kernel begins", up[0] - last[0])
                put("W13 copy ended to dispatch begins", disp[0] - last[3])
                put("W13 copy ended to gate_up begins", up[0] - last[3])
                put("W13 GPU idle before gate_up, dispatch not counted", up[0] - max(l["busy_to"], l["router"]))
                put("W13 last piece handed over to wait queued", l["wait13"][1] - last[0])
            if l["wait13"]:
                w = l["wait13"][1]
                put("CPU wait queued to dispatch launch", api[disp[3]][0] - w)
                put("CPU dispatch launch call", api[disp[3]][1] - api[disp[3]][0])
                put("CPU dispatch launched to gate_up launch", api[up[3]][0] - api[disp[3]][1])
                put("CPU gate_up launch call", api[up[3]][1] - api[up[3]][0])
                put("CPU wait queued to gate_up launched", api[up[3]][1] - w)
                put("GPU dispatch launch call ended to it begins", disp[0] - api[disp[3]][1])
                put("GPU dispatch kernel", disp[1] - disp[0])
                put("GPU dispatch ended to gate_up begins", up[0] - disp[1])
                put("GPU gate_up launch call ended to it begins", up[0] - api[up[3]][1])
            put("GPU gate_up kernel", up[1] - up[0])
            put("GPU down kernel", down[1] - down[0])
            if l["w2"]:
                last = l["w2"][-1]
                put("W2 gate_up ends to last piece handed over", last[0] - up[1])
                put("W2 last piece handed over to copy ended", last[3] - last[0])
                put("W2 copy ended to down begins", down[0] - last[3])
                put("W2 last piece handed over to down begins", down[0] - last[0])
    order = []
    for n in sorted(table):
        order += [k for k in table[n] if k not in order]
    for n in sorted(table):
        print(f"missing {n}: {len(table[n]['router to end of layer'])} layers")
    print(f"{'microseconds, median (mean)':52s}" + "".join(f"{n:>16d}" for n in sorted(table)))
    for k in order:
        print(f"{k:52s}" + "".join(f"{st.median(v):9.0f} ({st.mean(v):.0f})".rjust(16) if (v := table[n].get(k)) else " " * 16 for n in sorted(table)))


if __name__ == "__main__":
    main(sys.argv[1:])
