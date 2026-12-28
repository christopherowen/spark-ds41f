#!/usr/bin/env python3
"""How fast the readers of the prefetched weights ran in an nsys trace of decode steps: readers.py STEPS.py TRACE.sqlite...

STEPS.py is steps.py of 2026-12-28-one-spark-step-time: it cuts the trace into steps and names the kernels. For each dense weight of the model this lists the
time of its projection, launch by launch, and what lay between the end of the prefetch that holds it and its start: time, and bytes copied from the drive.
A projection that reads its weight from the L2 is far quicker than the memory's rate allows, so its rate says whether the prefetch reached it."""
import collections, importlib.util, sqlite3, statistics, sys

spec = importlib.util.spec_from_file_location("steps", sys.argv[1])
steps = importlib.util.module_from_spec(spec); spec.loader.exec_module(steps)
# bytes a layer reads on one Spark, and the window that names the weight first
READS = dict(wqa_wkv=(1792 * 5120, "NEXT"), wq_b=(327680 * 128, "NEXT"), wo_a=(262144 * 128, "WO"), wo_b=(327680 * 128, None), shared=((184320 + 92160) * 128, "FFN"))


def readers(path):
    d = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    ker = d.execute("select k.start, k.end, s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.shortName order by k.start").fetchall()
    copies = d.execute("select start, bytes from CUPTI_ACTIVITY_KIND_MEMCPY where bytes > 65536 order by start").fetchall()
    cuts = [i for i, r in enumerate(ker) if r[2] == "vocab_screen_greedy_partials_kernel"]
    for number, (a, b) in enumerate(zip(cuts, cuts[1:])):
        state, windows, layer = dict(part="head", gemm=0, routed=False, engram=False), [], 0
        for start, stop, name in ker[a:b]:
            # the same walk as steps.step
            if name == "attention_front_kernel":
                state["part"] = "drafter"
            elif name == "copy_apply_kernel":
                state["part"] = "between steps"
            elif name == "engram_hash_kernel":
                state.update(part="between steps", next=True)
            elif state.get("next") and name.startswith("mhc"):
                state.update(part="model", next=False)
            if name == "engram_rows_step_kernel":
                state["engram"] = True
            if state["part"] == "model" and name.startswith("mhc") and state["routed"]:
                state.update(routed=False, gemm=0); layer += 1
            if name == "l2_prefetch_kernel":
                windows.append((start, stop, state["part"], layer, state["routed"]))
                continue
            what = steps.label(name, state)
            if state["part"] == "model" and name in ("router_lookahead_topk_kernel", "moe_dispatch_kernel"):
                state["routed"] = True
            if what in READS and state["part"] == "model" and "gemm" in name:
                last = windows[-1] if windows else None
                yield dict(step=number, layer=layer, what=what, us=(stop - start) / 1e3, since=(start - last[1]) / 1e3 if last else None,
                           fill=(last[1] - last[0]) / 1e3 if last else None, copied=sum(n for t, n in copies if last and last[0] <= t < start) / 1e6)


rows = [r for path in sys.argv[2:] for r in readers(path)]
by = collections.defaultdict(list)
for r in rows:
    by[r["what"]].append(r)
q = lambda v: "/".join(f"{x:.1f}" for x in (statistics.quantiles(v, n=10)[i] for i in (0, 4, 8))) if len(v) > 1 else "-"
print(f"{len({(r['step']) for r in rows})} steps, {len(rows)} launches; us and since: 10/50/90%")
for what, group in by.items():
    size, window = READS[what]
    n = len({(r["step"], r["layer"]) for r in group})
    us = [r["us"] for r in group]
    print(f"{what:8s} {len(group):5d} launches  {size / 1e6:5.1f} MB a layer  us {q(us)}  {size * n / sum(us) / 1e3:4.0f} GB/s  "
          f"us since the last prefetch ended {q([r['since'] for r in group if r['since'] is not None])}  its fill {q([r['fill'] for r in group if r['fill'] is not None])}  window {window}")
print("\nby layer: median us of each weight, and MB copied from the drive between the prefetch and the reader")
names = list(READS)
for layer in sorted({r["layer"] for r in rows}):
    cells = []
    for what in names:
        g = [r for r in by[what] if r["layer"] == layer]
        cells.append(f"{what} {statistics.median(r['us'] for r in g):6.1f} ({statistics.mean(r['copied'] for r in g):5.0f})" if g else f"{what} -")
    print(f"{layer:3d}  " + "  ".join(cells))
