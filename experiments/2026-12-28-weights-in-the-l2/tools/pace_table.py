"""usage: pace_table.py prefetch_pace.json...   The windows of prefetch_pace.py against the old fill ("before, 4 blocks"): what arrives, and the change of the
walk beside the fill, of the read after it, and of both together, in us (negative is faster). Several files are blocks of the same test: every one is shown."""
import collections, json, sys

runs = [json.load(open(path)) for path in sys.argv[1:]]
OLD = "before, 4 blocks"
for title in ("beside latency-bound kernels", "the windows of a layer by the number of Sparks"):
    cells = collections.defaultdict(list)
    for run in runs:
        for r in run[title]:
            cells[(r.get("sparks"), r.get("window"), r["mb"], r["walk of loads"]), r["fill"]].append(r)
    print(f"\n{title}")
    totals = collections.defaultdict(lambda: [0.0] * len(runs))
    for (cell, form), rows in cells.items():
        old = cells[cell, OLD]
        change = [r["both us"] - o["both us"] for r, o in zip(rows, old)]
        for i, c in enumerate(change):
            totals[cell[0], cell[1], form][i] += c
        first = (r["both us"] - r["read us"] for r in rows)
        print(f"{str(cell):28} {form:30} held", *(f"{r['held']:.2f}" for r in rows), " walk", *(f"{f:6.1f}" for f in first), " read", *(f"{r['read us']:6.1f}" for r in rows),
              " both against old", *(f"{c:+6.1f}" for c in change))
    print("\nmean change of a window over its walks, us, a run each")
    walks = collections.Counter(cell[:2] for cell, form in cells if form == OLD)
    for (sparks, window, form), change in totals.items():
        print(f"{str((sparks, window)):16} {form:30}", *(f"{c / walks[sparks, window]:+6.1f}" for c in change))
