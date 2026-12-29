"""usage: report.py FOLDER [NAME]   From NAME.tsv and NAME.json (hold-evictions): by the experts that a step reads, how many of them it had evicted itself before their layer ran, or the step before had,
and how many of these had been used within the last pass. Those are what the hold of the step before keeps: the share in the last column is the most that it can save."""
import json, sys
d, name = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "hold-evictions"; lines = [l.rstrip("\n") for l in open(f"{d}/{name}.tsv")]; steps = [list(map(float, l.split("\t"))) for l in lines if not l.startswith("#")]
print(*[l[:700] for l in lines if l.startswith("#")] or ["no faults in the recorder"], sep="\n")
total = {}
for g in json.load(open(f"{d}/{name}.json"))["groups"]:
    q = g["requests"]; s = [x for x in steps if max(r["first"] for r in q) <= x[0] <= min(r["last"] for r in q)]  # while all of them run
    print(f"\n{g['name']}: {len(s)} steps while all {len(q)} run, {g['tps']:.2f} tokens a second\n\n| experts read | steps | rows | read | evicted by the step before | used shortly before | evicted in the same step | used shortly before | the hold saves at most |\n|---|" + "---:|" * 8)
    for lo, hi in ((0, 200), (200, 300), (300, 400), (400, 500), (500, 600), (600, 9999), (0, 9999)):
        p = [x for x in s if lo <= x[3] + x[7] < hi]; n = len(p)
        if not n: continue
        m = lambda *k: sum(x[i] for x in p for i in k) / n
        print(f"| {'all' if hi - lo == 9999 else f'{lo} to {hi}' if hi < 9999 else f'{lo} and more'} | {n} | {m(1):.1f} | {m(3, 7):.0f} | {m(4, 8):.1f} | {m(5, 9):.1f} | {m(6, 10):.1f} | {m(11, 12):.1f} | {100 * m(5, 9, 11, 12) / max(m(3, 7), 1e-9):.1f}% |")
