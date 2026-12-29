"""usage: evictions_report.py FOLDER   From evictions.tsv and evictions-client.json: by the rows of a step, what the NEXT step had to read, and how much of that the step had evicted itself."""
import json, sys
d = sys.argv[1]; lines = [l.rstrip("\n") for l in open(f"{d}/evictions.tsv")]; steps = [list(map(float, l.split("\t"))) for l in lines if not l.startswith("#")]
print(*[l[:700] for l in lines if l.startswith("#")] or ["no faults in the recorder"], sep="\n")
BINS = ((1, 15), (16, 19), (20, 23), (24, 27), (28, 32), (33, 64))
for g in json.load(open(f"{d}/evictions-client.json"))["groups"]:
    off = g["ended"] - max(r["last"] for r in g["requests"]) - 0.25; first = max(r["first"] for r in g["requests"]) + off; end = min(r["last"] for r in g["requests"]) + off  # while all of them run
    s = [x for x in steps if first <= x[0] <= end]; pairs = [(a, b) for a, b in zip(s, s[1:])]
    print(f"\n{g['name']}: {len(s)} steps while all {len(g['requests'])} run, {g['tps']:.2f} tokens a second\n")
    print("| rows of the step | steps | ms | evicted in it | next step: asked on demand | of these evicted by the step | and used shortly before | evicted earlier in the next step itself | asked ahead | of these evicted by the step | next step's rows |\n|---|" + "---:|" * 10)
    for lo, hi in (*BINS, (1, 64)):
        p = [(a, b) for a, b in pairs if lo <= a[1] <= hi]; n = len(p)
        if not n: continue
        m = lambda f: sum(f(a, b) for a, b in p) / n
        need, by = m(lambda a, b: b[3]), m(lambda a, b: b[4]); ahead, aby = m(lambda a, b: b[7]), m(lambda a, b: b[8])
        print(f"| {'all' if hi == 64 and lo == 1 else f'{lo} to {hi}' if hi < 64 else f'{lo} and more'} | {n} | {1000 * m(lambda a, b: b[0] - a[0]):.0f} | {m(lambda a, b: a[2]):.0f} | {need:.1f} | {by:.1f} ({100 * by / max(need, 1e-9):.0f}%) | "
              f"{m(lambda a, b: b[5]):.1f} | {m(lambda a, b: b[6]):.1f} | {ahead:.1f} | {aby:.1f} ({100 * aby / max(ahead, 1e-9):.0f}%) | {m(lambda a, b: b[1]):.1f} |")
