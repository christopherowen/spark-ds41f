"""compare_streams.py CONTROL.json NAME=FILE...: per kind and stream count, the mean over batches of the paired change, with a 95% interval."""
import json, math, sys
L = lambda p: json.load(open(p)); c = L(sys.argv[1])
def rate(o): # tokens a second over all streams' own decode windows
    return sum((a["tokens"] - 1) / (a["last"] - a["first"]) for a in o["runs"]) / len(o["runs"])
agg = lambda o: sum(a["tokens"] for a in o["runs"]) / o["wall"]
for a in sys.argv[2:]:
    n, p = a.split("="); d = L(p)
    same = sum(x["sha"] == y["sha"] for o, q in zip(c, d) for x, y in zip(o["runs"], q["runs"])); tot = sum(len(o["runs"]) for o in c)
    print(f"== {n}: same text {same}/{tot}")
    for s in (4, 2):
        for k in ("prose", "code", "structured", "mixed", None):
            i = [j for j, o in enumerate(c) if o["streams"] == s and k in (o["kind"], None)]
            res = []
            for f in (rate, agg):
                v = [100 * (f(d[j]) / f(c[j]) - 1) for j in i]; m = sum(v) / len(v); sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))
                res.append(f"{m:+6.2f}% ±{(2.45 if len(v) == 7 else 2.57 if len(v) == 6 else 2.05) * sd / math.sqrt(len(v)):4.2f}")
            print(f"  {s} streams {str(k or 'all'):10} per stream {res[0]}   total {res[1]}   n={len(i)}")
