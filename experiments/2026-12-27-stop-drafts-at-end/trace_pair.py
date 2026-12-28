"""Two traces of answers.py, answer by answer: the last step and the step after the end, one stream.

usage: trace_pair.py BEFORE-steps.jsonl[.gz] AFTER-steps.jsonl[.gz]
"""
import gzip, json, math, statistics as st, sys


def ends(path):
    steps = [json.loads(l) for l in (gzip.open(path, "rt") if path.endswith(".gz") else open(path))]
    done, order, out = set(), [], {}
    for k in range(1, len(steps)):
        (start, end, _, _, read, reqs), prev = steps[k], steps[k - 1]
        cost = ((end - max(start, prev[1])) * 1e3, (read - prev[4]) / 2**20)
        for rid, ids, flags, sampled, conf in reqs:
            if flags is None:
                continue
            if rid in done:
                out[rid]["after"] = (flags.count("."), *cost)
            elif 1 in sampled:
                done.add(rid)
                order.append(rid)
                out[rid] = {"last": (flags.count("."), *cost), "alone": len(reqs) == 1, "tokens": sampled[: sampled.index(1) + 1]}
    return [out[r] for r in order]


a, b = map(ends, sys.argv[1:3])
print("answers", len(a), len(b))
pairs = [(x, y) for x, y in zip(a, b) if x["alone"] and y["alone"] and "after" in x and "after" in y]
print("one stream, paired:", len(pairs), "| same tokens in the last step, up to the end token:", sum(x["tokens"] == y["tokens"] for x, y in pairs))
for part in ("last", "after"):
    for i, unit in enumerate(("live rows", "ms", "MiB")):
        d = [y[part][i] - x[part][i] for x, y in pairs]
        half = 2.01 * st.stdev(d) / math.sqrt(len(d))
        print(f"{part:5} step, {unit:9}: {st.mean(x[part][i] for x, _ in pairs):8.1f} -> {st.mean(y[part][i] for _, y in pairs):8.1f} | {st.mean(d):+8.1f} ± {half:.1f}, median {st.median(d):+.1f}, lower in {sum(v < 0 for v in d)}/{len(d)}")
