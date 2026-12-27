"""What each step verified after an end token, from runs/trace.patch's steps.jsonl.

usage: trace_report.py steps.jsonl [END_ID]
A line is [start, end, rows, padded rows, bytes read so far, requests]; a request is
[id, input ids, "." for a live and "x" for a dead row, sampled tokens, confidences].
"""
import json, statistics as st, sys

END = int(sys.argv[2]) if len(sys.argv) > 2 else 1
steps = [json.loads(l) for l in open(sys.argv[1])]
done, final, refused, after, fit = set(), [], [], [], []
for k, (start, end, rows, padded, read, reqs) in enumerate(steps):
    prev = steps[k - 1] if k else None
    took = end - (max(start, prev[1]) if prev else start)
    mib = (read - prev[4]) / 2**20 if prev else 0
    plain = all(r[2] is not None and r[4] is not None for r in reqs)
    live = sum(r[2].count(".") for r in reqs) if plain else None
    if plain and len(reqs) == 1 and reqs[0][0] not in done:
        fit.append((live, took * 1e3, mib))
    for rid, ids, flags, sampled, conf in reqs:
        if flags is None:
            continue
        rec = dict(step=k, req=rid[-8:], streams=len(reqs), live=flags.count("."), rows=len(ids), ms=round(took * 1e3, 1), mib=round(mib))
        if rid in done:
            after.append(rec)
            continue
        drafts = ids[1:] if conf is not None else []
        at = drafts.index(END) if END in drafts else None
        if at is not None:
            rec.update(at=at + 1, drafted=len([d for d in drafts if d >= 0]), wasted_live=flags[at + 1:].count("."),
                       wasted_rows=len(flags) - at - 1, end_conf=conf[at], after=conf[at + 1:])
        if END in sampled:
            rec.update(end_from="draft" if sampled.index(END) < len(sampled) - 1 else "last", got=len(sampled))
            final.append(rec)
            done.add(rid)
        elif at is not None:
            refused.append(rec)


def line(xs):
    return f"n {len(xs)}, mean {st.mean(xs):.2f}, median {st.median(xs):.2f}, max {max(xs)}" if xs else "none"


def slope(pairs):
    mx, my = st.mean(p[0] for p in pairs), st.mean(p[1] for p in pairs)
    b = sum((x - mx) * (y - my) for x, y in pairs) / max(1e-9, sum((x - mx) ** 2 for x, _ in pairs))
    return f"{my - b * mx:.1f} + {b:.1f} per live row"


for streams in (1, None):
    pick = lambda recs: [r for r in recs if (r["streams"] == 1) == (streams == 1)]
    f, r, a = pick(final), pick(refused), pick(after)
    print("\n==", "one stream" if streams == 1 else "several streams")
    print("answers that ended:", len(f), "| end token was drafted:", sum("at" in x for x in f), "| came out of a draft row:", sum(x["end_from"] == "draft" for x in f))
    print("live rows from the end token on, last step:", line([x.get("wasted_live", 0) for x in f]))
    print("rows from the end token on, dead ones too: ", line([x.get("wasted_rows", 0) for x in f]))
    print("steps with a drafted end token that was refused:", len(r), "| live rows from it on:", line([x["wasted_live"] for x in r]))
    print("steps after the end:", len(a), "| live rows:", line([x["live"] for x in a]), "| ms:", line([x["ms"] for x in a]), "| MiB:", line([x["mib"] for x in a]))
if fit:
    print("\none-stream decode steps:", len(fit), "ms:", slope([(x, t) for x, t, _ in fit]), "| MiB:", slope([(x, m) for x, _, m in fit]))
if "-v" in sys.argv:
    for name, recs in (("final", final), ("refused", refused), ("after", after)):
        for rec in recs:
            print(name, json.dumps(rec))
