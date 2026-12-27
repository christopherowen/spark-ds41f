#!/usr/bin/env python3
"""Tables from probe.py's outputs: report.py runs/*.jsonl"""
import collections, json, statistics, sys

rows = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
by = lambda k: [r for r in rows if r["kind"] == k]

sw = by("sweep")
if sw:
    print("sweep: flat positions by distance from BOS (last flat, first sharp after it, flat past 130)")
    g = collections.defaultdict(dict)
    for r in sw:
        g[r["filler"], r["prefix"]][r["distance"]] = r
    for k in sorted(g):
        d = g[k]; flat = sorted(x for x in d if d[x]["flat"])
        last = flat[-1] if flat else None
        nxt = min((x for x in d if last is not None and x > last), default=None)
        print(f"  {k[0]:10} {k[1]:8} tested {len(d):3} flat {len(flat):3} last flat {last} next sharp {nxt} "
              f"past 130: {[x for x in flat if x > 130]}")
sc = by("scan")
if sc:
    print("scan: positions whose prediction is the BOS-only prior")
    for name, sel in (("ordinary text", lambda r: not r["doc"].startswith("rep:")), ("repeated text", lambda r: r["doc"].startswith("rep:"))):
        s = [r for r in sc if sel(r)]
        near = sum(min(r["tokens"] - 2, 127) for r in s); far = sum(max(0, r["tokens"] - 2 - 127) for r in s)
        fl = [(d, r["doc"]) for r in s for d, _, _ in r["flat"]]
        a = [x for x in fl if x[0] <= 129]; b = [x for x in fl if x[0] > 129]
        print(f"  {name}: {len(s)} texts; distance <=129: {len(a)} flat of {near}; past 129: {len(b)} flat of {far}")
        c = collections.Counter(x[1] for x in b)
        for doc, n in c.most_common(8):
            ds = sorted(x[0] for x in b if x[1] == doc)
            print(f"     {doc}: {n} past 129, distances {ds[:6]} ... {ds[-3:]}")
lv = by("live")
if lv:
    print("live: replies by system prompt length; sink events reported in usage")
    g = collections.defaultdict(list)
    for r in lv:
        g[r["system"]].append(r)
    for s in sorted(g):
        n = len(g[s]); sunk = [r for r in g[s] if r["sink"] and any(v for v in r["sink"].values() if isinstance(v, (int, float)))]
        print(f"  system {s:5}: replies {n}, prompt {min(r['prompt_tokens'] for r in g[s])}-{max(r['prompt_tokens'] for r in g[s])} "
              f"tokens, with a sink event {len(sunk)}, reply tokens {sum(r['completion_tokens'] for r in g[s])}")
tt = by("ttft")
if tt:
    print("ttft ms, median: max_tokens 1 (sent at once) and 32 (held one step)")
    g = collections.defaultdict(list)
    for r in tt:
        g[r["size"], r["warm"], r["max_tokens"]].append(r["ms"])
    for size, warm in sorted({(k[0], k[1]) for k in g}):
        a, b = g[size, warm, 1], g[size, warm, 32]
        print(f"  prompt ~{size} {'repeat' if warm else 'new   '}: {statistics.median(a):.1f} vs {statistics.median(b):.1f}, "
              f"hold {statistics.median(b) - statistics.median(a):+.1f} (n {len(a)}/{len(b)})")
