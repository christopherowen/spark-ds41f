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
ed = by("edge")
if ed:
    print("edge: flat positions by distance from BOS")
    g = collections.defaultdict(dict)
    for r in ed:
        g[r["tail"], r["word"], r["lead"]][r["distance"]] = r
    bands = ((0, 128), (129, 384), (385, 1024), (1025, 4200))
    for k in sorted(g):
        d = g[k]; flat = sorted(x for x in d if d[x]["flat"])
        cells = []
        for lo, hi in bands:
            at = [x for x in d if lo <= x <= hi]
            cells.append(f"{lo}-{hi}: {sum(d[x]['flat'] for x in at)}/{len(at)}")
        print(f"  {k[0]:5} {k[1]:14} {k[2]:5} before BOS | {'  '.join(cells)} | furthest flat {flat[-1] if flat else None}")
an = by("answer")
if an:
    ev = [r for r in an if any((r["sink"] or {}).values())]
    print(f"answer: {len(an)} replies at flat points past 128, sink event in {len(ev)}, "
          f"exact {sum(r['text'].strip() == '{' + chr(34) + 'ok' + chr(34) + ':true}' for r in an)}; "
          f"flat with a space for the BOS {sum(r['space_flat'] for r in an)}")
sh = by("short")
if sh:
    norm = lambda t: t.replace(" ", "").replace("\n", "").replace("```json", "").replace("```", "")
    ok = lambda r: norm(r["want"]) in norm(r["text"])
    ev = [r for r in sh if any(r["sink"].values())]
    print(f"short: {len(sh)} exact-copy requests, sink event in {len(ev)} ({sum(ok(r) for r in ev)} right); "
          f"no event in {len(sh) - len(ev)} ({sum(ok(r) for r in sh if r not in ev)} right)")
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
