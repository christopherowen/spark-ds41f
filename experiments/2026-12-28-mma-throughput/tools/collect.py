"""usage: collect.py [--config] DIR...   Results of mma_pairs.py under DIRs: compared launches, differences and times, a line for each kernel.

--config prints a line for each timed launch shape instead."""
import collections, glob, json, statistics, sys

args = sys.argv[1:]
detail = "--config" in args
paths = [p for d in args if d != "--config" for p in glob.glob(f"{d}/**/pairs-*.json", recursive=True)]
kernels = collections.defaultdict(lambda: {"configs": set(), "changed": set(), "launches": 0, "compared": 0, "differs": 0, "plain_differs": 0, "warm": [], "cold": []})
notes = collections.Counter()
for path in paths:
    run = json.load(open(path))
    for config, c in run["configs"].items():
        k = kernels[c["name"]]
        k["configs"].add(config)
        if "skip" not in c:
            k["changed"].add(config)
        elif c["skip"] != "same machine code":
            notes[f'{c["name"]}: {c["skip"][:120]}'] += 1
    for case in run["cases"]:
        name, config, shapes = case["json_key"]
        k = kernels[name]
        for field in ("launches", "compared", "differs", "plain_differs"):
            k[field] += case.get(field, 0)
        if case.get("differs"):
            notes[f"DIFFERS {name} {config} {json.dumps(shapes)[:160]} plain build {case['plain_differs']} of {case['differs']}"] += 1
        if case.get("note"):
            notes[f"{name}: {case['note'][:60]}"] += 1
        for state, t in (case.get("time") or {}).items():
            k[state].append(t["faster_pct"])
            if detail:
                print(f"{name[:44]:44s} {config} {state} {t['without_us']:9.2f} {t['with_us']:9.2f} us {t['faster_pct']:+6.2f}% [{t['spread_pct'][0]:+.2f} {t['spread_pct'][1]:+.2f}] {json.dumps(shapes)[:110]}")
if not detail:
    print(f"{'kernel':46s} configs changed launches compared differs(plain)  warm%  cold%  shapes")
    for name, k in sorted(kernels.items(), key=lambda x: -len(x[1]["changed"])):
        if k["changed"]:
            mid = [f"{statistics.median(k[s]):+6.2f}" if k[s] else "      " for s in ("warm", "cold")]
            print(f"{name[:46]:46s} {len(k['configs']):7d} {len(k['changed']):7d} {k['launches']:8d} {k['compared']:8d} {k['differs']:7d}({k['plain_differs']}) {mid[0]} {mid[1]} {len(k['warm']):5d}")
for note, n in notes.most_common():
    print(n, note)
