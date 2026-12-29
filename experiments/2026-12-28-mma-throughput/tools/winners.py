"""usage: winners.py DIR...   Configurations that could pass the rule: in one state (warm or cold) at least one shape with its whole spread above
zero, the median over the shapes at least 1%, and no shape's whole spread below zero. Each run and shape is printed for the decision by hand."""
import collections, glob, json, statistics, sys

runs = collections.defaultdict(list)
for d in sys.argv[1:]:
    for path in glob.glob(f"{d}/**/pairs-*.json", recursive=True):
        for case in json.load(open(path))["cases"]:
            for state, t in (case.get("time") or {}).items():
                runs[case["json_key"][0], case["json_key"][1], state].append((t, case["json_key"][2], case["launches"], d.rstrip("/").split("/")[-1]))
for (name, config, state), rows in sorted(runs.items()):
    lows, highs = [t["spread_pct"][0] for t, *_ in rows], [t["spread_pct"][1] for t, *_ in rows]
    if max(lows) > 0 and min(highs) >= 0 and statistics.median(t["faster_pct"] for t, *_ in rows) >= 1:
        print(f"{name} {config} {state}")
        for t, shape, launches, where in rows:
            print(f"    {t['without_us']:9.2f} -> {t['with_us']:9.2f} us {t['faster_pct']:+6.2f}% [{t['spread_pct'][0]:+.2f} {t['spread_pct'][1]:+.2f}] {where} {json.dumps(shape)[:80]}")
