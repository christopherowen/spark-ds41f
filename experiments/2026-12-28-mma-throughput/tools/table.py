"""usage: table.py CHECK.json CHANGED_TP1.txt CHANGED_TP4.txt DIR...   Every timed kernel configuration as a markdown table.

DIRs hold results of mma_pairs.py; "engine" in a DIR's name marks launches of real steps, the rest are kernel tests. A row takes all timed
shapes of a configuration: the times are those of the shape that takes longest, the percentages the median over the shapes, the brackets the
lowest and highest block of any shape. Positive is faster with the directive."""
import collections, glob, json, statistics, sys

check = {row["config"]: row for row in json.load(open(sys.argv[1]))}
tp1, tp4 = (set(open(f).read().split()) for f in sys.argv[2:4])
rows = collections.defaultdict(lambda: {"times": collections.defaultdict(list), "compared": 0, "differs": 0, "plain": 0, "from": set(), "shapes": set()})
names = {}
for d in sys.argv[4:]:
    for path in glob.glob(f"{d}/**/pairs-*.json", recursive=True):
        for case in json.load(open(path))["cases"]:
            name, config, shape = case["json_key"]
            row, names[config] = rows[config], name
            row["compared"] += case.get("compared", 0)
            row["differs"] += case.get("differs", 0)
            row["plain"] += case.get("plain_differs", 0)
            for state, t in (case.get("time") or {}).items():
                row["times"][state].append(t)
                row["shapes"].add(json.dumps(shape))
                row["from"].add("steps" if "eager" in d else "tests")


def cells(times):
    if not times:
        return ["", "", ""]
    longest = max(times, key=lambda t: t["without_us"])
    low, high = min(t["spread_pct"][0] for t in times), max(t["spread_pct"][1] for t in times)
    return [f"{longest['without_us']:.2f}", f"{longest['with_us']:.2f}", f"{statistics.median(t['faster_pct'] for t in times):+.2f} [{low:+.1f}, {high:+.1f}]"]


timed = [c for c, row in rows.items() if row["times"]]
print("| Kernel | Config | Served on | Shapes | Warm without, us | with, us | Warm faster, % | Cold without, us | with, us | Cold faster, % | Registers | Output |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for config in sorted(timed, key=lambda c: (names[c], c)):
    row = rows[config]
    served = " ".join(s for s, on in (("one", config in tp1), ("four", config in tp4)) if on) or "tests only"
    (r0, s0), (r1, s1) = check.get(config, {}).get("registers_stack") or [[0, 0], [0, 0]]
    output = f"identical ({row['compared']})" if not row["differs"] else f"differs {row['differs']} of {row['compared']}, plain build from itself {row['plain']}"
    print("| " + " | ".join([f"`{names[config]}`", config, served, f"{len(row['shapes'])} {'+'.join(sorted(row['from']))}", *cells(row["times"]["warm"]), *cells(row["times"]["cold"]),
                             f"{r0} to {r1}" + (f", stack {s0} to {s1}" if s0 != s1 else ""), output]) + " |")
print(f"\n{len(timed)} configurations timed: {sum(c in tp1 for c in timed)} served on one Spark, {sum(c in tp4 for c in timed)} on four.")
