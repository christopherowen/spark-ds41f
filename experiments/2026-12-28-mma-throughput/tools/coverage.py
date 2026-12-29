"""Served kernels the directive changes that no run has timed: coverage.py SERVED.json... -- RUN...   (RUN: result directories or .gz files)"""
import collections, glob, gzip, json, sys

split = sys.argv.index("--")
served, shapes = {}, collections.defaultdict(set)
for path in sys.argv[1:split]:
    for row in json.load((gzip.open if path.endswith(".gz") else open)(path)):
        if row["changed"]:
            served[row["config"]] = row
            shapes[row["config"]].add("tp1" if "tp1" in path else "tp4")
timed, compared = collections.Counter(), collections.Counter()
for run in sys.argv[split + 1:]:
    for path in [run] if run.endswith(".gz") else glob.glob(f"{run}/**/pairs-*.json*", recursive=True) + glob.glob(f"{run}/*.json.gz"):
        found = json.load((gzip.open if path.endswith(".gz") else open)(path))
        for case in found["cases"] if isinstance(found, dict) else ():  # a list: a compile check
            timed[case["json_key"][1]] += bool(case.get("time"))
            compared[case["json_key"][1]] += case.get("compared", 0)
missing = [r for c, r in served.items() if not timed[c]]
print(len(served), "served and changed;", len(served) - len(missing), "timed;", sum(1 for r in missing if compared[r["config"]]), "of the rest compared only")
for row in sorted(missing, key=lambda r: (r["name"], r["call"])):
    print("+".join(sorted(shapes[row["config"]])), row["config"], "compared" if compared[row["config"]] else "nothing ", row["name"], row["call"][:170])
