"""projections.py RUN...   Every projection tile of repeated sweeps (files of runs/second/) as a markdown table, best first; run in the experiment folder.

Times are those of the slowest row count. A gain is the mean over all row counts and runs, the brackets the lowest and highest block of any."""
import collections, gzip, json, re, statistics, sys

verdicts = {line.split()[1]: line.split()[0] for line in open("runs/projections-verdict.txt") if line.split()[0] in ("yes", "mixed", "no")}
runs, about = collections.defaultdict(lambda: collections.defaultdict(list)), {}
launches = collections.Counter()
for path in sys.argv[1:]:
    found = json.load(gzip.open(path))
    for case in found["cases"]:
        if not case.get("time"):
            continue
        name, config, _ = case["json_key"]
        about[config] = found["configs"][config]["call"]
        launches[config] += case["compared"]
        launches[config, "different"] += case["differs"]
        for state, t in case["time"].items():
            runs[config][state].append(t)


def tile(call):
    maker, args = re.match(r"(\w+)\((.*)\)$", call).groups()
    size = ", ".join(a for a in args.split(", ") if "=" not in a)
    keep = dict(a.split("=") for a in args.split(", ") if "=" in a)
    extra = "" if keep.get("evict_first") != "False" else ", keeps weights"
    return f"`{maker}` {size}", keep.get("block_M", "default") + " rows" + extra


print("| Kernel | Tile | Config | Warm without, us | with, us | Warm faster, % | Cold without, us | with, us | Cold faster, % | Compared | Verdict |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
served = lambda c: "cold" if "prefill" in about[c] or "_mxfp8_grouped_cast(" in about[c] else "warm"
mean = lambda c, state: statistics.fmean(t["faster_pct"] for t in runs[c][state])
for config in sorted(runs, key=lambda c: ("yes mixed no".split().index(verdicts[c]), -mean(c, served(c)))):
    cells = []
    for state in ("warm", "cold"):
        ts = runs[config][state]
        longest = max(ts, key=lambda t: t["without_us"])
        cells += [f"{longest['without_us']:.2f}", f"{longest['with_us']:.2f}", f"{mean(config, state):+.2f} [{min(t['spread_pct'][0] for t in ts):+.1f}, {max(t['spread_pct'][1] for t in ts):+.1f}]"]
    print("| " + " | ".join([*tile(about[config]), config, *cells, f"{launches[config]}, {launches[config, 'different']} different", verdicts[config]]) + " |")
