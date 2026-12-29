"""The README's table of long prompts' strips: long_table.py RUN...   (pairs files; a run's name is its file's). Cold; one row a run and size."""
import collections
import gzip
import json
import os
import re
import statistics
import sys

ROWS = {85632: 8192, 134784: 16384, 233088: 32768}  # tile rows of tools/test_expert_shapes.py's prompts
found = collections.defaultdict(lambda: collections.defaultdict(list))
for path in sys.argv[1:]:
    data = json.load(gzip.open(path) if path.endswith(".gz") else open(path))
    run = os.path.basename(path).split("--")[0] if path.endswith(".gz") else path.split("/")[-3]
    for case in data["cases"]:
        _, config, shapes = case["json_key"]
        made = re.match(r"_grouped_fp8_fp4_gemm\(5120, (\d+), .*strip_N=\d", data["configs"][config].get("call", ""))
        if case.get("time") and made:
            found[{"576": "four", "768": "three", "1152": "two", "2304": "one"}[made[1]], run][ROWS[shapes[0][0]]].append(case["time"]["cold"])
print("| Sparks | Run | Rows | Launches | Without, us | Faster, %: mean (lowest to highest launch) | Lowest block, % |\n| --- | --- | --- | --- | --- | --- | --- |")
for (sparks, run), sizes in sorted(found.items(), key=lambda x: (["four", "three", "two", "one"].index(x[0][0]), x[0][1])):
    for rows, times in sorted(sizes.items()):
        gains = [t["faster_pct"] for t in times]
        note = ", against itself" if "null" in run else ""
        print(f"| {sparks} | {run}{note} | {rows:,} | {len(times)} | {statistics.fmean(t['without_us'] for t in times):,.0f} | "
              f"{statistics.fmean(gains):+.2f} ({min(gains):+.2f} to {max(gains):+.2f}) | {min(t['spread_pct'][0] for t in times):+.2f} |")
