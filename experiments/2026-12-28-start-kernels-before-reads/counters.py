"""counters.py RUNS_DIR BOOT...: what the engine logs about its experts every 256 steps, side by side."""
import re, sys
from pathlib import Path
KEYS = ("sync", "host_route_evict", "w13_wait", "w2_wait", "misses")
def lines(path):
    for text in Path(path).read_text().splitlines():
        if "[expert_pool_timing]" in text:
            yield [int(re.search(r"steps=(\d+)", text)[1])] + [float(re.search(rf" {k}=([\d.]+)", text)[1]) for k in KEYS]
boots = {b: list(lines(Path(sys.argv[1], b, "engine.log"))) for b in sys.argv[2:]}
for i, key in enumerate(KEYS, 1):
    print(key + (" a step" if key == "misses" else ", ms a step"))
    for b, rows in boots.items():
        print(f"  {b:<9}", *(f"{r[i]:7.2f}" for r in rows))
