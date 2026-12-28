"""usage: timing.py RUNS_DIR NAME...    The pool's own timing lines of several boots, averaged over decode steps 257 to 2,048 (one request at a time)."""
import re, sys
from pathlib import Path

names = sys.argv[2:]
rows = {}
for n in names:
    windows = []
    log = Path(sys.argv[1]) / n / "pool-timing.txt"  # these lines of engine.log
    for line in open(log if log.exists() else log.with_name("engine.log"), errors="replace"):
        if "w13_wait=" not in line:
            continue
        v = {}
        steps = int(re.search(r"steps=(\d+)", line)[1])
        for k in ("sync", "host_route_evict", "w13_wait", "bg_busy", "bg_idle", "w2_wait", "misses", "MiB", "bg_MiB"):
            v[k] = float(re.search(rf"\b{k}=([\d.]+)", line)[1])
        v["guesses in time"], v["guesses sent"] = map(float, re.search(r"la_hits=([\d.]+)/([\d.]+)", line).groups())
        v["promoted"] = int(re.search(r"prom=(\d+)", line)[1]) / 256
        v["dropped unread"], v["dropped partly read"] = (int(x) / 256 for x in re.search(r"cancel=(\d+)/(\d+)", line).groups())
        v["CPU's sum, ms"] = v["sync"] + v["host_route_evict"] + v["w13_wait"] + v["w2_wait"]
        windows.append((steps, v))
    use = [v for steps, v in windows if 256 < steps <= 2048]
    for k in use[0]:
        rows.setdefault(k, {})[n] = sum(v[k] for v in use) / len(use)
print(" " * 22, *(f"{n:>9}" for n in names))
for k, r in rows.items():
    print(f"{k:22}", *(f"{r[n]:9.2f}" for n in names))
