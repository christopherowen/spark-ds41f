"""The timings of runs/pairs.json as lines, one for each case of the kernel tests and setting.   table.py [FILE]   Positive is faster than the plain build; control is the plain build against itself."""
import json
import pathlib
import sys

data = json.load(open(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).parent / "runs/pairs.json"))
one = lambda t: f"{t['faster_pct']:+6.1f} [{t['spread_pct'][0]:+.1f}, {t['spread_pct'][1]:+.1f}] of {t['base_us']:.1f} us"
lines, differing = [], 0
for case in data["cases"]:
    kernel, config, shapes = case["case"]
    differing += sum(case["differs"].values()) + case["plain_differs"]
    flat = shapes[0] if isinstance(shapes[0], list) else shapes  # the first argument: rows first, but Sparks first where the parts of several Sparks come in
    rows = flat[-2] if kernel != "mhc_finalize_prefill_kernel" else flat[0]
    for setting, t in case.get("time", {}).items():
        lines.append((kernel, setting, rows, data["configs"][config]["call"].split("(", 1)[1][:60], f"cold {one(t['cold'])}  warm {one(t['warm'])}  control {t['control']['cold']['faster_pct']:+.1f} / {t['control']['warm']['faster_pct']:+.1f}"))
for kernel, setting, rows, call, text in sorted(lines, key=lambda l: (l[0], l[1], l[2], l[3])):
    print(f"{kernel:34s} {setting:12s} {rows:6d} rows  {call:62s} {text}")
print(f"{len(data['cases'])} cases, {differing} with other bytes")
