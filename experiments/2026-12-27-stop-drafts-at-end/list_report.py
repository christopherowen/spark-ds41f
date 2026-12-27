"""The boots where ab.py ran its whole list under one arm at a time: each prompt's mean against its mean
under arm 0 in the same boot, averaged over the boots; the ± is over prompts (95%, Student's t). The same
prompt run again is not a new sample, so it adds none.

usage: list_report.py [--skip-first] OUT.json...     (--skip-first: without the first pass after each boot)"""
import gzip, json, math, statistics as st, sys
from collections import defaultdict

T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 8: 2.31, 10: 2.23, 11: 2.20, 15: 2.13, 20: 2.09, 30: 2.04, 42: 2.02}


def spread(xs):
    if len(xs) < 2:
        return f"{xs[0]:+.3f}"
    t = T95[max(k for k in T95 if k <= len(xs) - 1)]
    return f"{st.mean(xs):+.3f} ± {t * st.stdev(xs) / math.sqrt(len(xs)):.3f}, median {st.median(xs):+.3f}, lower in {sum(x < 0 for x in xs)}/{len(xs)}"


args = sys.argv[1:]
skip = "--skip-first" in args
paths = [a for a in args if a != "--skip-first"]
span = lambda r, i, a, b: r["requests"][i][b] - r["requests"][i][a]
one = {"answer ended": lambda r: span(r, 0, "sent", "ended"), "read, GB": lambda r: r["disk_gb"]}
two = {
    "first answer ended": lambda r: span(r, 0, "sent", "ended"),
    "next first token": lambda r: span(r, 1, "sent", "first"),
    "next answer ended": lambda r: span(r, 1, "sent", "ended"),
    "both answers": lambda r: span(r, 0, "sent", "ended") + span(r, 1, "sent", "ended"),
    "read, GB": lambda r: r["disk_gb"],
}
four = {"all four ended": lambda r: r["wall"], "read, GB": lambda r: r["disk_gb"]}
groups = {
    "single answers": (("short", "medium", "tools", "think", "long"), one),
    "short": (("short",), one), "medium": (("medium",), one), "tools": (("tools",), one), "think": (("think",), one),
    "two turns, at once and 1 s later": (("turns", "turns-later"), two),
    "turns": (("turns",), two), "turns-later": (("turns-later",), two),
    "four at once": (("c4-short", "c4-medium"), four),
}
rows = []
for boot, path in enumerate(paths):
    for r in json.load(gzip.open(path, "rt") if path.endswith(".gz") else open(path)):
        if r["measured"] and not (skip and r["position"] == 0):
            rows.append((boot, r))
for title, (names, measures) in groups.items():
    cells = defaultdict(list)
    for boot, r in rows:
        if r["name"] in names:
            cells[boot, r["name"], r["key"], r["arm"]].append(r)
    if not cells:
        continue
    print(f"\n{title}")
    for what, f in measures.items():
        zero = [st.mean(map(f, v)) for (b, n, k, a), v in cells.items() if a == 0]
        print(f"  {what}: arm 0 {st.mean(zero):.3f}")
        for arm in sorted({a for *_, a in cells} - {0}):
            by_prompt, by_boot = defaultdict(list), defaultdict(list)
            for (b, n, k, a), v in cells.items():
                if a == arm and (b, n, k, 0) in cells:
                    d = st.mean(map(f, v)) - st.mean(map(f, cells[b, n, k, 0]))
                    by_prompt[n, k].append(d)
                    by_boot[b].append(d)
            if by_prompt:
                print(f"    arm {arm}: {spread([st.mean(v) for v in by_prompt.values()])} | boots {', '.join(f'{st.mean(v):+.3f}' for v in by_boot.values())}")
