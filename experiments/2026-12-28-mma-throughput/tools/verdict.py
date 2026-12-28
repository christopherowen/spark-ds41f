"""Which configurations gain, from repeated sweeps: verdict.py NULL_DIR RUN_DIR RUN_DIR...

A row count's gain is the mean over the runs that timed it. The control (a build timed against itself) gives the noise: the 90th percentile
of what it reads as a gain or loss. Verdicts, on the state the kernel is served in (prefill kernels cold, the rest warm):
  yes    every run's mean over the row counts is above the noise, and no row count is slower than the noise, in either state
  small  the same, but above zero instead of above the noise, with the 95% interval over all timings above zero
  mixed  faster at some row counts and slower than the noise at others
  no     anything else
"rule" marks what also meets the rule written before any timing: at least 1% over the row counts, and the whole spread above zero in them.
"""
import glob, json, statistics, sys


def load(folder):
    for path in glob.glob(f"{folder}/**/pairs-*.json", recursive=True):
        found = json.load(open(path))
        for case in found["cases"]:
            if case.get("time"):
                name, config, shape = case["json_key"]
                output = shape[-2] if "cast" in name else shape[-1]
                yield config, name, output[-2], case["time"], found["configs"][config], case


null = [case[3] for case in load(sys.argv[1])]
noise = {}
for state in ("warm", "cold"):
    size = sorted(abs(t[state]["faster_pct"]) for t in null)
    noise[state] = size[int(0.9 * (len(size) - 1))]
print("noise, percent:", noise, "from", len(null), "cases")
rows, about, compared = {}, {}, [0, 0]
for run, folder in enumerate(sys.argv[2:]):
    for config, name, count, time, made, case in load(folder):
        rows.setdefault(config, {}).setdefault(count, {})[run] = time
        about[config] = name, made
        compared[0] += case["compared"]
        compared[1] += case["differs"]
print("launches compared:", compared[0], "different:", compared[1])
lines = []
for config, counts in rows.items():
    name, made = about[config]
    call = made["call"]
    served = "cold" if "prefill" in call or "_mxfp8_grouped_cast(" in call else "warm"
    other = "warm" if served == "cold" else "cold"
    mean = {state: {c: statistics.fmean(t[state]["faster_pct"] for t in runs.values()) for c, runs in counts.items()} for state in noise}
    by_run = {}
    for runs in counts.values():
        for run, t in runs.items():
            by_run.setdefault(run, []).append(t[served]["faster_pct"])
    every = [v for values in by_run.values() for v in values]
    low = statistics.fmean(every) - 2 * statistics.stdev(every) / len(every) ** 0.5
    slower = {state: [c for c, v in mean[state].items() if v < -noise[state]] for state in noise}
    means = [statistics.fmean(v) for v in by_run.values()]
    if slower["warm"] or slower["cold"]:
        verdict = "mixed" if max(mean[served].values()) > noise[served] else "no"
    else:
        verdict = "yes" if min(means) > noise[served] else "small" if min(means) > 0 and low > 0 else "no"
    spread = all(t[served]["spread_pct"][0] > 0 for runs in counts.values() for t in runs.values() if abs(t[served]["faster_pct"]) > noise[served])
    rule = verdict != "mixed" and statistics.fmean(every) >= 1 and spread
    lines.append((verdict, -statistics.fmean(every), config, served, statistics.fmean(every), low, rule, mean, slower, call))
for verdict, _, config, served, gain, low, rule, mean, slower, call in sorted(lines, key=lambda x: ("yes small mixed no".split().index(x[0]), x[1])):
    print(f"{verdict:5} {config} {served} {gain:+.2f}% (from {low:+.2f}) {'rule' if rule else '    '} {call}")
    if verdict != "no":
        print("      ", served, " ".join(f"{c}:{v:+.1f}" for c, v in sorted(mean[served].items())), "| slower:", slower)
