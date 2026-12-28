"""Which configurations gain, from repeated sweeps: verdict.py NULL RUN RUN...  (each a result directory or a file of runs/second/)

The control (a build timed against itself) gives the noise: the 90th percentile of what it reads as a gain or loss. A row count's gain is the
mean over the runs that timed it. Verdicts, on the state the kernel is served in (prefill kernels cold, the rest warm):
  yes    a row count gains more than the noise in every run, none loses more than the noise, the mean over all timings is above zero with
         its 95% interval, and in the other state the mean over the row counts is not below the noise
  mixed  some row counts gain more than the noise and some lose more than it
  no     anything else
"rule" marks what also meets the rule written before any timing: at least 1% over the row counts, the whole spread above zero wherever a
row count is not level, and no loss at all in the other state's median.
"""
import glob, gzip, json, statistics, sys


def load(folder):
    for path in [folder] if folder.endswith(".gz") else glob.glob(f"{folder}/**/pairs-*.json", recursive=True):
        found = json.load((gzip.open if path.endswith(".gz") else open)(path))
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
    every = [time[served]["faster_pct"] for runs in counts.values() for time in runs.values()]
    low = statistics.fmean(every) - 2 * statistics.stdev(every) / len(every) ** 0.5
    slower = [c for c, v in mean[served].items() if v < -noise[served]]
    gains = [c for c, runs in counts.items() if len(runs) > 1 and all(t[served]["faster_pct"] > noise[served] for t in runs.values())]
    rest = statistics.fmean(mean[other].values())
    verdict = "mixed" if slower and gains else "yes" if gains and low > 0 and rest >= -noise[other] else "no"
    spread = all(t[served]["spread_pct"][0] > 0 for runs in counts.values() for t in runs.values() if abs(t[served]["faster_pct"]) > noise[served])
    rule = verdict == "yes" and statistics.fmean(every) >= 1 and spread and statistics.median(mean[other].values()) >= 0
    lines.append((verdict, -statistics.fmean(every), config, served, statistics.fmean(every), low, rule, mean, slower, rest, call))
for verdict, _, config, served, gain, low, rule, mean, slower, rest, call in sorted(lines, key=lambda x: ("yes mixed no".split().index(x[0]), x[1])):
    print(f"{verdict:5} {config} {served} {gain:+.2f}% (from {low:+.2f}) {'rule' if rule else '    '} {call}")
    if verdict != "no":
        print("      ", served, " ".join(f"{c}:{v:+.1f}" for c, v in sorted(mean[served].items())), "| slower at", slower or "none", f"| other state {rest:+.2f}")
