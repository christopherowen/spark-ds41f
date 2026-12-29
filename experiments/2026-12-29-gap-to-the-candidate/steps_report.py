"""usage: steps_report.py FOLDER_A FOLDER_B copy|prose [ROWS]   The same decode steps of two builds, from steps.json and steps-NAME.tsv.gz: ms a step of every kernel, its launches, the GPU's idle time and the drive's bytes.
Every moment counts once, for the kernel that started first; idle time is listed under the kernel that ended the wait. So kernels plus idle time are the whole step, and the differences add up."""
import collections, gzip, json, re, sys
A, B, kind = sys.argv[1:4]; rows = int(sys.argv[4]) if len(sys.argv) > 4 else 30
short = lambda n: re.sub(r"_kernel(_kernel)?(_\d+)?$", "", re.sub(r"\(.*|<.*", "", re.sub(r"^void ", "", n)))[:60]


def load(d):
    s = json.load(open(f"{d}/steps.json"))[kind]; a, b = s["window"]; (x, dx), (y, dy) = s["pieces"][a - 1], s["pieces"][b - 1]; n = b - a
    K = sorted((float(r[1]), float(r[2]) / 1e6, short(r[-1])) for r in (l.rstrip("\n").split("\t") for l in gzip.open(f"{d}/steps-{kind}.tsv.gz", "rt")) if r[0] == "kernel")
    busy, idle, count, reach = collections.Counter(), collections.Counter(), collections.Counter(), x
    for t, dur, name in K:
        if t + dur <= x or t >= y: continue
        end = min(t + dur, y); t = max(t, x)
        if t > reach: idle[name] += t - reach
        busy[name] += max(0, end - max(t, reach)); reach = max(reach, end); count[name] += 1
    idle["(end of the window)"] += max(0, y - reach); ms = 1000 / n
    if not s["on"] or s["on"] > x: print(f"{d}: the trace started too late, these figures are not whole")
    return dict(sha=s["sha"], step=ms * (y - x), mb=(dy - dx) / 1e6 / n, busy={k: v * ms for k, v in busy.items()}, idle={k: v * ms for k, v in idle.items()}, count={k: v / n for k, v in count.items()}, n=n)


a, b = load(A), load(B); an, bn = (d.rstrip("/").split("/")[-1] for d in (A, B)); sum_ = lambda c: sum(c.values())
print(f"{kind}, {a['n']} steps, answers {a['sha']} and {b['sha']}\n\n| ms a step | {an} | {bn} | difference |\n|---|---:|---:|---:|")
for name, x, y in (("step", a["step"], b["step"]), ("a kernel runs", sum_(a["busy"]), sum_(b["busy"])), ("no kernel runs", sum_(a["idle"]), sum_(b["idle"])), ("MB read a step", a["mb"], b["mb"])): print(f"| {name} | {x:.1f} | {y:.1f} | {y - x:+.1f} |")
for title, key in (("kernel", "busy"), ("idle before", "idle")):
    names = sorted(set(a[key]) | set(b[key]), key=lambda k: -abs(b[key].get(k, 0) - a[key].get(k, 0)))
    print(f"\n| {title} | launches a step | {an}, ms a step | {bn}, ms a step | difference | sum so far |\n|---|---:|---:|---:|---:|---:|"); so_far = 0
    for k in names[:rows]:
        x, y = a[key].get(k, 0), b[key].get(k, 0); so_far += y - x
        print(f"| `{k}` | {a['count'].get(k, 0):.1f} / {b['count'].get(k, 0):.1f} | {x:.2f} | {y:.2f} | {y - x:+.2f} | {so_far:+.2f} |")
