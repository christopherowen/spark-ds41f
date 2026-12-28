"""verdict_cases.py [--table KERNEL] [--state warm|cold|auto] RUN...   verdict.py's rule for kernels whose launches are told apart by all argument shapes.

RUN: a result directory, a pairs file or a .gz of one; each argument is one run (several files of a run: join them with a comma). Noise: 0.25% (runs/second/null).
auto: a launch is judged cold (a prompt) if its token rows are 128 or more, else warm (a step). Rows: the first dimension of the smallest
argument whose last dimension is a hidden size, a route count or absent; good enough to sort by and to choose the state.
--table KERNEL: the README's table of the kernels whose name holds KERNEL."""
import collections, glob, gzip, json, re, statistics, sys

NOISE = 0.25
args = sys.argv[1:]
state_of, table = "auto", None
if args[0] == "--table":
    table, args = args[1], args[2:]
if args[0] == "--state":
    state_of, args = args[1], args[2:]


def load(run):
    for part in run.split(","):
        for path in [part] if part.endswith((".gz", ".json")) else glob.glob(f"{part}/**/pairs-*.json", recursive=True):
            found = json.load((gzip.open if path.endswith(".gz") else open)(path))
            for case in found["cases"]:
                yield found["configs"][case["json_key"][1]], case


def rows(shape, name):
    """Token rows of a launch: what most of its two- and three-dimensional arguments start with, of the plausible sizes."""
    if name == "sparse_mla_kernel":
        return shape[0][0]
    sizes = [s[0] for s in shape if isinstance(s, list) and len(s) >= 2 and s[-1] in (5120, 6, 3, 256)] or [s[0] for s in shape if isinstance(s, list) and s]
    sizes = [s for s in sizes if s != 384] or sizes
    return min(sizes)


gains, about, compared, differs = collections.defaultdict(lambda: collections.defaultdict(dict)), {}, collections.Counter(), collections.defaultdict(set)
times = collections.defaultdict(dict)
for number, run in enumerate(args):
    for made, case in load(run):
        name, config, shape = case["json_key"]
        about[config] = name, made.get("call", "")
        compared[config] += case["compared"]
        if case["differs"]:
            differs[config].add(f"{case['differs']} in {case.get('differs_in')}, plain from itself {case.get('plain_differs_in', case['plain_differs'])}")
        if case.get("time"):
            gains[config][json.dumps(shape)][number] = case["time"]
lines = []
for config, shapes in gains.items():
    judged, other, slower, better, every = [], [], [], [], []
    for shape, runs in shapes.items():
        count = rows(json.loads(shape), about[config][0])
        state = state_of if state_of != "auto" else "cold" if count >= 128 else "warm"
        values = [t[state]["faster_pct"] for t in runs.values()]
        mean = statistics.fmean(values)
        every += values
        other.append(statistics.fmean(t["cold" if state == "warm" else "warm"]["faster_pct"] for t in runs.values()))
        judged.append((count, state[0], statistics.fmean(t[state]["without_us"] for t in runs.values()), mean))
        slower += [count] if mean < -NOISE else []
        better += [count] if min(values) > NOISE else []
    low = statistics.fmean(every) - 2 * statistics.stdev(every) / len(every) ** 0.5 if len(every) > 1 else float("-inf")
    verdict = "mixed" if slower and better else "yes" if better and low > 0 and statistics.fmean(other) >= -NOISE else "no"
    weight = sum(us for _, _, us, _ in judged)
    lines.append((verdict, -statistics.fmean(every), config, statistics.fmean(every), low, sum(us * g for _, _, us, g in judged) / weight, sorted(judged), statistics.fmean(other), len(max(shapes.values(), key=len))))


def short(name, call):
    if name == "sparse_mla_kernel":
        heads, window, index, page, schedule, block, threads = re.match(r"\w+\((\d+), (\d+), (\d+), (\d+), '(\w+)', block_H=(\d+), threads=(\d+)", call).groups()
        return f"{heads} heads, window {window}, index {index}, page {page}, `{schedule}` {block} x {threads}" + (", compact" if "compact_smem=True" in call else "") + (", RoPE inside" if "q_rope=True" in call else "")
    return f"`{call.replace('dtype', '')}`" if len(call) < 90 else f"`{call[:90]}...`"


if table:
    print("| Kernel | Config | Rows | Without, us | Faster, % (lowest to highest row count) | Mean, % | Other state, % | Runs | Verdict |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for verdict, _, config, mean, low, weighted, judged, other, runs in sorted(lines, key=lambda x: ("yes mixed no".split().index(x[0]), x[1])):
        if table in about[config][0]:
            span = lambda values, form: form.format(values[0]) if len(values) == 1 else f"{form.format(values[0])} to {form.format(values[-1])}"
            print(f"| {short(*about[config])} | {config} | {span([j[0] for j in judged], '{}')} | {span(sorted(j[2] for j in judged), '{:.0f}')} | "
                  f"{' '.join(f'{j[3]:+.1f}' for j in judged)} | {mean:+.2f} | {other:+.2f} | {runs} | {verdict} |")
    sys.exit()
for verdict, _, config, mean, low, weighted, judged, other, runs in sorted(lines, key=lambda x: ("yes mixed no".split().index(x[0]), x[1])):
    name, call = about[config]
    print(f"{verdict:5} {config} {name} {mean:+.2f}% (from {low:+.2f}), by time {weighted:+.2f}%, other state {other:+.2f}, {runs} run(s), {compared[config]} compared{', DIFFERS ' + '; '.join(sorted(differs[config])) if differs[config] else ''}")
    print("      ", " ".join(f"{count}{s}:{us:.0f}us{gain:+.1f}" for count, s, us, gain in judged))
    print("      ", call[:260])
