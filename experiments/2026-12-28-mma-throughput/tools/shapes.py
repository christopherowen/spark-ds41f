"""usage: shapes.py CHECK.json CHANGED_TP1.txt CHANGED_TP4.txt DIR... > shapes.tsv   One line for each timed launch shape: rows, times, registers, blocks.

Rows is the first dimension of the first tensor that is not a weight-sized one, as launched. Blocks an SM counts registers only (65,536 an SM,
given out eight a thread), for kernels whose compile call names its threads."""
import glob, json, re, sys

check = {row["config"]: row for row in json.load(open(sys.argv[1]))}
tp1, tp4 = (set(open(f).read().split()) for f in sys.argv[2:4])
fits = lambda registers, threads: 65536 // (threads * (registers + 7 & ~7))
print("kernel config served_on run rows registers blocks_an_sm warm_without_us warm_with_us warm_faster_pct warm_low warm_high cold_without_us cold_with_us cold_faster_pct cold_low cold_high shapes call".replace(" ", "\t"))
lines = []
for d in sys.argv[4:]:
    for path in glob.glob(f"{d}/**/pairs-*.json", recursive=True):
        run = json.load(open(path))
        for case in run["cases"]:
            if not case.get("time"):
                continue
            name, config, shapes = case["json_key"]
            entry = run["configs"][config]
            call = entry.get("call") or ""
            (a, _), (b, _) = entry.get("registers_stack") or check[config]["registers_stack"]
            threads = re.search(r"threads=(\d+)", call)
            tensors = [s for s in shapes if isinstance(s, list) and s]
            outputs = tensors[-1] if "gemm" in name else tensors[0]
            rows = outputs[-2] if "gemm" in name and len(outputs) > 1 else outputs[0]
            state = lambda t: [t["without_us"], t["with_us"], t["faster_pct"], *t["spread_pct"]] if t else [""] * 5
            lines.append([name, config, "+".join(n for n, s in (("one", tp1), ("four", tp4)) if config in s) or "-", d.rstrip("/").split("/")[-1], rows, f"{a}>{b}",
                          f"{fits(a, int(threads[1]))}>{fits(b, int(threads[1]))}" if threads and a and b else "", *state(case["time"].get("warm")), *state(case["time"].get("cold")),
                          json.dumps(shapes), call])
for line in sorted(lines, key=lambda x: (x[0], x[1], x[4])):
    print("\t".join(map(str, line)))
