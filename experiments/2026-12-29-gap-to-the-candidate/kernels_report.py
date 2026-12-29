"""usage: kernels_report.py FOLDER [ROWS]   From kernels-trace.json, kernels-layers.jsonl and kernels-probe.json: the GPU's time in each pass of a long prompt, by kernel, largest first.
Kernels overlap: one launched early waits inside for the one before it, and copies run beside. Every moment counts once, for the kernel that started first, so the sum is the time in which a kernel ran."""
import collections, json, re, sys
d, rows = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 40
T, probe = json.load(open(f"{d}/kernels-trace.json")), json.load(open(f"{d}/kernels-probe.json"))[0]; base = T.get("baseTimeNanoseconds", 0) / 1e9; wall, end = probe["wall"], probe["wall"] + probe["seconds"]
starts, before = [], None
for t, layer in map(json.loads, open(f"{d}/kernels-layers.jsonl")):
    if wall <= t <= end and layer < 40:
        if before is None or (layer < 5 and before > 14): starts.append(t)
        before = layer
cuts = [(a, b) for a, b in zip(starts, starts[1:] + [end]) if b - a > 1]; events = T["traceEvents"]
kernels = sorted((base + e["ts"] / 1e6, base + (e["ts"] + e["dur"]) / 1e6, e["name"]) for e in events if e.get("cat") == "kernel")
copies = sorted((base + e["ts"] / 1e6, base + (e["ts"] + e["dur"]) / 1e6) for e in events if e.get("cat") in ("gpu_memcpy", "gpu_memset"))
print(f"{probe['size']:,} tokens, first token {probe['seconds']:.2f} s under the profiler, {len(kernels)} kernels and {len(copies)} copies recorded, {len(cuts)} passes")
short = lambda n: re.sub(r"\(.*", "", re.sub(r"^void ", "", n))[:70]
own, count = collections.defaultdict(lambda: [0.0] * (len(cuts) + 1)), collections.Counter(); reach = 0.0
for a, b, name in kernels:
    a, reach = max(a, reach), max(b, reach)
    if b <= wall or a >= end or b <= a: continue
    n = next((i for i, (x, y) in enumerate(cuts) if x <= a < y), len(cuts)); own[short(name)][n] += b - a; count[short(name)] += 1
total = [sum(v[i] for v in own.values()) for i in range(len(cuts) + 1)]; heads = [f"pass {i + 1}" for i in range(len(cuts))] + ["short steps"]
print("| kernel | launches | " + " | ".join(heads) + " | all, s | share |\n|---|---:|" + "---:|" * (len(heads) + 2))
for name, v in sorted(own.items(), key=lambda x: -sum(x[1]))[:rows]: print(f"| `{name}` | {count[name]} | " + " | ".join(f"{x:.2f}" for x in v) + f" | {sum(v):.2f} | {100 * sum(v) / sum(total):.1f}% |")
print("| all kernels | " + str(sum(count.values())) + " | " + " | ".join(f"{x:.2f}" for x in total) + f" | {sum(total):.2f} | 100% |")
print("| length of the pass | | " + " | ".join(f"{b - a:.2f}" for a, b in cuts) + f" | | {probe['seconds']:.2f} | |")
print(f"copies: {sum(b - a for a, b in copies if wall <= a < end):.2f} s in all, some of it beside kernels")
