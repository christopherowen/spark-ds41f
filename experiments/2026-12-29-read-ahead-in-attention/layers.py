"""usage: layers.py ENGINE.log   What variants.patch logged: for each prompt step the bytes read during attention and what was there in time, and how long
cudaDeviceSetLimit held the CPU."""
import re, sys
from collections import defaultdict

LAYER = re.compile(r"\[layer\] (\d+) rows=(\d+) t=([\d.]+) waited=([\d.]+) GB=([\d.]+) during=([\d.]+) used=(\d+) here=(\d+) coming=(\d+) asked=(\d+) asked_used=(\d+) rare=(\d+) rare_used=(\d+) attention=([\d.]+) rest=([\d.]+) disk=(\d+) variant=(.*)")
LIMIT = re.compile(r"\[limit\] (\w+) t=([\d.]+) waited=([\d.]+)")
steps, limits = [], []
for line in open(sys.argv[1], errors="replace"):
    if m := LAYER.search(line):
        layer, rows = int(m[1]), int(m[2])
        if not steps or layer <= steps[-1][-1][0]:
            steps.append([])
        steps[-1].append((layer, rows, *map(float, m.group(3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 12, 13)), m[17]))
    elif m := LIMIT.search(line):
        limits.append((m[1], float(m[2]), float(m[3])))
print("one line for each prompt step: seconds are from the routes of its first layer to those of its last")
kinds = defaultdict(list)
for s in steps:
    rows, name = s[0][1], s[0][-1]
    layers = [l for l in s if l[1] == rows]
    total = dict(seconds=(layers[-1][2] - layers[0][2]) / 1e3, gb=layers[-1][4] - layers[0][4], during=sum(l[5] for l in layers[1:]),
                 used=sum(l[6] for l in layers), here=sum(l[7] for l in layers), coming=sum(l[8] for l in layers), rare=sum(l[14] for l in layers), rare_used=sum(l[15] for l in layers))
    total |= dict(asked=sum(l[9] for l in layers), asked_used=sum(l[10] for l in layers), attention=sum(l[11] for l in layers[1:]) / 1e3, rest=sum(l[12] for l in layers[1:]) / 1e3,
                  drive=(layers[-1][13] - layers[0][13]) / 1e3, full=sum(l[9] >= int(name.strip("(").split(",")[0]) > 0 and l[12] > 10 for l in layers))
    kinds[(rows, name)].append(total)
    print(f"{rows:6} rows, {len(layers):2} layers, {name:22} {total['seconds']:6.2f} s, {total['gb']:6.1f} GB, {total['during']:5.1f} during attention; "
          f"used {total['used']:.0f}, there {total['here']:.0f}, on their way {total['coming']:.0f}; "
          f"read ahead {total['asked']:.0f}, of these used {total['asked_used']:.0f}, {total['rare']:.0f} by the first rule alone, of these used {total['rare_used']:.0f}; the drive rested {total['seconds'] - total['drive']:.2f} s, {total['rest']:.2f} of the {total['attention']:.2f} s of attention; "
          f"{total['full']} layers read all they were allowed ahead and then rested")
print("\nthe same for each layer, the mean over all steps of a kind: seconds since the layer before, the drive's rest in the attention, read ahead, of these used, used in all")
by_layer = defaultdict(list)
for s in steps:
    for before, l in zip([None, *s], s):
        by_layer[(l[1], l[-1], l[0])].append((*((l[2] - before[2], l[12]) if before else (0, 0)), l[9], l[10], l[6]))
for (rows, name, layer), got in sorted(by_layer.items()):
    if rows >= 8192:
        print(f"{rows:6} rows, {name:22} layer {layer:2}: " + "  ".join(f"{sum(g[i] for g in got) / len(got):7.1f}" for i in range(5)))
print("\ncudaDeviceSetLimit: how long it held the CPU, and from the end of a step's last call to the end of the next step's first one, where the GPU has nothing to do")
for which in ("begin", "end"):
    held = sorted(w for k, _, w in limits if k == which)
    if held:
        print(f"  {which}: {len(held)} calls, {sum(held) / 1e3:.2f} s in all, median {held[len(held) // 2]:.2f} ms, longest {held[-1]:.2f}")
gaps = [b[1] - a[1] for a, b in zip(limits, limits[1:]) if a[0] == "end" and b[0] == "begin" and b[1] - a[1] < 200]
if gaps:
    gaps.sort()
    print(f"  between two steps: {len(gaps)}, median {gaps[len(gaps) // 2]:.2f} ms, all below 200 ms together {sum(gaps):.0f} ms")
