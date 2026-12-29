"""How many router and compressor weights fall outside the 12-bit window, by row and by row and shard. `exceptions.py MODEL_DIR` (reads the checkpoint, CPU or GPU)

The packed projections look these up before their first weight: two offsets, then two binary searches over the row's entries, each step a wait for the L2.
"""
import collections, json, pathlib, sys

import torch
from safetensors import safe_open

WINDOW, COLUMNS = 15, 5120
device = "cuda" if torch.cuda.is_available() else "cpu"
folder = pathlib.Path(sys.argv[1])
names = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
by_kind = collections.defaultdict(list)
for name in names:
    if name.endswith("gate.weight") or "compress" in name or "weights_proj" in name or "wgate" in name or "wkv" in name:
        by_kind[".".join(p for p in name.split(".") if not p.isdigit())].append(name)
for kind, members in sorted(by_kind.items()):
    lines = []
    for name in sorted(members, key=lambda n: [int(p) for p in n.split(".") if p.isdigit()]):
        with safe_open(folder / names[name], "pt") as f:
            w = f.get_tensor(name).clone()  # not from file pages to the GPU, which can hang on 64 KiB pages
        if w.dtype != torch.bfloat16 or w.ndim != 2 or w.shape[1] % 128:
            continue
        exponent = ((w.to(device).view(torch.int16).int() >> 7) & 0xFF).long()
        zero = (w.to(device).view(torch.int16).int() & 0x7FFF) == 0
        counts = torch.bincount(exponent.reshape(-1), minlength=256)
        counts[0] = 0
        sums = counts.unfold(0, WINDOW, 1).sum(1)
        sums[0] = -1
        first = int(sums.argmax())
        outside = ~zero & ((exponent < first) | (exponent >= first + WINDOW))
        rows, width = w.shape
        shards = next(s for s in (8, 5, 4, 2, 1) if width // 128 % s == 0)
        split = outside.view(rows, shards, -1).sum(2)
        lines.append((name, rows, width, int(outside.sum()), int(outside.sum(1).max()), shards, int(split.max()), float((split > 0).float().mean())))
    for name, rows, width, total, row_max, shards, split_max, share in lines[:3] + lines[-1:]:
        print(f"{name:62s} {rows:5d} x {width}  outside {total:6d}  a row {total / rows:6.2f} max {row_max:4d}  one of {shards} shards max {split_max:3d}, {share:.0%} with any")
    if lines:
        print(f"{kind}: {len(lines)} tensors, outside {sum(l[3] for l in lines)}, most in a row {max(l[4] for l in lines)}, most in a row and shard {max(l[6] for l in lines)}\n", flush=True)
