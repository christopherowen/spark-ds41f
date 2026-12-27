#!/usr/bin/env python3
"""Where the layers lie in the memory pool: layout_table.py <engine log> [<GiB in the pool where the other half begins>]
The border between the halves is not visible inside the engine. By default this takes what free_memory.py printed for the
node: the half with more free memory comes first."""
import json
import re
import sys
from pathlib import Path

GIB = 1024
log = Path(sys.argv[1])
host = log.stem.removeprefix("engine-")
if len(sys.argv) > 2:
    border = float(sys.argv[2]) * GIB
else:
    sizes = [json.loads(line.split(": ", 1)[1]) for line in (log.parent / "memory.txt").read_text().splitlines()
             if line.strip().startswith(host + ": ") and "lower_gib" in line]
    border = max(sizes[-1]["lower_gib"], sizes[-1]["upper_gib"]) * GIB
layers = json.loads(re.search(r"of each layer's weights: (\{.*\})", log.read_text())[1])
split, dense_away, dense_all = [], 0, 0
print(f"{host}: border taken at {border / GIB:.1f} GiB\nlayer  dense MiB  at GiB   experts GiB  at GiB        distance")
for number, kinds in enumerate(layers.values()):
    dense, experts = kinds["dense"], kinds["experts"]
    tiles = [part for part in experts if part[1] >= 256]  # the rest are scale codes and tails, 3% of the bytes
    bytes_dense = sum(size for _, size in dense)
    before = {kind: sum(max(0, min(size, border - at)) for at, size in parts) for kind, parts in (("dense", dense), ("tiles", tiles))}
    near = before["tiles"] / sum(size for _, size in tiles)
    away = before["dense"] * (1 - near) + (bytes_dense - before["dense"]) * near
    dense_away, dense_all = dense_away + away, dense_all + bytes_dense
    if away > bytes_dense / 2:
        split.append(number)
    low, high = min(at for at, _ in tiles), max(at + size for at, size in tiles)
    print(f"{number:5} {bytes_dense:10} {dense[0][0] / GIB:7.2f} {sum(s for _, s in experts) / GIB:13.2f}"
          f" {low / GIB:7.2f}-{high / GIB:5.2f} {(low + high) / 2 / GIB - dense[0][0] / GIB:9.1f}")
print(f"layers with dense weights and experts in different halves: {len(split)} of {len(layers)}: {split}")
print(f"dense weights in another half than their experts: {dense_away:.0f} of {dense_all} MiB")
