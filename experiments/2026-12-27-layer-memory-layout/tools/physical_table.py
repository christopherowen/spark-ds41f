#!/usr/bin/env python3
"""Which half of the memory the weights of a running engine are in: physical_table.py <samples-NODE.txt>... of physical_check.sh"""
import json
import sys
from pathlib import Path

BORDER, STEP = 0x1080000000, 2 << 20


def share(parts: list, half: dict) -> tuple[float, int]:
    """Share of the samples in these [address, bytes] parts that lie in the upper half, and how many samples there are."""
    seen = [half[at] for start, size in parts for at in range(-(-start // STEP) * STEP, start + size, STEP) if at in half]
    return (sum(seen) / len(seen) if seen else 0.5), len(seen)


for path in map(Path, sys.argv[1:]):
    lines = path.read_text().splitlines()
    pool = json.loads(next(line for line in lines if line.startswith("{")))
    found: dict = {}
    for line in lines:
        words = line.split()
        if len(words) == 2 and words[0].isdigit():
            found.setdefault(int(words[0]), set()).add(int(words[1], 16))
    addresses = pool["addresses"]
    half = {addresses[i]: places.pop() >= BORDER for i, places in found.items() if len(places) == 1}
    start, window = min(addresses), 512 << 20
    windows: dict = {}
    for at, upper in half.items():
        windows.setdefault((at - start) // window, []).append(upper)
    pure = [max(sum(w), len(w) - sum(w)) / len(w) for w in windows.values() if len(w) > 64]
    print(f"== {path.parent.name} {path.stem.removeprefix('samples-')}: {len(half)} of {len(addresses)} samples found once, "
          f"{100 * sum(half.values()) / len(half):.0f}% in the upper half; a 512 MiB window is {100 * sum(pure) / len(pure):.0f}% one half")
    print("upper half, % of each 4 GiB of the pool: " + " ".join(
        f"{100 * sum(w) / len(w):.0f}" for _, w in sorted({
            k: [u for at, u in half.items() if (at - start) // (4 << 30) == k] for k in {(at - start) // (4 << 30) for at in half}
        }.items()) if w))
    apart, one_half, rows = [], [], []
    for number, kinds in enumerate(pool["layers"].values()):
        (tiles, n), (dense, m) = (share([p for p in kinds[k] if p[1] >= least], half) for k, least in (("experts", 256 << 20), ("dense", 0)))
        if not n or not m:
            continue
        apart.append(tiles * (1 - dense) + dense * (1 - tiles))
        one_half.append(max(tiles, 1 - tiles))
        rows.append(f"{number}:{100 * tiles:.0f}/{100 * dense:.0f}")
    print(f"a layer's experts are {100 * sum(one_half) / len(one_half):.0f}% in one half; a dense and an expert page of the same layer are in "
          f"different halves {100 * sum(apart) / len(apart):.0f}% of the time")
    print("layer:experts/dense, % in the upper half: " + " ".join(rows))
