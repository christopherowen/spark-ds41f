"""usage: routes.py routes.bin     How unevenly the recorded prompts route: one line for each band of rows, means over layers and prompt steps.
Tiles are what a layer's kernels read: an expert with 40 routes is read three times by 16-row tiles and twice by 32-row ones."""
import sys
from collections import defaultdict

import numpy as np

EXPERTS = 384
data, at, bands = np.fromfile(sys.argv[1], np.uint8), 0, defaultdict(list)
while at < len(data):
    view, rows, topk, missing = np.frombuffer(data, np.int32, 4, at)
    ids = np.frombuffer(data, np.int16, rows * topk, at + 16)
    at += 16 + 2 * int(rows) * int(topk)
    c = np.bincount(ids[ids >= 0], minlength=EXPERTS)
    tiles = [np.ceil(c / h).sum() for h in (16, 32, 64, 96)]
    band = next((f"{lo}-{hi}" for lo, hi in ((25, 255), (256, 511), (512, 767), (768, 1023), (1024, 1535), (1536, 4095), (4096, 65535)) if lo <= rows <= hi), "less")
    bands[band].append((rows, (c > 0).sum(), missing, *tiles, np.sort(c)[::-1][: EXPERTS // 10].sum() / c.sum()))
print(f"{'rows':12}{'layers':>8}{'mean rows':>10}{'experts':>9}{'missing':>9}{'tiles 16':>10}{'32':>8}{'64':>8}{'96':>8}{'busiest tenth':>15}")
for band, seen in sorted(bands.items(), key=lambda kv: kv[1][0][0]):
    m = np.mean(seen, 0)
    print(f"{band:12}{len(seen):8}{m[0]:10.0f}{m[1]:9.0f}{m[2]:9.0f}{m[3]:10.0f}{m[4]:8.0f}{m[5]:8.0f}{m[6]:8.0f}{m[7]:15.2f}")
