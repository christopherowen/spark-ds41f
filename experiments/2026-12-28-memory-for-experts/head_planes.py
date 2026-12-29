"""How coarse the output head's own upper 8 bits would be as the first pass, instead of a
separate 8-bit copy (W_q): the length of what each row loses, against the 8-bit copy's.

A packed weight is 12 bits: sign, one of 16 exponent codes, 7 bits of mantissa. In two
planes, 8 bits and 4, the first could be the first pass's table by itself:
  fixed    sign, exponent code, the upper 3 bits of the mantissa;
  by row   cells of at most 16 values each, shared out by the row's own largest exponent:
           the exponents a row never reaches leave cells for its upper ones.
"""
import glob, json, sys
import torch
from safetensors import safe_open

root = glob.glob("/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/*")[0]
index = json.load(open(f"{root}/model.safetensors.index.json"))["weight_map"]
name = next(n for n in index if n.endswith("head.weight") and "markov" not in n)
with safe_open(f"{root}/{index[name]}", "pt", device="cpu") as f:
    weight = f.get_tensor(name).clone().to("cuda")
print(name, tuple(weight.shape), weight.dtype)
bits = weight.view(torch.int16).int() & 0xFFFF
exponent = (bits >> 7) & 0xFF
count = torch.bincount(exponent.flatten(), minlength=256).cpu()
window = max(range(1, 242), key=lambda b: int(count[b:b + 15].sum()))
print("exponents", {e: int(c) for e, c in enumerate(count) if c}, "window", window, window + 14)
levels = torch.arange(1, 128, device="cuda").float()
ratios = {"fixed": [], "fixed, centre": [], "by row": []}
tops = []
for start in range(0, len(weight), 1024):
    w = weight[start:start + 1024].float()
    e = exponent[start:start + 1024]
    inside = (e >= window) & (e < window + 15)
    norm = w.norm(dim=1)
    top = w.abs().amax(1, keepdim=True)
    best = torch.full_like(norm, 1e9)
    for a in (1, .96, .93, .89, .85, .8, .74, .68, .62, .55, .48, .4, .32, .25):
        scale = top * a * 128 / 127
        q = (w.abs() / scale * 128).round().clamp(max=127) / 128 * scale
        best = torch.minimum(best, (w.abs() - q).norm(dim=1))
    row_top = torch.where(inside, e, 0).amax(1)
    tops.append(row_top)
    size = torch.ldexp(torch.ones_like(w), e - 127)  # 2^exponent
    def lost(cells):  # cells of each value's octave, their centres
        step = size / cells
        q = torch.where(inside, ((w.abs() - size) / step).floor() * step + size + step / 2 - size / 256, w.abs())
        return (w.abs() - q).norm(dim=1)
    ratios["fixed"].append(lost(torch.full_like(w, 8.0)) / best)
    # Cells by row: 127 for the magnitudes, at least 8 an octave the row has, the rest to
    # its upper octaves, each doubling where it helps most.
    spare = 127 - 8 * (row_top - window + 1).clamp(min=1)
    cells = torch.full((len(w), 15), 8.0, device="cuda")  # by octaves below the top
    for step in (0, 0, 1, 0, 1, 2, 0, 1, 2, 3):
        cost = cells[:, step]
        fits = (spare >= cost) & (cost < 128)
        cells[:, step] += torch.where(fits, cost, 0)
        spare = spare - torch.where(fits, cost, 0)
    below = (row_top[:, None] - e).clamp(0, 14)
    ratios["by row"].append(lost(cells.gather(1, below.long())) / best)
    ratios["fixed, centre"].append(best / norm)
for what, r in ratios.items():
    r = torch.cat(r)
    print(f"{what:14s}", [round(float(x), 4) for x in r.quantile(torch.tensor([.01, .1, .5, .9, .99, 1.], device="cuda"))])
tops = torch.cat(tops)
print("rows by their largest exponent", {int(v): int(c) for v, c in zip(*tops.unique(return_counts=True))})
