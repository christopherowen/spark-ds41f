#!/usr/bin/env python3
"""block_forms.py FOLDER OUT.json [PROCESSES]   Forms that decode in blocks, for the experts in FOLDER (take_experts.py), in bits a weight.

"exact" keeps every code. "values" writes -0 as 0: 15 codes instead of 16, and the same products and sums. Every 22nd row of every fifth expert.
  ideal N x K     blocks of N weights that share a scale or a part of one name one of K tables fitted to the matrix; entropy, with the names
  ideal +size     32 x 8, the tables also by the size the weight should have (row size x column size / scale, 8 classes)
  pairs 32 x K    the same names, but a prefix code for pairs of weights, at most 12 bits long, made from half of the blocks and measured on the other; 12 bits of position for every 256 weights
  single 32 x K   a prefix code for the size of each weight, at most 7 bits, and a plain bit for the sign; positions as before
  names           what the names alone take, plain and when the block's step below the row's largest scale is known
  fixed 15        11 weights in 43 bits, every place at a known address (values only)
  fixed 15/13     blocks of 32 in 126 bits, or 119 without a weight of size 6, 1 bit a block (values only)"""
import importlib.util, json, multiprocessing, sys, time
import numpy as np

spec = importlib.util.spec_from_file_location("expert_bits", __file__.replace("block_forms", "expert_bits")); base = importlib.util.module_from_spec(spec); spec.loader.exec_module(base)


def lengths(counts, limit):
    """Code lengths of the best prefix code with at most `limit` bits (package-merge)."""
    items = sorted((float(c), (i,)) for i, c in enumerate(counts) if c > 0); level = []
    for _ in range(limit):
        pairs = [(level[i][0] + level[i + 1][0], level[i][1] + level[i + 1][1]) for i in range(0, len(level) - 1, 2)]; level = sorted(items + pairs)
    out = np.zeros(len(counts), np.int64)
    for _, members in level[:2 * len(items) - 2]:
        for i in members: out[i] += 1
    return out


def matrix(name):
    codes, scale = base.load(name); s = scale.astype(np.int16); step = np.minimum(s.max(1, keepdims=True) - s, 7)
    value = np.abs(base.VALUES)[codes] * np.exp2(np.repeat(s, 32, 1) - 127).astype(np.float32); column = np.sqrt((value**2).mean(0, keepdims=True)) + 1e-30; row = np.sqrt((value**2).mean(1, keepdims=True)) + 1e-30
    size = np.log2(row * column / np.sqrt((value**2).mean())) - np.repeat(s - 127, 32, 1); size = np.clip(np.floor(4 * size) + 14, 0, 31).astype(np.int64) // 2 - 4; size = np.clip(size[::22], 0, 7).reshape(-1, 32)
    codes, step = codes[::22], step[::22].ravel(); r = {}
    for kind, part in (("exact", codes), ("values", np.where(codes == 8, 0, codes))):
        for n, tables in ((16, 8), (32, 1), (32, 2), (32, 4), (32, 8), (32, 16), (64, 8), (128, 8)):
            b = part.reshape(-1, n).astype(np.int64); count = len(b); at = np.arange(count)[:, None]
            bits, names = base.fit(np.bincount((at * 16 + b).ravel(), minlength=count * 16).reshape(count, 1, 16), tables); r[f"{kind}: ideal {n} x {tables}"] = bits / n
            if n != 32: continue
            pairs, sizes = b[:, ::2] * 16 + b[:, 1::2], b & 7; two = one = 0.
            for i in range(tables):
                mine = names == i
                if not mine.any(): continue
                half = np.arange(len(mine)) % 2 == 0; sample, rest = mine & half, mine & ~half
                for values, n_codes, limit in ((pairs, 256, 12), (sizes, 8, 7)):
                    c = np.bincount(values[sample].ravel(), minlength=n_codes); possible = np.bincount(values.ravel(), minlength=n_codes) > 0
                    cost = 2. * float((np.bincount(values[rest].ravel(), minlength=n_codes) * lengths(c + possible, limit)).sum())
                    if n_codes == 256: two += cost
                    else: one += cost
            signs = b.size if kind == "exact" else int((b != 0).sum()); index = np.log2(tables) / 32 + 12 / 256
            r[f"{kind}: pairs 32 x {tables}"] = two / b.size + index; r[f"{kind}: single 32 x {tables}"] = (one + signs) / b.size + index
            if tables == 8:
                r[f"{kind}: names of 32 x 8"] = base.entropy(np.bincount(names, minlength=8)) / 32; r[f"{kind}: names, step known"] = base.entropy(np.bincount(step * 8 + names, minlength=64).reshape(8, 8)) / 32
                r[f"{kind}: ideal 32 x 8 + size"] = base.fit(np.bincount((at * 128 + size * 16 + b).ravel(), minlength=count * 128).reshape(count, 8, 16), 8)[0] / 32
    six = ((codes & 7) == 7).reshape(-1, 32).any(1).mean(); r["values: fixed 15"] = 43 / 11; r["values: fixed 15/13"] = float(six * 126 + (1 - six) * 119 + 1) / 32
    return name, r


if __name__ == "__main__":
    names = sorted({k.rsplit(".", 1)[0] for k in base.SHAPES}); names = [n for i, n in enumerate(names) if i // 3 % 5 == 0]; began = time.time()
    with multiprocessing.get_context("fork").Pool(base.PROCESSES) as pool: done = dict(pool.imap_unordered(matrix, names))
    keys = list(done[names[0]]); mean = {k: float(np.mean([done[n][k] for n in names])) for k in keys}
    print(f"{len(names) // 3} experts, {time.time() - began:.0f} s\n{'':34}   bits   saved   worst and best expert")
    for k in keys:
        each = [np.mean([done[f"{e}.{w}"][k] for w in ("w1", "w2", "w3")]) for e in sorted({n.rsplit(".", 1)[0] for n in names})]
        print(f"{k:34}{mean[k]:8.4f}" + (f"{100 * (1 - mean[k] / 4):7.2f}%{100 * (1 - max(each) / 4):8.2f}%{100 * (1 - min(each) / 4):7.2f}%" if "names" not in k else ""))
    json.dump(dict(mean=mean, matrices=done), open(base.OUT, "w"), indent=1)
