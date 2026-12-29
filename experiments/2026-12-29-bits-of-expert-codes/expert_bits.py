#!/usr/bin/env python3
"""expert_bits.py FOLDER OUT.json [PROCESSES]   How few bits could the 4-bit codes of the routed experts take, if every code came back exactly?

FOLDER holds experts as take_experts.py writes them. All numbers are bits a weight, against the 4 of today. For each matrix (w1, w2, w3) on its own:
the entropy with a table of frequencies for each value of a context, which is the least any lossless code with that knowledge needs, without its tables' size.
  plain       one table                                    place       the position in the block of 32 that shares a scale
  scale       the block's scale                            step        how far that is below the largest of its row
  scales      step, and the scales left, right, above and below, as differences cut to -1, 0, 1
  left, up    the weight before in the row, above in the column
  column      typical size of the column's weights / the block's scale, 32 classes
  size        typical size of the row's x that of the column's weights / the block's scale: the size a weight should have, 32 classes
  size+left, size+up, size+scales, size+step
  blocks      each block of 32 names one of 8 tables, fitted to the matrix; what the names take is counted
  size+blocks the same with the tables for 8 classes of size
Forms that decode in blocks, with what they really take:
  prefix      a prefix code for pairs of weights, one table a matrix, and 12 bits of position for every 256 weights
  prefix8     the same with one of 8 tables for each block of 32, named in 3 bits
  packed      blocks of 32 that lack the largest sizes, packed as whole numbers to a smaller base (128, 122, 115 or 107 bits), 2 bits a block
  escape      the sign, 2 bits for the three commonest sizes, 3 more for the others
  zero        how much of `plain` is only the sign of zeros, which changes no product but the sign of a zero
Scales: bits a scale, plain, with the step below the row's largest, and with the neighbours."""
import heapq, itertools, json, multiprocessing, os, sys, time
import numpy as np

FOLDER, OUT = sys.argv[1:3]; PROCESSES = int(sys.argv[3]) if len(sys.argv) > 3 else 4
SHAPES = json.load(open(FOLDER + "/shapes.json")); VALUES = np.array([0, .5, 1, 1.5, 2, 3, 4, 6] * 2, np.float32)


def load(name):
    out = SHAPES[name + ".weight"][1][0]
    packed, scale = (np.fromfile(f"{FOLDER}/{name}.{k}", np.uint8) for k in ("weight", "scale"))
    codes = np.empty((out, packed.size * 2 // out), np.uint8); packed = packed.reshape(out, -1); codes[:, ::2], codes[:, 1::2] = packed & 15, packed >> 4
    scale = scale.reshape(out, -1); assert codes.shape[1] == 32 * scale.shape[1], (codes.shape, scale.shape)
    return codes, scale


def entropy(table):
    """Bits a symbol with the row of the table known."""
    c = np.asarray(table, np.float64).reshape(-1, np.shape(table)[-1]); total = c.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"): bits = np.where(c > 0, -c * np.log2(c / total), 0)
    return float(bits.sum() / c.sum())


def given(context, codes, n):
    return entropy(np.bincount((context.astype(np.int32) * 16 + codes).ravel(), minlength=n * 16).reshape(n, 16))


def prefix_bits(counts):
    """Mean length of the best prefix code."""
    heap = [(float(c), i, 0) for i, c in enumerate(counts) if c > 0]; heapq.heapify(heap); ids, total, bits = itertools.count(len(counts)), sum(counts), 0.
    while len(heap) > 1:
        a, b = heapq.heappop(heap), heapq.heappop(heap); bits += a[0] + b[0]; heapq.heappush(heap, (a[0] + b[0], next(ids), 0))
    return bits / total


def fit(hist, k, rounds=12):
    """Name one of k tables for each block (hist: blocks x classes x 16); bits a block with the names' own, and the names."""
    order = np.argsort((hist.sum(1) * np.abs(VALUES)).sum(1), kind="stable"); names = np.empty(len(hist), np.int64); names[order] = np.arange(len(hist)) * k // len(hist)
    flat = hist.reshape(len(hist), -1).astype(np.float32)
    for _ in range(rounds):
        tables = np.stack([flat[names == i].sum(0) + .01 for i in range(k)]).reshape(k, -1, 16); share = np.bincount(names, minlength=k) + .01
        cost = -(flat @ np.log2(tables / tables.sum(-1, keepdims=True)).reshape(k, -1).T.astype(np.float32)) - np.log2(share / share.sum()).astype(np.float32)
        names = cost.argmin(1)
    return float(cost.min(1).mean()), names


def matrix(name):
    codes, scale = load(name); rows, blocks = scale.shape; r = {}
    up = lambda a: np.repeat(a, 32, 1); s = scale.astype(np.int16); step = np.minimum(s.max(1, keepdims=True) - s, 7)
    around = step.astype(np.int32)
    for other in (np.pad(s, ((0, 0), (1, 0)), "edge")[:, :-1], np.pad(s, ((0, 0), (0, 1)), "edge")[:, 1:], np.pad(s, ((1, 0), (0, 0)), "edge")[:-1], np.pad(s, ((0, 1), (0, 0)), "edge")[1:]):
        around = around * 3 + np.clip(other - s, -1, 1) + 1
    value = np.abs(VALUES)[codes] * np.exp2(up(s) - 127).astype(np.float32); column = np.sqrt((value**2).mean(0, keepdims=True)) + 1e-30; row = np.sqrt((value**2).mean(1, keepdims=True)) + 1e-30
    whole = np.sqrt((value**2).mean()); del value
    classes = lambda size, per, n: np.clip(np.floor(per * (np.log2(size) - up(s - 127)) ) + n // 2 - per // 2, 0, n - 1).astype(np.uint8)
    col = classes(column, 4, 32); size = classes(row * column / whole, 4, 32); coarse = np.clip(size.astype(np.int16) // 2 - 4, 0, 7).astype(np.uint8)
    left = np.pad(codes, ((0, 0), (1, 0)))[:, :-1]; above = np.pad(codes, ((1, 0), (0, 0)))[:-1]
    count = np.bincount(codes.ravel(), minlength=16); r["counts"] = count.tolist()
    r["plain"] = entropy(count); r["place"] = given(np.broadcast_to(np.arange(codes.shape[1]) % 32, codes.shape), codes, 32); r["scale"] = given(up(scale), codes, 256); r["step"] = given(up(step), codes, 8)
    r["scales"] = given(up(around), codes, 8 * 81); r["left"] = given(left, codes, 16); r["up"] = given(above, codes, 16); r["column"] = given(col, codes, 32); r["size"] = given(size, codes, 32)
    r["size+left"] = given(size.astype(np.int32) * 8 + (left & 7), codes, 256); r["size+up"] = given(size.astype(np.int32) * 8 + (above & 7), codes, 256)
    r["size+step"] = given(size.astype(np.int32) * 8 + up(step), codes, 256); r["size+scales"] = given(size.astype(np.int32) * 648 + up(around), codes, 32 * 648)
    r["sign"] = entropy(np.array([count[1:8].sum(), count[9:].sum()])); r["sign, left's known"] = entropy(np.bincount(((left >> 3) * 2 + (codes >> 3)).ravel(), minlength=4).reshape(2, 2)); r["sign, above's known"] = entropy(np.bincount(((above >> 3) * 2 + (codes >> 3)).ravel(), minlength=4).reshape(2, 2))
    r["zero"] = float((count[0] + count[8]) / count.sum()) * entropy(np.array([count[0], count[8]]))
    # Blocks of 32: every eleventh row is enough to fit the tables.
    part = codes[::11].reshape(-1, 32); n = len(part); at = np.arange(n)[:, None]
    hist = np.bincount((at * 16 + part).ravel(), minlength=n * 16).reshape(n, 1, 16); bits, names = fit(hist, 8); r["blocks"] = bits / 32
    c = coarse[::11].reshape(-1, 32).astype(np.int64); hist8 = np.bincount((at * 128 + c * 16 + part).ravel(), minlength=n * 128).reshape(n, 8, 16); r["size+blocks"] = fit(hist8, 8)[0] / 32
    pair = codes[:, ::2].astype(np.int32) * 16 + codes[:, 1::2]; r["prefix"] = prefix_bits(np.bincount(pair.ravel(), minlength=256)) / 2 + 12 / 256
    pairs = part[:, ::2].astype(np.int32) * 16 + part[:, 1::2]; r["prefix8"] = sum((names == i).mean() * prefix_bits(np.bincount(pairs[names == i].ravel(), minlength=256)) for i in range(8) if (names == i).any()) / 2 + 3 / 32 + 12 / 256
    top = (codes & 7).reshape(rows, blocks, 32).max(-1); r["blocks by their largest size"] = (np.bincount(top.ravel(), minlength=8) / top.size).tolist()
    r["packed"] = float(np.select([top == 7, top == 6, top == 5], [128, 122, 115], 107).mean() + 2) / 32
    size_counts = count[:8] + count[8:]; r["escape"] = 3 + 3 * float(1 - np.sort(size_counts)[-3:].sum() / size_counts.sum())
    near = np.clip(np.diff(s, axis=1), -8, 7) + 8
    r["scale bits"] = dict(plain=entropy(np.bincount(scale.ravel(), minlength=256)), step=entropy(np.bincount((s.max(1, keepdims=True) - s).ravel(), minlength=16)),
                           neighbours=entropy(np.bincount((np.clip(np.pad(s, ((0, 0), (1, 0)), "edge")[:, :-1] - s.max(1, keepdims=True) + 7, 0, 7) * 64 + np.clip(np.pad(s, ((1, 0), (0, 0)), "edge")[:-1] - s.max(1, keepdims=True) + 7, 0, 7) * 8 + 7 - step).ravel(), minlength=512).reshape(64, 8)))
    return name, r


if __name__ == "__main__":
    names = sorted({k.rsplit(".", 1)[0] for k in SHAPES}); began = time.time()
    with multiprocessing.get_context("fork").Pool(PROCESSES) as pool: done = dict(pool.imap_unordered(matrix, names))
    mean = {}
    keys = [k for k, v in next(iter(done.values())).items() if isinstance(v, float)]
    print(f"{len(names) // 3} experts, {time.time() - began:.0f} s, {SHAPES[names[0] + '.weight']}, scales {SHAPES[names[0] + '.scale']}\n{'':22}      w1      w2      w3    mean   saved   least of one matrix")
    for k in keys:
        by = [np.mean([done[n][k] for n in names if n.endswith(m)]) for m in ("w1", "w2", "w3")]; mean[k] = float(np.mean(by))
        print(f"{k:22}" + "".join(f"{x:8.4f}" for x in [*by, mean[k]]) + (f"{100 * (1 - mean[k] / 4):7.2f}%" if "sign" not in k and k != "zero" else " " * 8) + f"{min(done[n][k] for n in names):10.4f}")
    total = np.sum([done[n]["counts"] for n in names], 0); print("share of each code, 0 to 6 then -0 to -6:", *(f"{x:.4f}" for x in total / total.sum()))
    print("blocks by their largest size, 0 to 6:", *(f"{x:.3f}" for x in np.mean([done[n]["blocks by their largest size"] for n in names], 0)))
    for k in ("plain", "step", "neighbours"): print(f"scales, {k}: {np.mean([done[n]['scale bits'][k] for n in names]):.3f} bits a scale")
    json.dump(dict(mean=mean, matrices=done), open(OUT, "w"), indent=1)
