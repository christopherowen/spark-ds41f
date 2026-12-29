#!/usr/bin/env python3
"""dependence.py FOLDER LAYER   How much would it help to know all other weights of the same row? For many experts of one layer, in FOLDER as take_experts.py
writes them. The 5,120 features are the same for all experts of a layer, so their rows (w1 and w3) and columns (w2) are samples of the same distribution.
For weights that follow a joint normal distribution with the correlations R, a coder that uses every linear dependence saves -log2(det R) / (2 x 5,120)
bits a weight. The same with random signs shows what a sample of this size gives without any dependence; the difference is the answer."""
import json, sys
import numpy as np

folder, layer = sys.argv[1:3]; shapes = json.load(open(folder + "/shapes.json")); values = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
experts = sorted({k.split(".experts.")[1].split(".")[0] for k in shapes if k.startswith(f"layers.{layer}.")}, key=int)


def rows(expert, part):
    name = f"{folder}/layers.{layer}.ffn.experts.{expert}.{part}"; out = shapes[name.split("/")[-1] + ".weight"][1][0]
    packed = np.fromfile(name + ".weight", np.uint8).reshape(out, -1); x = np.empty((out, 2 * packed.shape[1]), np.float32); x[:, ::2], x[:, 1::2] = values[packed & 15], values[packed >> 4]
    x *= np.repeat(np.exp2(np.fromfile(name + ".scale", np.uint8).reshape(out, -1).astype(np.float32) - 127), 32, 1)
    return x.T if part == "w2" else x


for part in ("w1", "w3", "w2"):
    result = []
    for signs in (None, np.random.default_rng(1)):
        total, n = 0, 0
        for e in experts:
            x = rows(e, part).copy(); x /= np.sqrt((x**2).mean(1, keepdims=True)) + 1e-30
            if signs is not None: x *= signs.integers(0, 2, x.shape, np.int8).astype(np.float32) * 2 - 1
            total = total + x.T @ x; n += len(x)
        d = np.sqrt(np.diag(total)); r = total / d / d[:, None]; result.append(-np.linalg.slogdet(r.astype(np.float64))[1] / np.log(2) / 2 / len(r))
    print(f"{part}: {len(experts)} experts, {n} samples of {len(r)} features: {result[0]:.4f} bits a weight, {result[1]:.4f} with random signs, so {result[0] - result[1]:.4f}", flush=True)
