#!/usr/bin/env python3
"""How strongly each routed expert writes the BOS channel: the norm of residual column 2455's row in every expert's
output projection (w2), read straight from the 1214 checkpoint. column.py SNAPSHOT_DIR OUT.jsonl"""
import json, math, os, statistics, struct, sys

COLUMN, LAYERS, EXPERTS = 2455, 40, 384
MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # E2M1
SQ = [MAG[b & 7] ** 2 + MAG[(b >> 4) & 7] ** 2 for b in range(256)]
root = sys.argv[1]
weight_map = json.load(open(root + "/model.safetensors.index.json"))["weight_map"]
files = {}


def row(key):
    name = weight_map[key]
    if name not in files:
        f = open(os.path.join(root, name), "rb")
        n = struct.unpack("<Q", f.read(8))[0]
        files[name] = (f, 8 + n, json.loads(f.read(n)))
    f, base, head = files[name]
    m = head[key]
    width = m["shape"][1]
    f.seek(base + m["data_offsets"][0] + COLUMN * width)
    return f.read(width)


with open(sys.argv[2], "w") as out:
    for layer in range(LAYERS):
        norms = []
        for e in range(EXPERTS):
            w = row(f"layers.{layer}.ffn.experts.{e}.w2.weight")
            s = row(f"layers.{layer}.ffn.experts.{e}.w2.scale")
            step = len(w) // len(s)
            norms.append(math.sqrt(sum(4.0 ** (s[i] - 127) * sum(SQ[b] for b in w[i * step : (i + 1) * step]) for i in range(len(s)))))
        mid = statistics.median(norms)
        best = sorted(range(EXPERTS), key=lambda e: -norms[e])[:12]
        out.write(json.dumps({"kind": "column", "layer": layer, "median": mid, "norms": [round(x, 5) for x in norms]}) + "\n")
        print(layer, f"median {mid:.4f}", " ".join(f"{e}:{norms[e] / mid:.1f}" for e in best), flush=True)
