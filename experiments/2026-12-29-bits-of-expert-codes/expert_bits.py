#!/usr/bin/env python3
"""expert_bits.py SNAPSHOT OUT.json [EXPERTS]   How few bits could the 4-bit codes of the routed experts take, if every code came back exactly?

Reads one expert from each of EXPERTS (40) layers, spread over the expert numbers, from the checkpoint's own shards (17.9 MiB each), and gives the entropy of
the codes in bits a weight, the least that any lossless code with that knowledge needs:
  all       one table of frequencies for all experts read
  expert    a table for each expert           matrix    a table for each of its three matrices
  scale     a table for each value of the scale of the weight's block of 32, in each matrix
  row       a table for each step between the block's scale and the largest in its row
  left, up  a table for each value of the weight before it in the row, or above it in the column
  spread    a table for each of 24 classes of (typical size of the column's weights / the block's scale): the size a weight should have, by its column and scale
The tables' own size is not counted, so real codes are larger. Also zlib and LZMA, and the entropy of the scales (stored as one byte for 32 weights in the
checkpoint; the engine's prepared files already hold them in one bit and a byte for each row). CPU only; asks the kernel to drop what it read from the page cache."""
import json, lzma, multiprocessing, os, struct, sys, time, zlib
import numpy as np

SNAPSHOT, OUT = sys.argv[1:3]; COUNT = int(sys.argv[3]) if len(sys.argv) > 3 else 40
index = json.load(open(SNAPSHOT + "/model.safetensors.index.json"))["weight_map"]; headers = {}


def tensor(name):
    path = os.path.join(SNAPSHOT, index[name])
    if path not in headers:
        with open(path, "rb") as f: n = struct.unpack("<Q", f.read(8))[0]; headers[path] = 8 + n, json.loads(f.read(n))
    base, meta = headers[path]; t = meta[name]; begin, end = t["data_offsets"]
    with open(path, "rb") as f:
        f.seek(base + begin); data = f.read(end - begin); os.posix_fadvise(f.fileno(), base + begin, end - begin, os.POSIX_FADV_DONTNEED)
    return t["dtype"], t["shape"], np.frombuffer(data, np.uint8)


def entropy(counts):
    """Bits a symbol; for a table of rows, with the row known."""
    c = np.asarray(counts, np.float64).reshape(-1, counts.shape[-1]); total = c.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"): bits = np.where(c > 0, -c * np.log2(c / total), 0)
    return bits.sum() / c.sum()


given = lambda context, codes, n: np.bincount(context.ravel().astype(np.int64) * 16 + codes.ravel(), minlength=n * 16).reshape(n, 16)
layers = sorted({int(k.split(".")[1]) for k in index if k.startswith("layers.") and ".ffn.experts." in k})
experts = 1 + max(int(k.split(".")[4]) for k in index if k.startswith(f"layers.{layers[0]}.ffn.experts."))
picked = [(layers[i * len(layers) // COUNT], (i * 149 + 11) % experts) for i in range(COUNT)]


def read(which):
    layer, expert = which; shapes = {}
    r, whole = dict(layer=layer, expert=expert, matrices={}), np.zeros(16)
    for m in ("w1", "w2", "w3"):
        kind, shape, packed = tensor(f"layers.{layer}.ffn.experts.{expert}.{m}.weight"); skind, sshape, scale = tensor(f"layers.{layer}.ffn.experts.{expert}.{m}.scale")
        shapes[m] = [kind, shape, skind, sshape]
        out = shape[0]; codes = np.stack([packed & 15, packed >> 4], -1).reshape(out, -1); scale = scale.reshape(out, -1)
        assert codes.shape[1] == 32 * scale.shape[1], (shape, sshape)
        wide = np.repeat(scale, 32, 1); count = np.bincount(codes.ravel(), minlength=16); whole += count
        size = np.array([0, .5, 1, 1.5, 2, 3, 4, 6] * 2)[codes] * np.exp2(wide.astype(np.float64) - 127)
        column = np.sqrt((size**2).mean(0, keepdims=True)) + 1e-30
        spread = np.clip(np.floor(3 * (np.log2(column) - (wide.astype(np.float64) - 127))) + 12, 0, 23)
        step = scale.max(1, keepdims=True).astype(int) - scale; near = np.diff(scale.astype(int), axis=1) + 255
        head = packed[: 2 << 20].tobytes()
        r["matrices"][m] = dict(
            matrix=entropy(count), sign=entropy(np.array([count[:8].sum(), count[8:].sum()])), scale=entropy(given(wide, codes, 256)), row=entropy(given(np.repeat(np.minimum(step, 15), 32, 1), codes, 16)),
            left=entropy(given(codes[:, :-1], codes[:, 1:], 16)), up=entropy(given(codes[:-1], codes[1:], 16)), spread=entropy(given(spread, codes, 24)),
            zlib=4 * len(zlib.compress(head, 6)) / len(head), lzma=4 * len(lzma.compress(head, preset=1)) / len(head), counts=count.tolist(),
            scale_bits=entropy(np.bincount(scale.ravel(), minlength=256)), scale_bits_in_row=entropy(np.bincount(step.ravel(), minlength=256)), scale_bits_after_left=entropy(np.bincount(near.ravel(), minlength=511)))
    r["expert_bits"] = entropy(whole)
    return r, whole, shapes


began = time.time()
with multiprocessing.get_context("fork").Pool(min(10, COUNT)) as pool: done = pool.map(read, picked, chunksize=1)
rows, everything, shapes = [d[0] for d in done], sum(d[1] for d in done), done[0][2]
names = ("matrix", "sign", "scale", "row", "left", "up", "spread", "zlib", "lzma", "scale_bits", "scale_bits_in_row", "scale_bits_after_left")
mean = {n: {m: round(float(np.mean([r["matrices"][m][n] for r in rows])), 4) for m in ("w1", "w2", "w3")} for n in names}
least = {n: round(float(min(r["matrices"][m][n] for r in rows for m in r["matrices"])), 4) for n in names}
total = dict(experts=len(rows), shapes=shapes, all=round(entropy(everything), 4), expert=round(float(np.mean([r["expert_bits"] for r in rows])), 4), mean=mean, least=least, seconds=round(time.time() - began, 1))
json.dump(dict(total, frequencies=[round(x, 5) for x in (everything / everything.sum()).tolist()], rows=rows), open(OUT, "w"), indent=1)
print(json.dumps({k: v for k, v in total.items() if k not in ("mean", "least")}))
print(f"{'':22}   w1      w2      w3    least of all")
for n in names: print(f"{n:22}" + "".join(f"{mean[n][m]:8.3f}" for m in ("w1", "w2", "w3")) + f"{least[n]:8.3f}")
for n in ("matrix", "scale", "row", "left", "up", "spread"): print(f"saved with {n}: {100 * (1 - np.mean(list(mean[n].values())) / 4):.2f}% of the codes")
