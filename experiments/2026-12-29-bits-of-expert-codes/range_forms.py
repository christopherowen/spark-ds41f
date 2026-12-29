#!/usr/bin/env python3
"""range_forms.py FOLDER OUT.json [WORKERS]   The size of real experts in an arithmetic code (rANS) that unpacks chunk by chunk.

Each chunk of N codes is a stream of its own: a state of 32 bits, then words of 16. Each block of 32 codes names one of TABLES tables. Tables are made for
each expert from its own codes (they go with it) with frequencies in steps of 1/2^P. Every chunk has a start position (16 bits, and 32 for every 64 chunks).
Everything is counted: streams, names, positions, tables. "values": -0 is written as 0. The streams are really written, and a part is read back."""
import importlib.util, json, multiprocessing, os, sys, time
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("expert_bits", here + "/expert_bits.py"); base = importlib.util.module_from_spec(spec); spec.loader.exec_module(base)


def frequencies(counts, bits):
    """Whole numbers that add up to 2^bits, at least 1 for each code that occurs."""
    total = 1 << bits; f = np.maximum(np.round(counts * total / max(counts.sum(), 1)), counts > 0).astype(np.int64)
    if not counts.sum(): f[0] = total
    while f.sum() != total:  # one step where it costs least
        step = 1 if f.sum() < total else -1; can = f > (1 if step < 0 else 0)
        cost = np.where(can, counts * (np.log2(np.maximum(f, 1)) - np.log2(np.maximum(f + step, 1))), np.inf); f[np.argmin(cost)] += step
    return f


def encode(codes, names, freq, bits, n):
    """codes (chunks, n), names (chunks, n / 32): (states, words of each chunk, how many), the words in reading order."""
    cum = np.concatenate([np.zeros((len(freq), 1), np.int64), np.cumsum(freq, 1)[:, :-1]], 1); chunks = len(codes)
    x = np.full(chunks, 1 << 16, np.int64); out = np.zeros((chunks, n // 2), np.uint16); used = np.zeros(chunks, np.int64)
    for i in range(n - 1, -1, -1):
        t = names[:, i >> 5]; s = codes[:, i]; f, c = freq[t, s], cum[t, s]
        full = np.flatnonzero(x >= (f << (32 - bits))); out[full, used[full]] = x[full] & 0xFFFF; used[full] += 1; x[full] >>= 16
        x = ((x // f) << bits) + x % f + c
    return x.astype(np.uint32), out, used


def decode(x, out, used, names, freq, bits, n):
    cum = np.concatenate([np.zeros((len(freq), 1), np.int64), np.cumsum(freq, 1)[:, :-1]], 1); table = np.zeros((len(freq), 1 << bits), np.int64)
    for t in range(len(freq)): table[t] = np.repeat(np.arange(16), freq[t])
    x = x.astype(np.int64); at = used - 1; got = np.zeros((len(x), n), np.uint8)
    for i in range(n):
        t = names[:, i >> 5]; low = x & ((1 << bits) - 1); s = table[t, low]; got[:, i] = s; x = freq[t, s] * (x >> bits) + low - cum[t, s]
        less = np.flatnonzero(x < 1 << 16); x[less] = x[less] << 16 | out[less, at[less]]; at[less] -= 1
    return got


FORMS = [(kind, tables, bits, n) for kind in ("exact", "values") for tables, bits, n in ((4, 10, 1024), (4, 8, 1024), (4, 10, 512), (4, 10, 2048), (4, 10, 4096), (2, 10, 1024), (8, 10, 1024), (4, 9, 1024))]


def one(expert):
    result = {}; codes = [base.load(f"{expert}.{m}")[0] for m in ("w1", "w3", "w2")]; total = sum(c.size for c in codes)
    for kind in ("exact", "values"):
        flat = np.concatenate([np.where(c == 8, 0, c).ravel() if kind == "values" else c.ravel() for c in codes]).astype(np.int64); b = flat.reshape(-1, 32)
        counts = np.bincount((np.arange(len(b))[:, None] * 16 + b).ravel(), minlength=len(b) * 16).reshape(-1, 16)
        for tables in (2, 4, 8):
            names = base.fit(counts[:, None, :], tables)[1]; sums = np.stack([counts[names == t].sum(0) for t in range(tables)])
            for k, t, bits, n in FORMS:
                if (k, t) != (kind, tables): continue
                freq = np.stack([frequencies(s, bits) for s in sums]); c, m = flat.reshape(-1, n), names.reshape(-1, n // 32)
                x, out, used = encode(c, m, freq, bits, n)
                if n == 1024 and bits == 10: assert (decode(x[:200], out[:200], used[:200], m[:200], freq, bits, n) == c[:200]).all(), "wrong"
                size = 32 * len(x) + 16 * used.sum() + names.size * np.log2(tables) + 16 * len(x) + 32 * len(x) / 64 + 16 * 12 * tables
                result[f"{kind}: {tables} tables of 1/{1 << bits}, chunks of {n}"] = float(size / total)
    return expert, result


if __name__ == "__main__":
    began = time.time(); names = sorted({k.rsplit(".", 2)[0] for k in base.SHAPES})[:: int(os.environ.get("EVERY", 5))]
    with multiprocessing.Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 6) as pool: rows = dict(pool.imap_unordered(one, names))
    json.dump(rows, open(sys.argv[2], "w"), indent=1); print(f"{len(rows)} experts, {time.time() - began:.0f} s"); print(f"{'':48}  bits   smaller by   worst and best expert")
    for form in next(iter(rows.values())):
        v = np.array([r[form] for r in rows.values()]); print(f"{form:48}{v.mean():.4f}   {100 - 25 * v.mean():.2f}%      {100 - 25 * v.max():.2f}%   {100 - 25 * v.min():.2f}%")
