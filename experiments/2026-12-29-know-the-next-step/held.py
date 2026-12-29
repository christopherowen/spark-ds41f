"""usage: held.py    held.npy: which experts are in memory when each position's step begins, [position, 40, 48 bytes], from the pool walking the text with two rows a step (the text's token and the first draft)."""
from walk import *
c = conf_chance(); pool = new_pool(SLOTS, HOT); rd = new_reads(SLOTS); seen = np.zeros(E, np.uint8); miss = np.empty(6 * 64, np.int64); out = np.zeros((P, L, E // 8), np.uint8); total = 0; n = 0
for i in sorted(set(ask)):
    for l, x in PRE.get(i, ()): prefill_layer(pool, l, x)
    rows = [np.ascontiguousarray(PROMPT[i])] if i in PROMPT else []
    for p in [None] * len(rows) + list(np.flatnonzero(ask == i)):
        if p is not None: out[p] = np.packbits(pool[0] >= 0, axis=1)
        r = rows[0] if p is None else np.ascontiguousarray(R[p][:, :2])
        for l in range(L): total += layer_pool(pool, rd, l, r[l], np.full(r.shape[1], L), np.zeros(SLOTS, np.uint8), seen, miss, np.array([r.shape[1]]), np.zeros(1, np.int64)) * (p is not None)
        n += p is not None
np.save(f"{DATA}/held.npy", out); print("missing a step", total / n)
