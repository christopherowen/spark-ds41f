"""usage: limits.py NAMES_DIR    What limits the reads ahead: the names (some are wrong, some are missing), the drive (DRIVE=2: twice as fast; with a CACHE of its own), or the time between two layers (names two layers ahead have twice as much).
The same fitted names with the wrong ones taken out, with the forgotten ones put in, and with both (exact)."""
from walk import *
from gains import files
if __name__ == "__main__":
    c = conf_chance(); dir_ = sys.argv[1]; x = R[:, :, :6].transpose(0, 2, 1, 3).astype(np.int16)  # [position, row, 40, 6]
    def ways(tag):
        e, p = files(dir_, tag); good = np.zeros(e.shape, bool)
        for k in range(6): good |= (e == x[..., k:k + 1]) & (e >= 0)
        clean = (np.where(good, e, -1), np.where(good, p, 0)); more_e, more_p = np.concatenate([e, x], -1), np.concatenate([p, np.ones(x.shape, np.float32)], -1)
        for k in range(6): more_p[..., :e.shape[-1]][e == x[..., k:k + 1]] = 0  # once is enough
        return (e, p), clean, (np.where(more_p > 0, more_e, -1), more_p), (x, np.ones(x.shape, np.float32))
    one, two = ways("near1+fit"), ways("near2+fit"); pol = {"no reads ahead": Policy(c, .3), "today's look-ahead": Policy(c, .3, near=tuple(v[None] for v in files(dir_, "near1")))}
    for n, i in (("as fitted", 0), ("no wrong ones", 1), ("none forgotten", 2), ("exact", 3)):
        for m in (1, 2, 8): pol[f"one ahead, {n}, {m} wait"] = Policy(c, .3, near=tuple(v[None] for v in one[i]), near_low=.1, near_most=m); pol[f"two ahead, {n}, {m} wait"] = Policy(c, .3, near=tuple(np.stack([a, b]) for a, b in zip(one[i], two[i])), near_low=.1, near_most=m)
    if MANY == 1: pol["every expert in memory"] = Policy(c, .3, slots=L * E)
    compare(pol, "today's look-ahead", off=(0, 5))
