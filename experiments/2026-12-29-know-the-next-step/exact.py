"""usage: exact.py    What exact names would give, by where they come from: the running look-ahead one to three layers ahead, all layers before the step, and the step after (the drafts that are not verified)."""
from walk import *
if __name__ == "__main__":
    c = conf_chance(); x = R[:, :, :6].transpose(0, 2, 1, 3).astype(np.int16); one = np.ones(x.shape, np.float32); D = lambda n: (np.broadcast_to(x, (n, *x.shape)), np.broadcast_to(one, (n, *x.shape)))
    pol = {"no reads ahead": Policy(c, .3)} | {f"exact, {n} layers ahead": Policy(c, .3, near=D(n), near_most=8) for n in (1, 2, 3)}
    pol |= {f"exact, 1 ahead and all layers before the step, {m} wait": Policy(c, .3, near=D(1), near_most=8, far=(x, one), far_low=.5, far_most=m) for m in (8, 32, 96)}
    pol |= {f"exact, 1 ahead and the next step's from layer {f}, {m} wait, from {lo}": Policy(c, .3, near=D(1), near_most=8, far=(x, one), nexts=True, next_low=lo, next_most=m, next_from=f) for f in (0, 20, 30, 39) for lo, m in ((.1, 16), (.3, 16), (.3, 48))}
    pol |= {"all exact": Policy(c, .3, near=D(1), near_most=8, far=(x, one), far_low=.5, far_most=32, nexts=True, next_low=.3, next_most=48)}
    compare(pol, "no reads ahead", off=(0, 4), workers=int(os.environ.get("WORKERS", 18)))
