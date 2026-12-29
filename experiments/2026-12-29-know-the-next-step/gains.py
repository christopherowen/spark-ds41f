"""usage: gains.py WHAT [RIGHT.npz] [NAMES_DIR]    Replays, one request at a time. Choices are made on fold 0 and judged on folds 1 and 2; the tables show all three.
  base     the engine: its confidence, the running look-ahead with its chances; the cut that is best
  chance   a) the fitted chances of a draft in place of the confidence, each at its own best cut
  stop     rows that stop after a layer when what the layer shows makes them unlikely
  names    b) experts named before the step for its rows, and for the step after it
  all      d) everything together"""
from walk import *
def files(names_dir, tag): v = np.load(f"{names_dir}/{tag}.npz"); return v["e"], v["p"].astype(np.float32)
def best(t, head): return max((n for n in t if n.startswith(head)), key=lambda n: t[n][3])
def verdict(t, a, b, what=""): g = lambda i: 100 * ((1 + t[a][i] / 100) / (1 + t[b][i] / 100) - 1); print(f"   {what or a}: folds 1 and 2 {(g(4) + g(5)) / 2:+.2f}% (prose {g(1):+.2f}, code {g(2):+.2f}, all {g(0):+.2f}), as '{a}' against '{b}'", flush=True)
if __name__ == "__main__":
    what, right_file, names_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    C = np.load(right_file) if os.path.exists(right_file) else None; c = conf_chance(); ne = [x[None] for x in files(names_dir, "near1")]; NEAR1 = tuple(ne); cuts = (.15, .2, .25, .3, .35, .4)
    if what == "base":
        pol = {"no reads ahead": Policy(c, .3)} | {f"engine, cut {x}": Policy(c, x, near=NEAR1) for x in cuts} | {f"engine, cut 0.3, from {lo}, {m} wait": Policy(c, .3, near=NEAR1, near_low=lo, near_most=m) for lo in (.1, .2, .3, .5) for m in (1, 2, 4, 8)}
        compare(pol, "engine, cut 0.3")
    if what == "chance":
        pol = {f"engine, cut {x}": Policy(c, x, near=NEAR1) for x in cuts}
        for k in C.files:
            if not k.startswith("layer"): pol |= {f"{k}, cut {x}": Policy(C[k], x, near=NEAR1) for x in cuts}
        t = compare(pol, "engine, cut 0.3")
        for k in C.files:
            if not k.startswith("layer"): verdict(t, best(t, k + ", cut"), best(t, "engine"), k)
    if what == "stop":
        kind = sys.argv[4] if len(sys.argv) > 4 else ""; pol = {f"engine, cut {x}": Policy(c, x, near=NEAR1) for x in cuts}; seen = sorted(int(k.split()[1]) for k in C.files if k.startswith("layer") and k.count(",") == 0); G = lambda l: C[f"layer {l}{kind}"]
        pol |= {f"after layer {l}, start {x}, stop below {y}": Policy(c, x, most=7 if x < .15 else 5, near=NEAR1, stops=((l, G(l), y),)) for l in seen if 0 < l < 39 for x in (.1, .15, .2, .25, .3) for y in (.05, .1, .2, .3, .4)}
        some = [l for l in (10, 20, 30) if l in seen]; pol |= {f"after layers {some}, start {x}, stop below {y}": Policy(c, x, most=7 if x < .15 else 5, near=NEAR1, stops=tuple((l, G(l), y) for l in some)) for x in (.1, .15, .2, .25, .3) for y in (.05, .1, .2, .3, .4)}
        t = compare(pol, "engine, cut 0.3", quiet=True); b = best(t, "engine")
        for l in seen:
            if 0 < l < 39: verdict(t, best(t, f"after layer {l},"), b)
        verdict(t, best(t, "after layers"), b)
    if what == "names":
        pol = {"engine, cut 0.3": Policy(c, .3, near=NEAR1)}
        F_ = files(names_dir, "far+use"); N1 = tuple(x[None] for x in files(names_dir, "near1+far")); n2, n3 = files(names_dir, "near2+far"), files(names_dir, "near3+far"); N12 = tuple(np.stack([a[0], b]) for a, b in zip(N1, n2)); N123 = tuple(np.stack([a[0], b, d_]) for a, b, d_ in zip(N1, n2, n3))
        pol |= {f"better near names, from {lo}, {m} wait": Policy(c, .3, near=N1, near_low=lo, near_most=m) for lo in (.2, .3) for m in (2, 4)}
        pol |= {f"near names two ahead, from {lo}, {m} wait": Policy(c, .3, near=N12, near_low=lo, near_most=m) for lo in (.2, .3, .45) for m in (2, 4, 8)} | {f"near names three ahead, from {lo}, {m} wait": Policy(c, .3, near=N123, near_low=lo, near_most=m) for lo in (.3, .45) for m in (4, 8)}
        pol |= {f"far names, from {lo}, {m} wait": Policy(c, .3, near=N1, far=F_, far_low=lo, far_most=m) for lo in (.3, .45, .6, .75) for m in (4, 8, 16)}
        pol |= {f"next names, from {lo}, {m} wait": Policy(c, .3, near=N1, far=F_, nexts=True, next_low=lo, next_most=m) for lo in (.1, .2, .3, .45, .6) for m in (4, 8, 16)}
        t = compare(pol, "engine, cut 0.3")
        for h in ("better near", "near names two", "near names three", "far names", "next names"): verdict(t, best(t, h), "engine, cut 0.3", h)
