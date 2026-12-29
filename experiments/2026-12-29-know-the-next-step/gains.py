"""usage: gains.py WHAT [RIGHT.npz] [NAMES_DIR]    Replays, one request at a time. Choices are made on fold 0 and judged on folds 1 and 2; the tables show all three.
  base     the engine: its confidence, the running look-ahead with its chances; the cut that is best
  chance   a) the fitted chances of a draft in place of the confidence, each at its own best cut
  stop     rows that stop after a layer when what the layer shows makes them unlikely
  weigh    every layer weighs the rows anew: their chance as last seen against the experts that only they miss and the layers to come
  names    b) experts named before the step for its rows, and for the step after it
  evict    c) the same names, and the uses expected in the next tokens, in the choice of victims
  stack    names and expected uses on the eviction rule of the stack (STACK=1, the default; the tables above were made with r10's, STACK=0)
  all      d) everything together, one after the other, each with the limits that were best before it"""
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
        kind = sys.argv[4] if len(sys.argv) > 4 else ""; pol = {f"engine, cut {x}": Policy(c, x, near=NEAR1) for x in cuts}; seen = sorted(int(k.split()[1]) for k in C.files if k.startswith("layer") and k.split()[2:] == []); G = lambda l: C[f"layer {l}{kind}"]
        X, Y = (.1, .2, .25), (.15, .3); only = {int(v) for v in os.environ.get("LAYERS", "").split(",") if v}; seen = [l for l in seen if not only or l in only]; some = [t for t in ((8, 16), (14, 20), (8, 14, 20), (8, 12, 16, 20)) if set(t) <= set(seen)]
        pol |= {f"after layer {l}, start {x}, below {y}": Policy(c, x, most=7 if x < .15 else 5, near=NEAR1, stops=((l, G(l), y),)) for l in seen if 0 < l < 39 for x in X for y in Y}
        pol |= {f"after layers {t}, start {x}, below {y}": Policy(c, x, most=7 if x < .15 else 5, near=NEAR1, stops=tuple((l, G(l), y) for l in t)) for t in some for x in X for y in Y}
        t = compare(pol, "engine, cut 0.3", quiet=True, off=(0, 5)); b = best(t, "engine")
        for l in seen:
            if 0 < l < 39: verdict(t, best(t, f"after layer {l},"), b)
        for l in some: verdict(t, best(t, f"after layers {l},"), b)
    if what == "weigh":
        see = lambda t: tuple((l, C[f"layer {l}"]) for l in t); every = tuple(sorted(int(k.split()[1]) for k in C.files if k.startswith("layer") and len(k.split()) == 2 and int(k.split()[1]) <= 24)); say_ = {"nothing seen": (), "seen at 8, 16": (8, 16), f"seen at {len(every)} layers": every}
        pol = {f"engine, cut {x}": Policy(c, x, near=NEAR1) for x in (.2, .25, .3)} | {f"{n}, start {x}, miss {m}, layer {y}": Policy(c, x, most=7 if x < .15 else 5, near=NEAR1, sight=see(t), worth=50., per_miss=m, per_layer=y) for n, t in say_.items() for x in (.08, .15, .22) for m in (.4, .8) for y in (.2, .3)}
        t = compare(pol, "engine, cut 0.3", off=(0, 5)); b = best(t, "engine")
        for n in say_: verdict(t, best(t, n), b, n)
        n = best(t, f"seen at {len(every)}"); print("best:", n)
    if what == "nearer":
        n1, o1, n2 = (files(names_dir, t) for t in ("near1+fit", "near1+fit+old", "near2+fit")); one = tuple(x[None] for x in n1); old = tuple(x[None] for x in o1); two = tuple(np.stack([a, b]) for a, b in zip(n1, n2)); was2 = tuple(np.stack([a[0], b]) for a, b in zip(NEAR1, files(names_dir, "near2")))
        pol = {"engine, cut 0.3": Policy(c, .3, near=NEAR1)} | {f"{t}, from {lo}, {m} wait": Policy(c, .3, near=n_, near_low=lo, near_most=m) for t, n_ in (("as today", NEAR1), ("fitted", one), ("fitted and old", old), ("two ahead, not fitted", was2), ("two ahead, fitted", two)) for lo in (.1, .15, .2) for m in (1, 2)}
        t = compare(pol, "engine, cut 0.3")
        for h in ("as today", "fitted,", "fitted and old", "two ahead, not", "two ahead, fitted"): verdict(t, best(t, h), "engine, cut 0.3", h)
    if what == "ahead":  # while a layer waits: the layers after it on what is in memory, with names that are right in the share q ** depth of the rows' experts (or as measured: drops.py)
        two = tuple(np.stack([a, b]) for a, b in zip(files(names_dir, "near1+fit"), files(names_dir, "near2+fit"))); kw = dict(near=two, near_low=.1, near_most=1); x = R[:, :, :6].transpose(0, 2, 1, 3).astype(np.int16); rng = np.random.default_rng(0); DEEP = 8
        def right_in(q):
            e, p = [], []
            for d_ in range(DEEP): share = q ** (d_ + 1) if np.isscalar(q) else q[d_]; e.append(np.where(rng.random(x.shape) > share, rng.integers(0, E, x.shape).astype(np.int16), x)); p.append(np.full(x.shape, share, np.float32))
            return np.stack(e), np.stack(p)
        A = {str(q): right_in(q) for q in (1., .98, .95, .9)}; first = lambda a, n: tuple(v[:n] for v in a); pol = {"engine": Policy(c, .3, near=NEAR1), "fitted, two ahead": Policy(c, .3, **kw), "exact names, one ahead": Policy(c, .3, near=(x[None], np.ones((1, *x.shape), np.float32)), near_most=8)}
        pol |= {f"run ahead {n} layers, {q}, {m} wait, {g_} ms": Policy(c, .3, ahead=first(A[q], n), ahead_low=.3, ahead_most=m, ahead_gpu=g_, **kw) for q in A for n in (1, 2, 4, 8) for m, g_ in ((8, .1),)}
        pol |= {f"run ahead 8 layers, 0.95, {m} wait, {g_} ms": Policy(c, .3, ahead=A["0.95"], ahead_low=.3, ahead_most=m, ahead_gpu=g_, **kw) for m, g_ in ((4, .1), (16, .1), (8, .3), (8, .6))}
        compare(pol, "engine", off=(0, 5))
    if what == "depth":  # nothing fitted: how far ahead the run on what is in memory should go, if it may hold the layer up, and if it goes on from where it stopped. The names: right in the share q ** depth of the rows' experts, a wrong one is any expert
        two = tuple(np.stack([a, b]) for a, b in zip(files(names_dir, "near1"), files(names_dir, "near2"))); x = R[:, :, :6].transpose(0, 2, 1, 3).astype(np.int16); rng = np.random.default_rng(0); DEEP = 8; part = sys.argv[4]
        luck, any_ = rng.random((DEEP, *x.shape), dtype=np.float32), rng.integers(0, E, (DEEP, *x.shape), dtype=np.int16)
        def right_in(q, wrong=True): share = np.array([q ** (d_ + 1) for d_ in range(DEEP)], np.float32); e = np.where(luck > share[:, None, None, None, None], any_ if wrong else -1, x[None]); return e, np.where(e >= 0, share[:, None, None, None, None], 0).astype(np.float32)
        first = lambda a, n: tuple(v[:n] for v in a); exact = right_in(1.); pol = {"engine": Policy(c, .3, near=NEAR1)}; run_ = lambda a, n, **k: Policy(c, .3, near=NEAR1, ahead=first(a, n), ahead_low=.3, ahead_most=8, ahead_gpu=.1, **k)
        if part == "limits": pol |= {"no reads ahead": Policy(c, .3), "today's guess, two ahead": Policy(c, .3, near=two), "every expert in memory": Policy(c, .3, slots=L * E)} | {f"exact names at once, {n} ahead": Policy(c, .3, near=first(exact, n), near_most=m) for n, m in ((1, 8), (2, 8), (3, 8), (4, 16), (8, 32))}
        if part == "oracle":  # true names, known one, two, three, eight layers or a whole step before their use, all as soon as the routes of that layer are known; today's choice of victims
            true = (x, np.ones(x.shape, np.float32)); far = dict(far=true, far_low=.5, far_most=200)
            pol |= {"no reads ahead": Policy(c, .3), "every expert in memory": Policy(c, .3, slots=L * E)} | {f"true names, {n} ahead": Policy(c, .3, near=first(exact, n), near_most=64) for n in (1, 2, 3, 8)}
            pol |= {"true names of the whole step": Policy(c, .3, **far)} | {f"and of the next step, from layer {f_}": Policy(c, .3, known=True, next_low=.5, next_most=200, next_from=f_, **far) for f_ in (0, 20, 32)}
        if part == "uses":  # every request's own uses in the choice of victims (own), alone and with true names; MANY requests at once
            own_ = lambda g_, h: dict(own=(g_, h, 0.)); pol |= {f"own x {g_}, half {h}": Policy(c, .3, near=NEAR1, **own_(g_, h)) for g_, h in ((.2, 8.), (.5, 16.), (.5, 48.), (1., 48.))}
            pol |= {"every expert in memory": Policy(c, .3, slots=L * E), "true names, 1 ahead": Policy(c, .3, near=first(exact, 1), near_most=64), "true names, 2 ahead": Policy(c, .3, near=first(exact, 2), near_most=64), "own x 0.5, half 16, true names, 2 ahead": Policy(c, .3, near=first(exact, 2), near_most=64, **own_(.5, 16.))}
        if part == "half":  # the same between 16 and 48 rows
            pol |= {f"own x {g_}, half {h}": Policy(c, .3, near=NEAR1, own=(g_, h, 0.)) for g_, h in ((.5, 16.), (.5, 24.), (.5, 32.), (.35, 24.), (.7, 24.))}
        if part == "reads":  # where the bytes go, and the ceilings of better victims, better guesses, better drafts and more slots
            yes = np.where(np.arange(7) < ACC[:, None], 1, 0); near2 = dict(near=first(exact, 2), near_most=64); today = dict(near=NEAR1)
            pol |= {"perfect victims": Policy(c, .3, perfect=True, **today), "true names, 2 ahead": Policy(c, .3, **near2), "perfect victims, true names, 2 ahead": Policy(c, .3, perfect=True, **near2), "no unused guesses": Policy(c, .3, honest=True, **today)}
            pol |= {"no unused guesses, up to 8 wait": Policy(c, .3, honest=True, near_most=8, **today), "no guesses": Policy(c, .3), "no guesses, perfect victims": Policy(c, .3, perfect=True)}
            pol |= {"today's drafts without the wrong ones": Policy(np.where(yes, c, -20.), .3, **today), "all right drafts, no others": Policy(np.where(yes, 20., -20.), .3, **today), "all right drafts, perfect victims": Policy(np.where(yes, 20., -20.), .3, perfect=True, **today)}
            pol |= {f"{n} more slots": Policy(c, .3, slots=SLOTS + n, **today) for n in (100, 300, 600)}
        if part == "victims":  # the ceiling with this answer known, and rules without a fit: what was used once goes first; expected uses from the long-run counts and the pair weights; pair weights that rest on the whole answer
            now = dict(near=NEAR1); pol |= {"perfect victims": Policy(c, .3, perfect=True, **now), "perfect victims, this answer known": Policy(c, .3, perfect="answer", **now), "the same, true names, 2 ahead": Policy(c, .3, perfect="answer", near=first(exact, 2), near_most=64)}
            pol |= {f"used once and not for {n} steps goes first": Policy(c, .3, once=n, **now) for n in (1, 2, 4, 8, 16)}
            pol |= {f"rate x {g_}, stay {h}": Policy(c, .3, rate=g_, stay=h, **now) for g_, h in ((3., 0.), (10., 0.), (30., 0.), (100., 0.), (0., .5), (0., .8), (0., .9), (0., .95), (10., .9), (30., .9), (100., .9))}
        if part == "floor":  # own uses, with a least number for what most prompts use; MANY requests at once
            pol |= {f"own x 0.5, half 16, at least {f_}": Policy(c, .3, near=NEAR1, own=(.5, 16., 0.), floor=f_) for f_ in (0., .1, .25, .5, 1., 2.)}
        if part == "common":  # what a share of the recent prompts used counts with at least so many uses, with the shared score and with own uses; MANY requests at once
            pol |= {f"in {a} of the prompts: {n} uses": Policy(c, .3, near=NEAR1, common=(a, n)) for a, n in ((.25, 1.), (.25, 2.), (.25, 4.), (.25, 8.), (.5, 2.), (.5, 4.), (.12, 2.))}
            if MANY > 1: pol |= {f"own x 0.5, half 24, in {a} of the prompts: {n} uses": Policy(c, .3, near=NEAR1, own=(.5, 24., 0.), floor=1., common=(a, n)) for a, n in ((2., 0.), (.25, .25), (.25, .5), (.25, 1.), (.25, 2.), (.5, 1.))}
        if part == "coming":  # the next prompt's uses as so many past ones, with the shared score and with own uses; the constant forms beside it
            own_ = dict(own=(.5, 24., 0.)); now = dict(near=NEAR1)
            pol |= {f"coming x {x_}": Policy(c, .3, coming=x_, **now) for x_ in (.3, 1., 3.)} | {"in 0.25 of the prompts: 2 uses": Policy(c, .3, common=(.25, 2.), **now)}
            if MANY > 1: pol |= {f"own uses, coming x {x_}": Policy(c, .3, coming=x_, **own_, **now) for x_ in (0., .1, .3, 1., 3.)} | {f"own uses, held at least {f_}": Policy(c, .3, floor=f_, **own_, **now) for f_ in (.01, .02, .04)}
        if part == "meet":  # own uses and the hold for prompts together: how much decode is left at an equal first token
            o = dict(near=NEAR1, own=(.5, 24., 0.)); pol |= {"own uses": Policy(c, .3, **o)} | {f"own uses, held at least {f_} from {h} of the prompts": Policy(c, .3, floor=f_, hold=h, **o) for f_, h in ((.05, .75), (.07, .75), (.05, .9), (.1, .9), (.3, .9), (.1, .97), (.3, .97))} | {f"own uses, coming x {x_}": Policy(c, .3, coming=x_, **o) for x_ in (.01, .03)} | {f"own uses, held at least {f_}, halved every {n_} steps": Policy(c, .3, floor=f_, fade=n_, **o) for f_, n_ in ((.1, 16), (.3, 8), (.3, 16), (1., 8))}
        if part == "price":  # experts read before first tokens against those in answers: the share and the weight of what is held for prompts, or a least weight for all
            now = dict(near=NEAR1); pol |= {"nothing held": Policy(c, .3, weight=0., **now)} | {f"held from {h} of the prompts at {w:.3f}": Policy(c, .3, hold=h, weight=w, **now) for h, w in ((.75, 1 / 3), (.75, 1.), (.5, 1 / 12), (.5, 1 / 6), (.5, 1 / 3), (.25, 1 / 12), (.25, 1 / 6))} | {f"every weight at least {w:.3f}": Policy(c, .3, least=w, **now) for w in (1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4)}
        if part == "sure":  # today's look-ahead, one and two layers ahead (the routers of the coming layers on this layer's input): read from which chance on, how many wait; and what is left if every wrong name were known as wrong
            for d_, n_ in ((1, NEAR1), (2, two)): pol |= {f"{d_} ahead, from {lo}, {m} wait": Policy(c, .3, near=n_, near_low=lo, near_most=m) for lo, m in ((.1, 2), (.2, 2), (.3, 2), (.2, 64), (.3, 64), (.5, 64), (.7, 64), (.9, 64))} | {f"{d_} ahead, only right ones, from {lo}": Policy(c, .3, near=n_, near_low=lo, near_most=64, honest=True) for lo in (.02, .2)}
        if part == "rate":  # the next prompt's uses from the rate in the recent prompts' rows, not from the share of prompts
            pol |= {f"coming x {x_}, {'rate' if a else 'share'}": Policy(c, .3, near=NEAR1, coming=x_, asks=a) for x_ in (.3, 1.) for a in (0, 20)}
        if part == "stay":  # do pair weights over several steps, names two layers ahead and own uses add up?
            o = dict(own=(.5, 24., 0.)) if MANY > 1 else {}; pol |= ({"own uses": Policy(c, .3, near=NEAR1, **o)} if o else {}) | {f"weights over steps x {x_}": Policy(c, .3, near=NEAR1, stay=x_, **o) for x_ in (.8, .9)} | {"two ahead, from 0.3": Policy(c, .3, near=two, near_low=.3, **o), "both, 0.9": Policy(c, .3, near=two, near_low=.3, stay=.9, **o)}
        if part == "pack":  # experts that take fewer bytes: on the drive, unpacked on arrival; in memory, as more slots, if the kernels read the packed form; both
            now = dict(near=NEAR1); less = (.05, .1, .15, .2); pol |= {f"{x_:.0%} less on the drive, unpacked in {u} ms": Policy(c, .3, size=1 - x_, unpack=u, **now) for u in (0., .1, .3) for x_ in less}
            pol |= {f"{x_:.0%} less in memory": Policy(c, .3, slots=int(SLOTS / (1 - x_)), **now) for x_ in less} | {f"{x_:.0%} less in both": Policy(c, .3, size=1 - x_, slots=int(SLOTS / (1 - x_)), **now) for x_ in less}
        if part == "packed":  # the sizes measured on real weights: 7.5% less with a start position for every 256 weights, unpacked on the GPU; 8.6% less as one stream, unpacked by the CPU's cores
            now = dict(near=NEAR1); pol |= {f"{x_:.1%} less on the drive, unpacked in {u} ms": Policy(c, .3, size=1 - x_, unpack=u, **now) for x_, u in ((.075, 0.), (.075, .05), (.075, .1), (.075, .2), (.086, .2), (.086, .3), (.046, .1))}
        if part == "verdict":  # a run to the end on what is in memory tells, by the time the step has reached a layer, which drafts are right: a right one is taken for right in the share q of the cases, a wrong one for wrong. More drafts pay then as well
            luck_ = np.random.default_rng(1).random((len(ACC), 7)); isright = np.arange(1, 8)[None] <= np.asarray(ACC)[:, None]; said = lambda q: np.where(isright == (luck_ < q), 9., -9.)
            pol |= {f"cut {cut_}, up to {m} drafts": Policy(c, cut_, most=m, near=NEAR1) for cut_, m in ((.2, 5), (.1, 7))} | {f"told at layer {l_}, {q} right, cut {cut_}, up to {m} drafts": Policy(c, cut_, most=m, near=NEAR1, stops=((l_, said(q), .5),)) for l_, q, cut_, m in ((0, 1., .3, 5), (10, 1., .3, 5), (20, 1., .3, 5), (10, .95, .3, 5), (20, .95, .3, 5), (10, .9, .3, 5), (0, 1., .1, 7), (10, 1., .1, 7), (20, 1., .1, 7), (10, .95, .1, 7), (10, .95, .2, 5))}
        if part == "cut":  # how sure a draft has to be, by the number of requests; own uses in the fading form as well
            pol |= {f"drafts from {x_}, up to {m_}": Policy(c, x_, most=m_, near=NEAR1) for x_ in (.2, .25, .35, .4, .5, .6, .7) for m_ in (5,)} | {f"drafts from {x_}, up to 7": Policy(c, x_, most=7, near=NEAR1) for x_ in (.3, .4, .5)}
        if part == "unpack":  # the GPU unpacks the pieces as they arrive, once the layer's kernels for the experts in memory are done: measured 0.26 ms an expert for 6.9% less, 0.35 ms for 8.3%
            now = dict(near=NEAR1); pol |= {"6.9% less, nothing to unpack": Policy(c, .3, size=.931, **now), "as many bytes, 0.0001 ms": Policy(c, .3, gpu_unpack=1e-4, **now)}
            pol |= {f"{x_:.1%} less, {u} ms of the GPU, from {k_} missing": Policy(c, .3, size=1 - x_, gpu_unpack=u, pack_from=k_, **now) for x_, u, k_ in ((.069, .26, 1), (.073, .26, 1), (.083, .35, 1), (.088, .58, 1), (.069, .26, 2), (.083, .35, 2), (.069, .26, 3))}
        if part == "judge":  # as verdict, but the verdict is weighed against the draft's own chance: with one that is correct in the share q its log odds move by log(q / (1 - q)), and the row ends below ``low``. sure: only drafts below that chance are judged, the others count as right
            luck_ = np.random.default_rng(1).random((len(ACC), 7)); isright = np.arange(1, 8)[None] <= np.asarray(ACC)[:, None]; said = lambda q: c + np.where(isright == (luck_ < q), 1, -1) * np.log(q / (1 - q)); only = lambda q, sure: np.where(sig(c) >= sure, 9., np.where(isright == (luck_ < q), 9., -9.))
            pol |= {f"weighed, layer {l_}, {q} right, start {cut_}, below {low}": Policy(c, cut_, most=5 if cut_ > .2 else 7, near=NEAR1, stops=((l_, said(q), low),)) for l_ in (10, 20) for q in (.95, .9, .8) for cut_, low in ((.3, .15), (.3, .3), (.2, .3))}
            pol |= {f"only below {sure}, layer 10, {q} right": Policy(c, .3, near=NEAR1, stops=((10, only(q, sure), .5),)) for sure in (.98, .9, .8) for q in (.95, .9)}
        if part == "two":  # names two layers ahead as well; the second router's 0.010 ms a layer (0.02 with several requests) are in it; with own uses in the fading form
            now = dict(own=(.5, 24., 0.), ramp=192) if MANY > 1 else {}; cost = .02 if MANY > 1 else .01; pol |= ({"own uses, fading": Policy(c, .3, near=NEAR1, **now)} if now else {}) | {f"two ahead, from {lo}, {m} wait": Policy(c, .3, near=two, near_low=lo, near_most=m, gpu=cost, **now) for lo in (.2, .3, .4, .5, .6) for m in (1, 2)}
        if part == "row":  # own uses from two requests on, with a least count for what most prompts use; one request: the same count on top of the shared score. MANY requests; JOIN=0: they start together
            o = dict(near=NEAR1) | (dict(own=(.5, 24., 0.)) if MANY > 1 else {}); pol |= ({"own uses": Policy(c, .3, **o)} if MANY > 1 else {}) | {f"held at least {f_} from {h} of the prompts": Policy(c, .3, floor=f_, hold_own=h, **o) for f_, h in ((.3, .9), (.2, .9), (.5, .9), (1., .9), (.3, .8), (.3, .85), (.3, .95))}
        if part == "idle":  # reads in the pause before every question: today's list and one by the rate in the rows of recent prompts
            now = dict(near=NEAR1); pol |= {"today's list in the pause": Policy(c, .3, idle=(0, .5, 16, .25), **now)} | {f"rate, {r} rows, from {lo}, {m} a layer, keep {k}": Policy(c, .3, idle=(r, lo, m, k), **now) for r, lo, m, k in ((20, .3, 64, .2), (20, .3, 16, .2), (20, .5, 64, .3), (20, .2, 64, .15), (40, .3, 64, .2), (10, .3, 64, .2))}
            pol |= {f"share, from {lo}, {m} a layer, keep {k}": Policy(c, .3, idle=(0, lo, m, k), **now) for lo, m, k in ((.5, 64, .25), (.3, 64, .2), (.3, 64, .3))}
        if part == "idle04":  # the lists between which the pause's rule is chosen, for both shapes
            now = dict(near=NEAR1); pol |= {"today's list in the pause": Policy(c, .3, idle=(0, .5, 16, .25), **now), "share from 0.3, keep 0.2": Policy(c, .3, idle=(0, .3, 64, .2), **now), "share from 0.4, keep 0.2": Policy(c, .3, idle=(0, .4, 64, .2), **now), "mean from 0.3, keep 0.2": Policy(c, .3, idle=(20, .3, 64, .2, 1), **now), "mean from 0.4, keep 0.2": Policy(c, .3, idle=(20, .4, 64, .2, 1), **now)}
        if part == "idlemean":  # the same with the mean of the chance and the share
            now = dict(near=NEAR1); pol |= {"today's list in the pause": Policy(c, .3, idle=(0, .5, 16, .25), **now)} | {f"mean of both, {r} rows, from {lo}, {m} a layer, keep {k}": Policy(c, .3, idle=(r, lo, m, k, 1), **now) for r, lo, m, k in ((20, .3, 64, .2), (20, .2, 64, .15), (20, .4, 64, .25), (20, .3, 32, .2))}
        if part == "first":  # the first layers, named before the step: by the token's own past (token_names.py), and by true names as the limit
            now = dict(near=NEAR1); T = files(names_dir, "table"); x = R[:, :, :6, :6].transpose(0, 2, 1, 3).astype(np.int64); true = (x, np.ones(x.shape, np.float32)); PRE = dict(pre_most=200, **now)
            pol |= {f"true names, layers 0 to {n - 1}, {a} and {b} ms before": Policy(c, .3, far=true, pre_low=.5, pre_layers=n, pre_first=a, pre_rest=b, **PRE) for n, a, b in ((1, 0., 0.), (1, 4., 0.), (1, 20., 20.), (4, 0., 0.), (4, 4., 0.), (4, 20., 20.))}
            pol |= {f"token's past, layers 0 to {n - 1}, from {lo}, {a} and {b} ms before": Policy(c, .3, far=T, pre_low=lo, pre_layers=n, pre_first=a, pre_rest=b, **PRE) for n, lo, a, b in ((1, .2, 4., 0.), (1, .35, 4., 0.), (2, .2, 4., 0.), (4, .1, 4., 0.), (4, .2, 4., 0.), (4, .2, 0., 0.), (4, .2, 4., 2.), (4, .35, 4., 0.), (4, .5, 4., 0.), (10, .35, 4., 0.), (40, .35, 4., 0.), (40, .5, 4., 0.))}
        if part == "wave":  # the drafts that are not verified run behind the step on what is in memory: what the names of their experts are worth for the next step
            now = dict(near=NEAR1); ref = [f_ for f_ in (0, 20)]
            pol |= {f"the next step's true names, from layer {f_}": Policy(c, .3, known=True, next_low=.5, next_most=200, next_from=f_, **now) for f_ in ref}
            pol |= {f"{b_} drafts behind, right ones only, {m} wait": Policy(c, .3, known="drafts sorted", behind=b_, next_low=.5, next_most=m, **now) for b_, m in ((1, 200), (7, 200))}
            pol |= {f"{b_} drafts behind, from {lo}, {m} wait, from layer {f_}": Policy(c, .3, known="drafts", behind=b_, next_low=lo, next_most=m, next_from=f_, **now) for b_, lo, m, f_ in ((1, .1, 2, 0), (1, .2, 2, 0), (1, .3, 2, 0), (7, .1, 2, 0), (7, .2, 2, 0), (7, .2, 8, 0), (7, .2, 2, 20), (7, .3, 200, 0))}
        if part == "fade":  # several requests: the common score fades out as a request gets rows
            now = dict(near=NEAR1, own=(.5, 24., 0.)); pol |= {"own uses": Policy(c, .3, **now), "own uses x 0.25, common x 1": Policy(c, .3, near=NEAR1, own=(.25, 24., 1.))} | {f"common fades, {r} rows": Policy(c, .3, ramp=r, **now) for r in (48, 96, 192, 384)}
        if part == "layers":  # more slots for the layers whose experts come back soon after they left
            pol |= {f"{a} for each back within {n} steps": Policy(c, .3, near=NEAR1, layers=(a, n)) for n in (2, 4, 8, 16) for a in (.02, .05, .15)}
        if part == "past":  # what past answers used, for the victims: all alike, by likeness, and this answer's own shares as an oracle
            now = dict(near=NEAR1); pol |= {f"{t} x {g_}": Policy(c, .3, past=(g_, w, h, s_), **now) for t, w, h, s_, gs in (("this answer's own", "self", 0, 0., (10., 30., 100.)), ("before, half 30", "before", 30, 0., (3., 10., 30., 100.)), ("before, by likeness 2", "before", 0, 2., (10., 30.)), ("others", "others", 0, 0., (10., 30.)), ("others, by likeness 1", "others", 0, 1., (10., 30.)), ("others, by likeness 2", "others", 0, 2., (10., 30., 100.)), ("others, by likeness 4", "others", 0, 4., (10., 30.)), ("the other kind", "other kind", 0, 0., (10., 30.)), ("the other kind, by likeness 2", "other kind", 0, 2., (10., 30.)), ("10 others, by likeness 2", 10, 0, 2., (10., 30.)), ("30 others, by likeness 2", 30, 0, 2., (10., 30.))) for g_ in gs}
        if part == "guard":  # names that only protect from eviction, and names with errors, two layers ahead, all at once
            now = dict(near=NEAR1); pol |= {f"true names, {t}, protect only": Policy(c, .3, perfect="answer", horizon=h, **now) for t, h in (("2 layers", 2), ("8 layers", 8), ("a step", 40), ("2 steps", 80), ("4 steps", 160))}
            for q in (1., .95, .9):
                for w in ((True, False) if q < 1 else (True,)): a = dict(near=first(right_in(q, w), 2), near_most=64); t = f"names {q} right" + ("" if q == 1 else ", wrong ones read" if w else ", wrong ones not read"); pol |= {t: Policy(c, .3, **a), t + ", fair victims": Policy(c, .3, perfect="answer", **a), t + ", protected 2 layers": Policy(c, .3, perfect="answer", horizon=2, **a)}
        if part == "chain":
            for q in (1., .98, .95, .9): a = right_in(q); pol |= {f"right {q}, {n} deep, {'goes on' if k else 'anew'}, holds up {h}": run_(a, n, ahead_hold=h, ahead_keep=k) for n in (1, 2, 3, 5, 8) for k, h in ((0, 0.), (1, 0.), (0, .6))}
        if part == "wrong": pol |= {f"right {q}, {n} deep, {'with' if w else 'without'} the wrong ones": run_(right_in(q, w), n) for q in (.98, .95, .9) for n in (1, 2, 3) for w in (True, False)}
        if part == "after": aft = tuple(v[None] for v in files(names_dir, "near1+after")); pol |= {f"estimated names, from {lo}, {m} wait, {g_} ms, holds up {h}": Policy(c, .3, near=NEAR1, ahead=aft, ahead_low=lo, ahead_most=m, ahead_gpu=g_, ahead_hold=h) for lo in (.2, .4) for m in (4, 8) for g_, h in ((.1, 0.), (.3, 0.), (.1, .3), (.1, .6), (.1, 1.2))}
        compare(pol, "engine", off=(0, 5), workers=int(os.environ.get("WORKERS", 10)))
    if what == "stack":  # names and expected uses on the stack's rule (STACK=1), alone and together
        two = tuple(np.stack([a, b]) for a, b in zip(files(names_dir, "near1+fit"), files(names_dir, "near2+fit"))); kw = dict(near=two, near_low=.1, near_most=1); counts, soon = (np.load(f"{names_dir}/{t}.npy", mmap_mode="r") for t in ("soon-counts", "soon"))
        pol = {"engine": Policy(c, .3, near=NEAR1), "no reads ahead": Policy(c, .3)} | {f"cut {x}": Policy(c, x, near=NEAR1) for x in (.2, .25, .35)} | {f"fitted, two ahead, {m} wait": Policy(c, .3, **(kw | dict(near_most=m))) for m in (1, 2)}
        pol |= {f"counts {g_}": Policy(c, .3, near=NEAR1, soon=counts, g_soon=g_) for g_ in (3., 10., 30., 100.)} | {f"states {g_}": Policy(c, .3, near=NEAR1, soon=soon, g_soon=g_) for g_ in (10., 30.)} | {f"both {g_}": Policy(c, .3, soon=counts, g_soon=g_, **kw) for g_ in (10., 30.)}
        t = compare(pol, "engine")
        for h in ("cut", "fitted", "counts", "states", "both"): verdict(t, best(t, h), "engine", h)
    if what == "after":  # as "ahead", with the names that partial.py estimates for one layer after a layer that waits
        two = tuple(np.stack([a, b]) for a, b in zip(files(names_dir, "near1+fit"), files(names_dir, "near2+fit"))); kw = dict(near=two, near_low=.1, near_most=1); aft = tuple(v[None] for v in files(names_dir, "near1+after")); counts = np.load(f"{names_dir}/soon-counts.npy", mmap_mode="r")
        pol = {"engine": Policy(c, .3, near=NEAR1), "fitted, two ahead": Policy(c, .3, **kw)} | {f"after, from {lo}, {m} wait, {g_} ms": Policy(c, .3, ahead=aft, ahead_low=lo, ahead_most=m, ahead_gpu=g_, **kw) for lo in (.1, .2, .4) for m in (2, 8) for g_ in (.1, .3)}
        pol |= {"fitted, two ahead, counts 10": Policy(c, .3, soon=counts, g_soon=10., **kw), "after, counts 10": Policy(c, .3, ahead=aft, ahead_low=.2, ahead_most=8, ahead_gpu=.1, soon=counts, g_soon=10., **kw)}
        t = compare(pol, "engine"); verdict(t, best(t, "after, from"), "engine", "after"); verdict(t, best(t, "after, from"), "fitted, two ahead", "after")
    if what == "own":  # c) without a fit: every request's own uses with its own pair weights
        pol = {"engine": Policy(c, .3, near=NEAR1)} | {f"own x {g_}, half {h}, common x {k}": Policy(c, .3, near=NEAR1, own=(g_, h, k)) for g_, h, k in ((.2, 8., 0.), (.5, 4., 0.), (.5, 8., 0.), (.5, 16., 0.), (.5, 48., 0.), (1., 16., 0.), (1., 128., 0.), (.5, 16., .1), (.5, 16., .3), (1., 128., .3), (1., 128., 1.), (3., 128., 1.))}
        load = lambda t: np.load(f"{names_dir}/{t}.npy", mmap_mode="r"); two = tuple(np.stack([a, b]) for a, b in zip(files(names_dir, "near1+fit"), files(names_dir, "near2+fit")))
        pol |= {f"own x 0.5, half 16, {t} x {g_}": Policy(c, .3, near=NEAR1, own=(.5, 16., 0.), soon=load(t), g_soon=g_) for t in ("small-live-32", "small-live-states-32", "soon-counts", "soon") for g_ in (1., 4.)} | {"own x 0.5, half 16, fitted look-ahead": Policy(c, .3, near=two, near_low=.1, near_most=1, own=(.5, 16., 0.))}
        t = compare(pol, "engine", off=(0, 5)); verdict(t, best(t, "own"), "engine")
    if what == "several":  # c) the same for other numbers of requests: MANY, JOIN
        soon = np.load(f"{names_dir}/soon.npy", mmap_mode="r"); two = tuple(np.stack([a, b]) for a, b in zip(files(names_dir, "near1+fit"), files(names_dir, "near2+fit"))); kw = dict(near=two, near_low=.1, near_most=1)
        pol = {"engine": Policy(c, .3, near=NEAR1)} | {f"own x {g_}, half {h}": Policy(c, .3, near=NEAR1, own=(g_, h, 0.)) for g_, h in ((.5, 16.), (.5, 48.), (1., 48.))}
        pol |= {"fitted look-ahead": Policy(c, .3, **kw), "own x 0.5, half 48, fitted look-ahead": Policy(c, .3, own=(.5, 48., 0.), **kw), "states x 30": Policy(c, .3, near=NEAR1, soon=soon, g_soon=30.), "own x 0.5, half 48, states x 1": Policy(c, .3, near=NEAR1, own=(.5, 48., 0.), soon=soon, g_soon=1.)}
        compare(pol, "engine", off=(0, 5))
    if what == "counts":  # c) expected uses in the choice of victims, by where the chance comes from
        load = lambda t: np.load(f"{names_dir}/{t}.npy", mmap_mode="r"); tags = sys.argv[4].split(",") if len(sys.argv) > 4 else sorted(f[:-4] for f in os.listdir(names_dir) if f.startswith("free-")); pol = {"engine": Policy(c, .3, near=NEAR1)}
        for tag in ["soon-counts", "soon"] + tags: soon = load(tag); pol |= {f"{tag} x {g_}": Policy(c, .3, near=NEAR1, soon=soon, g_soon=g_) for g_ in (10., 30.)}
        t = compare(pol, "engine", off=(0, 5))
    if what == "sum":  # the names from the sum that is known (partial.py), on the stack's rule: in every layer, before the next attention
        get = lambda *t: tuple(np.stack(v) for v in zip(*(files(names_dir, k) for k in t))); two = get("near1+fit", "near2+fit"); one = get("near1+fit"); s1, s2, aft = get("near1+sum"), get("near1+sum", "near2+sum"), get("near1+after"); kw = dict(near=two, near_low=.1, near_most=1)
        pol = {"engine": Policy(c, .3, near=NEAR1), "fitted, two ahead": Policy(c, .3, **kw)}
        pol |= {f"sum, {d}, {m} wait from {lo}, {g_} ms": Policy(c, .3, ahead=a, ahead_low=lo, ahead_most=m, ahead_gpu=g_, ahead_early=.6, **k_) for d, a, k_ in (("after the fit", s1, kw), ("two ahead after the fit", s2, kw), ("two ahead alone", s2, {})) for m in (1, 2, 4) for lo in (.1, .2) for g_ in (.05,)}
        pol |= {f"sum, two ahead after the fit, 2 wait from .1, {g_} ms": Policy(c, .3, ahead=s2, ahead_low=.1, ahead_most=2, ahead_gpu=g_, ahead_early=.6, **kw) for g_ in (0., .1, .2)}
        pol |= {f"after attention, {m} wait from {lo}, {g_} ms": Policy(c, .3, ahead=aft, ahead_low=lo, ahead_most=m, ahead_gpu=g_, **kw) for m in (2, 4) for lo in (.1, .3) for g_ in (.6, 1.2)}
        t = compare(pol, "engine", off=(0, 5))
        for h in ("fitted", "sum, after", "sum, two ahead after", "sum, two ahead alone", "after attention"): verdict(t, best(t, h), "engine", h)
    if what == "names":
        pol = {"engine, cut 0.3": Policy(c, .3, near=NEAR1)}
        F_ = files(names_dir, "far+use"); N1 = tuple(x[None] for x in files(names_dir, "near1+far")); n2, n3 = files(names_dir, "near2+far"), files(names_dir, "near3+far"); N12 = tuple(np.stack([a[0], b]) for a, b in zip(N1, n2)); N123 = tuple(np.stack([a[0], b, d_]) for a, b, d_ in zip(N1, n2, n3))
        pol |= {f"better near names, from {lo}, {m} wait": Policy(c, .3, near=N1, near_low=lo, near_most=m) for lo in (.2, .3) for m in (2, 4)}
        pol |= {f"near names two ahead, from {lo}, {m} wait": Policy(c, .3, near=N12, near_low=lo, near_most=m) for lo in (.2, .3, .45) for m in (2, 4, 8)} | {f"near names three ahead, from {lo}, {m} wait": Policy(c, .3, near=N123, near_low=lo, near_most=m) for lo in (.3, .45) for m in (4, 8)}
        pol |= {f"far names, from {lo}, {m} wait": Policy(c, .3, near=N1, far=F_, far_low=lo, far_most=m) for lo in (.3, .45, .6, .75) for m in (4, 8, 16)}
        pol |= {f"next names, from {lo}, {m} wait": Policy(c, .3, near=N1, far=F_, nexts=True, next_low=lo, next_most=m) for lo in (.1, .2, .3, .45, .6) for m in (4, 8, 16)}
        t = compare(pol, "engine, cut 0.3")
        for h in ("better near", "near names two", "near names three", "far names", "next names"): verdict(t, best(t, h), "engine, cut 0.3", h)
    F_ = lambda: files(names_dir, "far+use"); N1 = lambda: tuple(x[None] for x in files(names_dir, "near1+far"))
    if what == "evict":
        dense = np.load(f"{names_dir}/far+use-all.npy", mmap_mode="r"); pol = {"engine, cut 0.3": Policy(c, .3, near=NEAR1)} | {f"named rows count {g_}": Policy(c, .3, near=NEAR1, need=dense, g_now=g_) for g_ in (1., 4., 16.)}
        for tag in ("soon-counts", "soon"): soon = np.load(f"{names_dir}/{tag}.npy", mmap_mode="r"); pol |= {f"{tag} counts {g_}": Policy(c, .3, near=NEAR1, soon=soon, g_soon=g_) for g_ in (3., 10., 30., 100.)}
        pol |= {f"both, {a}, {b}": Policy(c, .3, near=NEAR1, need=dense, g_now=a, soon=soon, g_soon=b) for a in (16.,) for b in (10., 30.)}
        t = compare(pol, "engine, cut 0.3")
        for h in ("named rows", "soon-counts", "soon counts", "both"): verdict(t, best(t, h), "engine, cut 0.3", h)
    if what == "all":
        chance, kind = sys.argv[4], sys.argv[5]; G = C[chance]; some = [l for l in (5, 10, 15, 20, 25) if f"layer {l}{kind}" in C.files]; dense = np.load(f"{names_dir}/far+use-all.npy", mmap_mode="r"); soon = np.load(f"{names_dir}/soon.npy", mmap_mode="r")
        n1, far = N1(), F_(); kw, chain = dict(near=NEAR1), []
        def turn(name, grid, chance_, **now):
            """Tries a grid on fold 0 on top of what is kept, keeps its best."""
            pol = {"before": Policy(*turn.at[0], **turn.at[1])} | {f"{name} {a}": Policy(*a_, **k_) for a, (a_, k_) in grid.items()}; t = compare(pol, "before", quiet=True); b = best(t, name); verdict(t, b, "before", name); s = grid[b[len(name) + 1:]]
            if t[b][3] > 0: turn.at = s
            chain.append(Policy(*turn.at[0], **turn.at[1]))
        turn.at = ((c, .3), dict(near=NEAR1)); first = Policy(c, .3, near=NEAR1)
        turn("cut", {str(x): ((c, x), kw) for x in cuts}, c)
        turn("chance", {str(x): ((G, x), kw) for x in cuts}, G)
        turn("better near names", {f"{lo} {m}": (turn.at[0], turn.at[1] | dict(near=n1, near_low=lo, near_most=m)) for lo in (.15, .2, .3) for m in (2, 4)}, G)
        turn("stops", {f"{ls} {x} {y}": ((G, x, 7 if x < .15 else 5, tuple((l, C[f"layer {l}{kind}"], y) for l in ls)), turn.at[1]) for ls in [(l,) for l in some] + [tuple(some)] for x in (.1, .15, .2, .25, .3) for y in (.1, .2, .3, .4)}, G)
        turn("far names", {f"{lo} {m}": (turn.at[0], turn.at[1] | dict(far=far, far_low=lo, far_most=m)) for lo in (.3, .45, .6, .75) for m in (4, 8, 16)}, G)
        turn("next names", {f"{lo} {m} {f}": (turn.at[0], turn.at[1] | dict(far=far, nexts=True, next_low=lo, next_most=m, next_from=f)) for lo in (.1, .2, .35, .5) for m in (8, 24) for f in (0, 30)}, G)
        turn("evict", {f"{a} {b}": (turn.at[0], turn.at[1] | dict(need=dense, soon=soon, g_now=a, g_soon=b)) for a in (0., 4.) for b in (0., 3., 10.) if a or b}, G)
        t = compare({"engine": first} | {f"{i}": p for i, p in enumerate(chain)}, "engine", off=(0, 2, 4, 6, 8, 10)); print("kept in the end:", turn.at[0][1:2], [(l, y) for l, _, y in (turn.at[0][3] if len(turn.at[0]) > 3 else ())], {k: v for k, v in turn.at[1].items() if isinstance(v, (int, float, bool))}); verdict(t, str(len(chain) - 1), "engine", "all together")
