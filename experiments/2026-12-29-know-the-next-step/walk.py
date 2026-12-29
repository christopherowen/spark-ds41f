"""The recorded answers walked with a policy, one request at a time, prompt after prompt, through sim.py. Also the parts that every study uses: the base, the score, and running many at once."""
import importlib.util, sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from text import *
import sim
from sim import *
_h = Path(__file__).resolve().parents[2] / "packages/spark_ds41/spark_ds41/expert_slots/hotlist.py"
spec = importlib.util.spec_from_file_location("hotlist", _h); hot = importlib.util.module_from_spec(spec); spec.loader.exec_module(hot)
HOT = np.stack([np.argsort(-hot.load_expert_hotlist(E)[l], kind="stable") for l in range(L)]).astype(np.int32)
R = routes.astype(np.int64)
PRE = {}
for k in z.files:
    if k.startswith("pre_"): v = z[k]; PRE.setdefault(int(v[0]), []).append((int(k[4:]), int(v[1]), v[2:].astype(np.int64)))
PRE = {i: [(l, x) for _, l, x in sorted(v, key=lambda a: a[0])] for i, v in PRE.items()}
PROMPT = {int(k[7:]): z[k].astype(np.int64)[:, :, :6] for k in z.files if k.startswith("prompt_")}
ANSWERS = []  # (request, first position, positions)
for i in sorted(set(ask)):
    x = np.flatnonzero(ask == i); m = 1
    while m < len(x) and follows[x[m - 1]]: m += 1
    if m >= 48: ANSWERS.append((int(i), int(x[0]), m))
ACC = right.cumsum(1).max(1)  # drafts that are right in a row
SLOTS = 5640
WORTH, LOOK = PAR.index("worth"), np.ones((1, L)); ROWS_NEED, NONE = 6, np.zeros((1, L, E), np.uint8)
sig = lambda x: 1 / (1 + np.exp(-x))

class Policy:
    """What is verified, where rows stop, and what is read ahead. chance: [position, 7] log odds of each draft; cut: the least survival that is verified; most: drafts a step.
    stops: ((layer, [position, 7] log odds seen there, cut), ...): after that layer a row whose survival is below the cut runs no further.
    near: (experts, chances) of the running look-ahead [distance, position, row, 40, K]; far: names made before the step [position, row, 40, K]; nexts: use far's names also for drafts that are not verified.
    need: [position, row, 40, 384] chances x 255 of every expert for every row; soon: [position, 40, 384] of its use in the next tokens; g_now, g_soon: how many past uses such a one is worth when a victim is chosen.
    sight: ((layer, [position, 7] log odds seen there), ...), with worth > 0: every layer weighs the rows anew (sim.weigh_rows).
    ahead: [position, row, 40, K] names from running the next layer on a partial result while this one waits (sim.step, ahead_low)."""
    def __init__(s, chance, cut=.3, most=5, stops=(), near=None, far=None, nexts=False, slots=SLOTS, K=24, need=None, soon=None, g_now=0., g_soon=0., sight=(), ahead=None, **par):
        s.chance, s.cut, s.most, s.stops, s.near, s.far, s.nexts, s.slots, s.K, s.need, s.soon, s.g_now, s.g_soon, s.sight, s.ahead = chance, cut, most, stops, near, far, nexts, slots, K, need, soon, g_now, g_soon, sight, ahead
        s.par = dict(window=8, near_low=.2, near_most=2, far_low=9., far_most=0, next_low=9., next_most=0, next_from=0, gpu=0., extra=0., worth=0., per_miss=1., per_layer=.3, stop_from=0, rows_run=0, ahead_low=9., ahead_most=8, ahead_gpu=.6) | par
def survival(lo, p, m): return np.cumprod(sig(lo[p, :m].astype(float)))

def walk(pol, off=0, each=None):
    """Per answer: tokens, steps, drafts verified, accepted, then STAT, MiB read, ms in which the drive stands still between needed reads."""
    pool = new_pool(pol.slots, HOT); d = new_drive(); rd = new_reads(pol.slots); queue = np.zeros((256, 3)); nq = 0; par = np.array([float(pol.par[k]) for k in PAR]); out = []
    seen = np.zeros(E, np.uint8); missv = np.empty(6 * 64, np.int64); prot = np.zeros(pol.slots, np.uint8); ne, np_ = (np.full((1, L, pol.K), -1, np.int64), np.zeros((1, L, pol.K))) if pol.near is None else (np.full((len(pol.near[0]), L, pol.K), -1, np.int64), np.zeros((len(pol.near[0]), L, pol.K)))
    fe, fp, xe, xp = np.full((L, pol.K), -1, np.int64), np.zeros((L, pol.K)), np.full((L, pol.K), -1, np.int64), np.zeros((L, pol.K)); ae, ap = np.full((L, pol.K), -1, np.int64), np.zeros((L, pol.K))
    for i, first, m in ANSWERS:
        while nq: nq = drop(pool, rd, queue, nq, 0)
        rd[:, 1:3] = -1e9; rd[:, 3] = 0
        for l, x in PRE.get(i, ()): prefill_layer(pool, l, x)
        if i in PROMPT:
            r = PROMPT[i]
            for l in range(L): prot[:] = 0; layer_pool(pool, rd, l, np.ascontiguousarray(r[l]), np.full(r.shape[1], L), prot, seen, missv)
        p = first + min(off, m - 40); end = first + m - 1; stat = np.zeros(8); t = np.zeros(4); mib = d[MIB]; idle = d[IDLE]; d[FREE] = max(d[FREE], d[CLOCK])
        while p < end:
            most = min(pol.most, end - p, int(n_rows[p]) - 1); s = survival(pol.chance, p, most); k = int((s >= pol.cut).sum()); until = np.full(k + 1, L); keep = k
            for l, lo, c in pol.stops:
                if keep:
                    k2 = int((survival(lo, p, keep) >= c).sum())
                    if k2 < keep: until[k2 + 1:keep + 1] = l + 1; keep = k2
            held = pool[0]
            if pol.near is not None:
                for q in range(len(ne)): join(pol.near[0][q][p, :k + 1], pol.near[1][q][p, :k + 1], until, np.ones(k + 1), held, ne[q], np_[q])
            if pol.far is not None:
                a = min(k + 1, pol.far[0].shape[1]); join(pol.far[0][p, :a], pol.far[1][p, :a], until[:a], np.ones(a), held, fe, fp)
                if pol.nexts and a < pol.far[0].shape[1]:
                    b = min(pol.far[0].shape[1], int(n_rows[p])); w = np.ones(b - a); w[:] = survival(pol.chance, p, 7)[a - 1:b - 1]; join(pol.far[0][p, a:b], pol.far[1][p, a:b], np.full(b - a, L), w, held, xe, xp)
            if pol.g_now or pol.g_soon:
                b = min(ROWS_NEED, int(n_rows[p])) if pol.need is not None else 1; ws = np.ones(b); ws[k + 1:] = survival(pol.chance, p, 7)[k:b - 1] if b > k + 1 else ws[k + 1:]; ul = np.full(b, L); ul[:min(b, k + 1)] = until[:min(b, k + 1)]
                sim.expect(pool[13], NONE if pol.need is None else np.ascontiguousarray(pol.need[p, :b]), ws, ul, NONE[0] if pol.soon is None else np.ascontiguousarray(pol.soon[p]), pol.g_now, pol.g_soon)
            look = LOOK
            if par[WORTH] > 0:
                look = np.ones((k + 1, L)); look[1:] = s[:k, None]
                for l, lo in pol.sight: look[1:, l:] = survival(lo, p, k)[:, None]
            if pol.ahead is not None: join(pol.ahead[0][p, :k + 1], pol.ahead[1][p, :k + 1], until, np.ones(k + 1), held, ae, ap)
            nq = sim.step(pool, d, rd, queue, nq, np.ascontiguousarray(R[p][:, :k + 1]), until, ne, np_, fe, fp, xe, xp, par, stat, look, ae, ap)
            if par[WORTH] > 0: keep = int((until == L).sum()) - 1
            good = min(keep, int(ACC[p])); t += (1 + good, 1, k, good)
            if each is not None: each.append((p, k, keep, good, *stat, d[IDLE]))
            p += 1 + good
        out.append(np.concatenate([t, stat, [d[MIB] - mib, d[IDLE] - idle]]))
    return np.array(out)
def walk_many(pol, off=0, many=4):
    """``many`` answers at once: a step runs the rows of all of them. The answers of one kind and fold take turns, the next one enters when one ends, and a group ends when fewer are left. Returns per group what ``walk`` returns per answer.
    Stops at fixed layers are followed; weighing rows anew (worth) is for one request."""
    pool = new_pool(pol.slots, HOT); d = new_drive(); rd = new_reads(pol.slots); queue = np.zeros((256, 3)); nq = 0; par = np.array([float(pol.par[k]) for k in PAR]); assert par[WORTH] == 0; out = []
    seen = np.zeros(E, np.uint8); missv = np.empty(16 * 64, np.int64); prot = np.zeros(pol.slots, np.uint8); ae, ap = np.full((L, pol.K), -1, np.int64), np.zeros((L, pol.K)); D_ = 1 if pol.near is None else len(pol.near[0]); ne, np_ = np.full((D_, L, pol.K), -1, np.int64), np.zeros((D_, L, pol.K)); fe, fp = np.full((L, pol.K), -1, np.int64), np.zeros((L, pol.K))
    def enter(a):
        i, first, m = a
        for l, x in PRE.get(i, ()): prefill_layer(pool, l, x)
        if i in PROMPT:
            r = PROMPT[i]
            for l in range(L): prot[:] = 0; layer_pool(pool, rd, l, np.ascontiguousarray(r[l]), np.full(r.shape[1], L), prot, seen, missv)
        return [first + min(off, m - 40), first + m - 1]
    for kind in (False, True):
        for f in range(FOLDS):
            todo = [a for a in ANSWERS if is_code[a[0]] == kind and fold_of[a[0]] == f]; d[FREE] = max(d[FREE], d[CLOCK]); stat = np.zeros(8); t = np.zeros(4); mib, idle = d[MIB], d[IDLE]
            while nq: nq = drop(pool, rd, queue, nq, 0)
            now = [enter(todo.pop(0)) for _ in range(many)]
            while len(now) == many:
                rows, until, ends, take = [], [], [], []
                for p, end in now:
                    most = min(pol.most, end - p, int(n_rows[p]) - 1); s = survival(pol.chance, p, most); k = int((s >= pol.cut).sum()); u = np.full(k + 1, L); keep = k
                    for l, lo, c in pol.stops:
                        if keep:
                            k2 = int((survival(lo, p, keep) >= c).sum())
                            if k2 < keep: u[k2 + 1:keep + 1] = l + 1; keep = k2
                    rows.append((p, k)); until.append(u); take.append((k, min(keep, int(ACC[p]))))
                u = np.concatenate(until); ones = np.ones(len(u)); cat = lambda x: np.concatenate([x[p, :k + 1] for p, k in rows])
                if pol.near is not None:
                    for q in range(D_): join(cat(pol.near[0][q]), cat(pol.near[1][q]), u, ones, pool[0], ne[q], np_[q])
                if pol.g_soon: miss_ = np.ones((L, E)); [np.multiply(miss_, 1 - pol.soon[p] / 255.0, out=miss_) for p, _ in rows]; pool[13][:] = pol.g_soon * (1 - miss_)
                if pol.ahead is not None: join(cat(pol.ahead[0]), cat(pol.ahead[1]), u, ones, pool[0], ae, ap)
                nq = sim.step(pool, d, rd, queue, nq, np.ascontiguousarray(np.concatenate([R[p][:, :k + 1] for p, k in rows], 1)), u, ne, np_, fe, fp, fe, fp, par, stat, LOOK, ae, ap)
                for a, (k, good) in zip(now, take): a[0] += 1 + good; t += (1 + good, 0, k, good)
                t[1] += 1; now = [a for a in now if a[0] < a[1]]
                while len(now) < many and todo: now.append(enter(todo.pop(0)))
            out.append(np.concatenate([t, stat, [d[MIB] - mib, d[IDLE] - idle]]))
    return np.array(out)
KIND, FOLD = np.array([is_code[i] for i, *_ in ANSWERS]), np.array([fold_of[i] for i, *_ in ANSWERS])
def tps(o, pick): s = o[pick].sum(0); return 1e3 * s[0] / s[4]
def score(o):
    """tokens a second: all, prose, code, the three folds."""
    if len(o) == 6 != len(KIND): kind, fold_ = np.arange(6) >= 3, np.arange(6) % 3  # several at once: one row for each kind and fold
    else: kind, fold_ = KIND, FOLD
    every = np.ones(len(o), bool); return np.array([tps(o, every), tps(o, ~kind), tps(o, kind)] + [tps(o, fold_ == f) for f in range(FOLDS)])
POLICIES = {}
MANY = int(os.environ.get("MANY", 1))  # requests at once
def _one(a): return a, walk(POLICIES[a[0]], a[1]) if MANY == 1 else walk_many(POLICIES[a[0]], a[1], MANY)
OFF = (0, 3, 6, 9)
def compare(policies, ref, off=OFF, workers=18, quiet=False):
    """Walks every policy from several first positions; prints gains on ``ref`` with their error over the starts."""
    POLICIES.clear(); POLICIES.update(policies); res = {}
    with get_context("fork").Pool(workers) as pool:
        for a, o in pool.imap_unordered(_one, [(n, o) for n in policies for o in off]): res[a] = o
    base = {o: score(res[ref, o]) for o in off}; table = {}
    for n in policies:
        g = np.array([100 * (score(res[n, o]) / base[o] - 1) for o in off]); s = sum(res[n, o].sum(0) for o in off); st = s[1]; table[n] = g.mean(0)
        if not quiet: print(f"{n:58s} {np.mean([score(res[n, o])[0] for o in off]):6.2f} tok/s {g[:, 0].mean():+6.2f}% ±{g[:, 0].std(ddof=1) / len(off) ** .5:.2f} prose {g[:, 1].mean():+6.2f} code {g[:, 2].mean():+6.2f} folds {' '.join(f'{v:+5.1f}' for v in g[:, 3:].mean(0))} | "
              f"ms {s[4] / st:5.1f} tokens {s[0] / st:.2f} drafts {s[2] / st:.2f} right {s[3] / max(1, s[2]):.2f} missing {s[5] / st:4.1f} late {s[9] / st:4.1f} in time {s[7] / st:4.1f} named {s[8] / st:4.1f} rows {s[10] / st / 40:.2f} GiB {s[12] / st / 1024:.2f} idle {s[13] / st:4.1f} ms", flush=True)
    return table
