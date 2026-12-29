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
if os.environ.get("ORDER"): np.random.default_rng(int(os.environ["ORDER"])).shuffle(ANSWERS)  # another order of the questions
ACC = right.cumsum(1).max(1)  # drafts that are right in a row
SLOTS = int(os.environ.get("SLOTS", 5640))
PRE_LOW, WORTH, LOOK = PAR.index("pre_low"), PAR.index("worth"), np.ones((1, L)); ROWS_NEED, NONE = 6, np.zeros((1, L, E), np.uint8)
sig = lambda x: 1 / (1 + np.exp(-x))

class Prompts:
    """What a prompt does to the pool. Counts for the stack's rule how many of the recent prompt steps used each expert (IDLE_PROMPT_STEPS 8, PROMPT_HELD_SHARE 0.75, from the second step on)."""
    def __init__(s, pool, rd, slots, common=(2., 0.), coming=0., hold=.75, rows=0, floor=0., fade=0, hold_own=None, idle=None, hold_rows=0): s.hold_rows = hold_rows; s.idle, s.read = idle, 0; s.hold_own = hold if hold_own is None else hold_own; s.floor, s.fade, s.asks, s.rate, s.hold, s.common, s.coming, s.share, s.gaps, s.since = floor, fade, rows, np.zeros((L, E)), hold, common, coming, np.zeros((L, E)), [], 0; s.pool, s.rd, s.use, s.steps, s.prot, s.seen, s.miss = pool, rd, np.zeros((L, E)), np.zeros(L), np.zeros(slots, np.uint8), np.zeros(E, np.uint8), np.empty(6 * 512, np.int64); s.missing = s.asked = 0
    def step(s, extra=None):
        """Before a step of the answers. coming: the uses that the next prompt will bring count like past ones: 32 (an expert that every step uses) x the share of the recent prompts that used the expert x prompts a step, that one over the mean
        of the last eight gaps between prompts, or over the steps since the last prompt once they are more.
        asks > 0: in place of that share the chance that a prompt of so many rows uses the expert, from its rate in the rows of the recent ones."""
        s.since += 1
        if s.fade: s.pool[18][7] = s.floor * .5 ** (s.since / s.fade)  # the floor for what the prompts share, halved every so many steps since the last prompt
        if s.coming: s.pool[13][:] = (0 if extra is None else extra) + (32 * s.coming * (1 - np.exp(-s.asks * s.rate) if s.asks else s.share) / max(1, np.mean(s.gaps[-8:]), s.since) if len(s.gaps) > 1 else 0)
    def count(s, l, ids):
        n = np.bincount(ids[ids >= 0].ravel(), minlength=E); s.rate[l] += (n / max(1, n.sum() / 6) - s.rate[l]) / min(8, s.steps[l] + 1)  # by row; the experts of a long prompt come as a set, which counts as few rows
        used = np.zeros(E); used[ids[ids >= 0]] = 1; s.asked += used.sum(); s.use[l] += (used - s.use[l]) / 8; s.steps[l] += 1
        if s.steps[l] >= 2: share = s.use[l] / (1 - (7 / 8) ** s.steps[l]); s.share[l] = share; s.pool[16][l] = (share >= s.hold) + 2 * ((1 - np.exp(-s.hold_rows * s.rate[l]) if s.hold_rows else share) >= s.hold_own); s.pool[26][l] = np.where(share >= s.common[0], s.common[1], 0)
    def read_idle(s):
        """The engine's reads in a pause before a question that finds no answer running. idle: (rows, least, most a layer, keep): an expert's chance is the share of the recent prompts that used it (rows 0) or 1 - exp(-rows x its rate in their rows), with a fifth value the mean of both;
        read from ``least`` on, the likeliest ``most`` of each layer, in the place of what decode misses least, but never of an expert whose chance is ``keep`` or more. The pause is long enough for all of them."""
        rows, least, most, keep, *mean = s.idle; pool = s.pool; chance = 1 - np.exp(-rows * s.rate) if rows else s.share
        if mean: chance = (chance + s.share) / 2
        if len(s.gaps) < 3: return
        e2s, esc, ol, oe, ss, lc = pool[:6]; kept = np.zeros(len(ol), np.uint8); a, b = np.nonzero((e2s >= 0) & (chance >= keep)); kept[e2s[a, b]] = 1
        for l in range(L):
            cold = np.flatnonzero((e2s[l] < 0) & (chance[l] >= least)); cold = cold[np.argsort(-chance[l][cold], kind="stable")][:most]
            if not len(cold): continue
            v = np.sort(sim.choose(pool, len(cold), l, kept, pool[12][0]))
            for k in range(len(v)): e = cold[k]; was = esc[l, e]; sim.leaves(pool, v[k]); sim.install(pool, v[k], l, e, pool[12][0], False); esc[l, e] = ss[v[k]] = was; kept[v[k]] = 1; pool[25][:, v[k]] = 0; s.read += 1
    def enter(s, i, seat, alone):
        """Prompt i takes a seat; alone: no answer runs beside it."""
        pool = s.pool; pool[14][:, seat] = -1; pool[17][seat] = 0; s.gaps.append(s.since); s.since = 0
        if alone and s.idle: s.read_idle()
        if alone and STACK: pool[8][:] = 1; pool[23][:] = 0
        for l, x in PRE.get(i, ()): s.missing += (pool[0][l, np.unique(x[x >= 0])] < 0).sum(); prefill_layer(pool, l, x); pool[15][l] = 1 << 60; s.count(l, x)
        if i in PROMPT:
            r = PROMPT[i]; n = r.shape[1]
            for l in range(L): s.prot[:] = 0; s.missing += layer_pool(pool, s.rd, l, np.ascontiguousarray(r[l]), np.full(n, L), s.prot, s.seen, s.miss, np.array([n]), np.array([seat])); pool[15][l] = 1 << 60; s.count(l, r[l])

class Policy:
    """What is verified, where rows stop, and what is read ahead. chance: [position, 7] log odds of each draft; cut: the least survival that is verified; most: drafts a step.
    stops: ((layer, [position, 7] log odds seen there, cut), ...): after that layer a row whose survival is below the cut runs no further.
    near: (experts, chances) of the running look-ahead [distance, position, row, 40, K]; far: names made before the step [position, row, 40, K]; nexts: use far's names also for drafts that are not verified.
    need: [position, row, 40, 384] chances x 255 of every expert for every row; soon: [position, 40, 384] of its use in the next tokens; g_now, g_soon: how many past uses such a one is worth when a victim is chosen.
    sight: ((layer, [position, 7] log odds seen there), ...), with worth > 0: every layer weighs the rows anew (sim.weigh_rows).
    own: (g, half, share): each request's own uses, halved every so many rows, x its own pair weights x g count for the choice of victims; the pool's common score keeps this share (sim.weigh_pairs).
    known: an oracle: the true experts of the step after this one, for the rows that it will have, are offered while this one runs (next_low, next_most, next_from).
    known='drafts': the true experts of the first ``behind`` drafts that are not verified, each with the chance that all drafts up to it are right; 'drafts sorted': an oracle, only of those that are.
    perfect: an oracle: the victim is the expert whose next use is the latest, over all steps of the walk; 'answer': of this answer, and today's rule for the rest. rate, stay, once: own_par[3], [4] and [6] of sim.py. honest: an oracle: of the look-ahead's guesses only those that the step's rows use.
    size, unpack, gpu_unpack, pack_from: an expert's bytes on the drive, as a share; ms from its last piece to its use; or the GPU's ms to unpack one while a layer waits, in the layers that miss at least pack_from (sim.unpacked).
    ramp: with own uses and several requests, the common score counts with the mean of 0.5 ** (rows of a request so far / ramp), its prompt's among them, and a request's own uses come up from a quarter to a half in the same way. layers: own_par[12] and [13] of sim.py. idle: reads in the pause before a question (``Prompts.read_idle``). hold_own: the share from which ``floor`` holds, if it is not ``hold``. hold, weight: from which share of the recent prompts on an expert is held, and its least pair weight then (and ``floor`` with own uses); least: the least pair weight of any expert. coming: what the next prompt will use counts (``Prompts.step``). common: (share, uses): an expert that at least this share of the recent prompts used counts with at least so many uses.
    floor, horizon: own_par[7] and [8] of sim.py. past: what past answers used counts in the choice of victims (``Past``).
    ahead: [distance, position, row, 40, K] names from running the next layer on a partial result while this one waits (sim.step, ahead_low)."""
    def __init__(s, chance, cut=.3, most=5, stops=(), near=None, far=None, nexts=False, slots=SLOTS, K=24, need=None, soon=None, g_now=0., g_soon=0., sight=(), ahead=None, own=(0., 32., 1.), known=False, perfect=False, honest=False, rate=0., stay=0., once=0, floor=0., horizon=0, past=None, common=(2., 0.), coming=0., hold=.75, weight=1 / 6, least=0., asks=0, fade=0, size=1., unpack=0., gpu_unpack=0., pack_from=1, hold_own=None, idle=None, layers=(0., 0), ramp=0, behind=7, **par):
        s.chance, s.cut, s.most, s.stops, s.near, s.far, s.nexts, s.slots, s.K, s.need, s.soon, s.g_now, s.g_soon, s.sight, s.ahead, s.own, s.known, s.perfect, s.honest, s.rate, s.stay, s.once, s.floor, s.horizon, s.past, s.common, s.coming, s.hold, s.weight, s.least, s.asks, s.fade, s.size, s.unpack, s.hold_own, s.idle, s.layers, s.ramp, s.behind, s.gpu_unpack, s.pack_from = chance, cut, most, stops, near, far, nexts, slots, K, need, soon, g_now, g_soon, sight, ahead, own, known, perfect, honest, rate, stay, once, floor, horizon, past, common, coming, hold, weight, least, asks, fade, size, unpack, hold_own, idle, layers, ramp, behind, gpu_unpack, pack_from
        s.par = dict(window=8, near_low=.2, near_most=2, far_low=9., far_most=0, next_low=9., next_most=0, next_from=0, gpu=0., extra=0., worth=0., per_miss=1., per_layer=.3, stop_from=0, rows_run=0, ahead_low=9., ahead_most=8, ahead_gpu=.6, ahead_early=0., ahead_hold=0., ahead_keep=0, pre_low=9., pre_most=0, pre_layers=0, pre_first=0., pre_rest=0.) | par
def profiles():
    """By request: the share of its answer's rows that use each expert [68, 40, 384], and the counts of its prompt's rows with their number (none for a prompt that is not kept)."""
    use, asked = {}, {}; a = np.arange(L)[None, :, None]
    for i, first, m in ANSWERS:
        x = R[first:first + m, :, 0, :6].copy(); u = np.zeros((L, E + 1), np.float32); np.add.at(u, (np.broadcast_to(a, x.shape), np.where(x < 0, E, x)), 1); use[i] = u[:, :E] / m; v = np.zeros((L, E + 1), np.float32); n = 0
        if i in PROMPT: y = PROMPT[i]; n = y.shape[1]; np.add.at(v, (np.broadcast_to(np.arange(L)[:, None, None], y.shape), np.where(y < 0, E, y)), 1)
        asked[i] = v[:, :E], n
    return use, asked
USE, ASKED = profiles()
class Past:
    """Uses to come, from past answers: need = weight x the share of rows that use each expert, a mean over the past answers. Each past answer is kept as that share for every expert, 15 KiB as bytes. Nothing is fitted.
    which: 'before': the answers that the walk has had; 'others': all but this one; 'other kind': those of the other kind (prose or code); a number: so many of the others, drawn at random; 'self': an oracle, this answer's own shares.
    half: the past answers' weight halves every so many answers (0: never; only with 'before'). sharp > 0: they weigh by how alike they are: exp(sharp x z), z: the likeness in standard deviations over the past answers; the likeness is the cosine between
    the shares' square roots, less the mean of all past ones, of the past answer and of the prompt's rows and this answer's so far. scale: multiplies with the pair weights too."""
    def __init__(s, weight, which="others", half=0, sharp=0., every=4): s.weight, s.which, s.half, s.sharp, s.every = weight, which, half, sharp, every
    def start(s, i, before):
        rng = np.random.default_rng(1000 + i); rest = [j for j in USE if j != i]
        s.ids = {"before": before, "others": rest, "other kind": [j for j in rest if is_code[j] != is_code[i]], "self": [i]}[s.which] if isinstance(s.which, str) else sorted(rng.choice(rest, s.which, replace=False))
        s.n = 0; s.count = ASKED[i][0].copy(); s.rows = ASKED[i][1]
        if not len(s.ids): s.lib = None; return
        s.lib = np.stack([USE[j] for j in s.ids]).reshape(len(s.ids), -1); w = .5 ** (np.arange(len(s.ids))[::-1] / s.half) if s.half else np.ones(len(s.ids)); s.w = w / w.sum()
        if s.sharp: x = np.sqrt(s.lib); s.mean = s.w @ x; x = x - s.mean; s.dir = x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-9)
    def need(s, out, p, good):
        """Called before each step with the rows that the last one added."""
        if good: x = R[p - good:p, :, 0, :6]; a, b, c = np.nonzero(x >= 0); np.add.at(s.count, (b, x[a, b, c]), 1); s.rows += good
        if s.lib is None: out[:] = 0; return
        if s.n % s.every == 0:
            w = s.w
            if s.sharp and s.rows: y = np.sqrt(s.count.reshape(-1) / s.rows) - s.mean; z = s.dir @ (y / max(1e-9, np.linalg.norm(y))); z = (z - z.mean()) / max(1e-9, z.std()); w = w * np.exp(s.sharp * z); w /= w.sum()
            out[:] = s.weight * (w @ s.lib).reshape(L, E)
        s.n += 1
def survival(lo, p, m): return np.cumprod(sig(lo[p, :m].astype(float)))

def course(pol, off):
    """The steps of a walk, which do not depend on what is in memory: (position, drafts). Rows that stop partway are not in it."""
    out = []
    for _, first, m in ANSWERS:
        p, end = first + min(off, m - 40), first + m - 1
        while p < end: k = int((survival(pol.chance, p, min(pol.most, end - p, int(n_rows[p]) - 1)) >= pol.cut).sum()); out.append((p, k)); p += 1 + min(k, int(ACC[p]))
    return out
def next_uses(steps, one=False):
    """[step + 1, 40, 384]: the number of the first step from this one on that uses an expert, 32000: none (one: only within the answer), and which steps are the last of an answer."""
    far = 32000; out = np.full((len(steps) + 1, L, E), far, np.int16); ends_ = np.zeros(len(steps), bool); assert len(steps) < far; ls = np.arange(L)[:, None]
    for n in range(len(steps) - 1, -1, -1):
        p, k = steps[n]; ends_[n] = one and (n + 1 == len(steps) or ask[steps[n + 1][0]] != ask[p]); out[n] = far if ends_[n] else out[n + 1]; e = R[p][:, :k + 1, :6].reshape(L, -1); a, b = np.nonzero(e >= 0); out[n][a, e[a, b]] = n
    return out, ends_
def step_uses(steps):
    """By request: in how many steps of its answer each expert is used [40, 384]."""
    out = {}; ls = np.arange(L)[:, None]
    for p, k in steps: used = np.zeros((L, E), np.int32); e = R[p][:, :k + 1, :6].reshape(L, -1); a, b = np.nonzero(e >= 0); used[a, e[a, b]] = 1; i = int(ask[p]); out[i] = out.get(i, 0) + used
    return out
def walk(pol, off=0, each=None):
    """Per answer: tokens, steps, drafts verified, accepted, then STAT, MiB read, ms in which the drive stands still between needed reads."""
    pool = new_pool(pol.slots, HOT); pool[18][:14] = (*pol.own, pol.rate, pol.stay, pol.perfect == 'answer', pol.once, pol.floor, pol.horizon, 0, pol.weight, pol.least, *pol.layers); d = new_drive(pol.size, pol.unpack, pol.gpu_unpack, pol.pack_from); rd = new_reads(pol.slots); queue = np.zeros((256, 3)); nq = 0; par = np.array([float(pol.par[k]) for k in PAR]); out = []
    steps_ = course(pol, off); after, final = next_uses(steps_, pol.perfect == 'answer') if pol.perfect else (None, None); times = step_uses(steps_) if not pol.stops else {}; sums = pool[22]; number = 0; assert not (pol.perfect and (pol.stops or pol.par["worth"]))
    prompts = Prompts(pool, rd, pol.slots, pol.common, pol.coming, pol.hold, pol.asks, pol.floor, pol.fade, pol.hold_own, pol.idle); seat0 = np.zeros(1, np.int64); ne, np_ = (np.full((1, L, pol.K), -1, np.int64), np.zeros((1, L, pol.K))) if pol.near is None else (np.full((len(pol.near[0]), L, pol.K), -1, np.int64), np.zeros((len(pol.near[0]), L, pol.K)))
    fe, fp, xe, xp = np.full((L, pol.K), -1, np.int64), np.zeros((L, pol.K)), np.full((L, pol.K), -1, np.int64), np.zeros((L, pol.K)); DA = 1 if pol.ahead is None else len(pol.ahead[0]); ae, ap = np.full((DA, L, pol.K), -1, np.int64), np.zeros((DA, L, pol.K))
    done = []; past = None if pol.past is None else Past(*pol.past)
    for i, first, m in ANSWERS:
        while nq: nq = drop(pool, rd, queue, nq, 0)
        rd[:, 1:3] = -1e9; rd[:, 3] = 0
        prompts.enter(i, 0, True)
        p = first + min(off, m - 40); end = first + m - 1; stat = np.zeros(8); t = np.zeros(4); part = np.zeros((3, 2)); mib = d[MIB]; idle = d[IDLE]; lost = d[sim.LOST:sim.PACK].copy(); d[FREE] = max(d[FREE], d[CLOCK]); sums[1:] = 0; pool[21][:] = sim.NEVER; pool[25][:] = 0; pool[24][:] = times.get(i, 0); good = 0
        if past is not None: past.start(i, done)
        while p < end:
            sums[0] += 1; pool[18][9] = number; prompts.step()
            if past is not None: past.need(pool[13], p, 1 + good if sums[0] > 1 else 0)
            if after is not None: pool[20][0] = after[number]; pool[20][1] = 32000 if final[number] else after[number + 1]
            number += 1
            most = min(pol.most, end - p, int(n_rows[p]) - 1); s = survival(pol.chance, p, most); k = int((s >= pol.cut).sum()); until = np.full(k + 1, L); keep = k
            for l, lo, c in pol.stops:
                if keep:
                    k2 = int((survival(lo, p, keep) >= c).sum())
                    if k2 < keep: until[k2 + 1:keep + 1] = l + 1; keep = k2
            held = pool[0]
            if pol.near is not None:
                for q in range(len(ne)): join(pol.near[0][q][p, :k + 1], pol.near[1][q][p, :k + 1], until, np.ones(k + 1), held, ne[q], np_[q])
                if pol.honest:
                    for T in range(L): ne[:, T][~np.isin(ne[:, T], R[p][T, :k + 1, :6])] = -1
            if pol.far is not None:
                a = min(k + 1, pol.far[0].shape[1]); join(pol.far[0][p, :a], pol.far[1][p, :a], until[:a], np.ones(a), held, fe, fp)
                if pol.nexts and a < pol.far[0].shape[1]:
                    b = min(pol.far[0].shape[1], int(n_rows[p])); w = np.ones(b - a); w[:] = survival(pol.chance, p, 7)[a - 1:b - 1]; join(pol.far[0][p, a:b], pol.far[1][p, a:b], np.full(b - a, L), w, held, xe, xp)
            if par[PRE_LOW] < 1: join(pol.far[0][p, :1], pol.far[1][p, :1], until[:1], np.ones(1), held, xe, xp)
            if pol.known in ("drafts", "drafts sorted"):  # the drafts that are not verified, run behind the step's rows on what is in memory: their true experts, for the step that comes
                b = min(k + 1 + pol.behind, int(n_rows[p])); xe[:] = -1; xp[:] = 0
                if b > k + 1: true = np.ascontiguousarray(R[p][:, k + 1:b, :6].transpose(1, 0, 2)).astype(np.int64); join(true, np.where(true >= 0, 1., 0.), np.full(b - k - 1, L), survival(pol.chance, p, 7)[k:b - 1] if pol.known == "drafts" else np.where(int(ACC[p]) >= np.arange(k + 1, b), 1., 0.), held, xe, xp)
            elif pol.known:
                p2 = p + 1 + min(keep, int(ACC[p])); xe[:] = -1; xp[:] = 0
                if p2 < end: k2 = int((survival(pol.chance, p2, min(pol.most, end - p2, int(n_rows[p2]) - 1)) >= pol.cut).sum()); true = np.ascontiguousarray(R[p2][:, :k2 + 1, :6].transpose(1, 0, 2)).astype(np.int64); join(true, np.ones(true.shape), np.full(k2 + 1, L), np.ones(k2 + 1), held, xe, xp)
            if pol.g_now or pol.g_soon:
                b = min(ROWS_NEED, int(n_rows[p])) if pol.need is not None else 1; ws = np.ones(b); ws[k + 1:] = survival(pol.chance, p, 7)[k:b - 1] if b > k + 1 else ws[k + 1:]; ul = np.full(b, L); ul[:min(b, k + 1)] = until[:min(b, k + 1)]
                sim.expect(pool[13], NONE if pol.need is None else np.ascontiguousarray(pol.need[p, :b]), ws, ul, NONE[0] if pol.soon is None else np.ascontiguousarray(pol.soon[p]), pol.g_now, pol.g_soon)
            look = LOOK
            if par[WORTH] > 0:
                look = np.ones((k + 1, L)); look[1:] = s[:k, None]
                for l, lo in pol.sight: look[1:, l:] = survival(lo, p, k)[:, None]
            for q in range(DA if pol.ahead is not None else 0): join(pol.ahead[0][q][p, :k + 1], pol.ahead[1][q][p, :k + 1], until, np.ones(k + 1), held, ae[q], ap[q])
            nq = sim.step(pool, d, rd, queue, nq, np.ascontiguousarray(R[p][:, :k + 1]), until, ne, np_, fe, fp, xe, xp, par, stat, look, ae, ap, np.array([k + 1]), seat0)
            if par[WORTH] > 0: keep = int((until == L).sum()) - 1
            good = min(keep, int(ACC[p])); t += (1 + good, 1, k, good)
            b = 0 if t[1] <= 12 else 1 if t[1] <= 32 else 2; part[b] += (1 + good, stat[0] - part[:, 1].sum())
            if each is not None: each.append((p, k, keep, good, *stat, d[IDLE]))
            p += 1 + good
        if after is not None: pool[20][0, 0, 0] = -1  # a prompt chooses its victims as today
        done.append(i); out.append(np.concatenate([t, stat, [d[MIB] - mib, d[IDLE] - idle], part.ravel(), sums, d[sim.LOST:sim.PACK] - lost, [prompts.missing, prompts.asked]])); prompts.missing = prompts.asked = 0
    return np.array(out)
JOIN = int(os.environ.get("JOIN", 1))  # several at once: 1: the next answer enters when one ends; 0: they start together, and the group ends with the first of them (the table by step number says something only then)
def walk_many(pol, off=0, many=4):
    """``many`` answers at once: a step runs the rows of all of them. The answers of one kind and fold take turns, the next one enters when one ends, and a group ends when fewer are left. Returns per group what ``walk`` returns per answer.
    Stops at fixed layers are followed; weighing rows anew (worth) is for one request."""
    pool = new_pool(pol.slots, HOT); pool[18][:14] = (*pol.own, pol.rate, pol.stay, pol.perfect == 'answer', pol.once, pol.floor, pol.horizon, 0, pol.weight, pol.least, *pol.layers); d = new_drive(pol.size, pol.unpack, pol.gpu_unpack, pol.pack_from); rd = new_reads(pol.slots); queue = np.zeros((256, 3)); nq = 0; par = np.array([float(pol.par[k]) for k in PAR]); assert par[WORTH] == 0; out = []
    prompts = Prompts(pool, rd, pol.slots, pol.common, pol.coming, pol.hold, pol.asks, pol.floor, pol.fade, pol.hold_own, pol.idle); DA = 1 if pol.ahead is None else len(pol.ahead[0]); ae, ap = np.full((DA, L, pol.K), -1, np.int64), np.zeros((DA, L, pol.K)); D_ = 1 if pol.near is None else len(pol.near[0]); ne, np_ = np.full((D_, L, pol.K), -1, np.int64), np.zeros((D_, L, pol.K)); fe, fp = np.full((L, pol.K), -1, np.int64), np.zeros((L, pol.K))
    def enter(a, now=()):
        i, first, m = a; seat = min(set(range(SEATS)) - {n[2] for n in now}); prompts.enter(i, seat, not now); return [first + min(off, m - 40), first + m - 1, seat, PROMPT[i].shape[1] if i in PROMPT else 1024]
    for kind in (False, True):
        for f in range(FOLDS):
            todo = [a for a in ANSWERS if is_code[a[0]] == kind and fold_of[a[0]] == f]; part = np.zeros((3, 2)); steps = 0; d[FREE] = max(d[FREE], d[CLOCK]); stat = np.zeros(8); t = np.zeros(4); mib, idle = d[MIB], d[IDLE]
            while nq: nq = drop(pool, rd, queue, nq, 0)
            now = []; [now.append(enter(todo.pop(0), now)) for _ in range(many)]
            while len(now) == many:
                was = stat[0]; pool[22][0] += 1; prompts.step()
                if pol.ramp:
                    share = [.5 ** (a[3] / pol.ramp) for a in now]; pool[18][2] = np.mean(share)
                    for a, c in zip(now, share): pool[18][14 + L + a[2]] = 1 - .5 * c
                rows, until, ends, take = [], [], [], []
                for p, end, *_ in now:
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
                for q in range(DA if pol.ahead is not None else 0): join(cat(pol.ahead[0][q]), cat(pol.ahead[1][q]), u, ones, pool[0], ae[q], ap[q])
                nq = sim.step(pool, d, rd, queue, nq, np.ascontiguousarray(np.concatenate([R[p][:, :k + 1] for p, k in rows], 1)), u, ne, np_, fe, fp, fe, fp, par, stat, LOOK, ae, ap, np.cumsum([k + 1 for _, k in rows]), np.array([a[2] for a in now]))
                for a, (k, good) in zip(now, take): a[0] += 1 + good; a[3] += k + 1; t += (1 + good, 0, k, good)
                t[1] += 1; steps += 1; b = 0 if steps <= 12 else 1 if steps <= 32 else 2; part[b] += (sum(1 + g for _, g in take), stat[0] - was); now = [a for a in now if a[0] < a[1]]
                if JOIN:
                    while len(now) < many and todo: now.append(enter(todo.pop(0), now))
                elif len(now) < many and len(todo) >= many: now = []; steps = 0; [now.append(enter(todo.pop(0), now)) for _ in range(many)]
            out.append(np.concatenate([t, stat, [d[MIB] - mib, d[IDLE] - idle], part.ravel(), [prompts.missing, prompts.asked]])); prompts.missing = prompts.asked = 0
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
        g = np.array([100 * (score(res[n, o]) / base[o] - 1) for o in off]); s = sum(res[n, o].sum(0) for o in off); st = s[1]; table[n] = g.mean(0); s0 = sum(res[ref, o].sum(0) for o in off); steps_ = "" if len(s) < 20 else " | steps 1-12, 13-32, later " + " ".join(f"{100 * (s[14 + 2 * b] / s[15 + 2 * b] / (s0[14 + 2 * b] / s0[15 + 2 * b]) - 1):+.1f}" for b in range(3))
        if not quiet: print(f"{n:58s} {np.mean([score(res[n, o])[0] for o in off]):6.2f} tok/s {g[:, 0].mean():+6.2f}% ±{g[:, 0].std(ddof=1) / len(off) ** .5:.2f} prose {g[:, 1].mean():+6.2f} code {g[:, 2].mean():+6.2f} folds {' '.join(f'{v:+5.1f}' for v in g[:, 3:].mean(0))} | "
              f"ms {s[4] / st:5.1f} tokens {s[0] / st:.2f} drafts {s[2] / st:.2f} right {s[3] / max(1, s[2]):.2f} missing {s[5] / st:4.1f} late {s[9] / st:4.1f} in time {s[7] / st:4.1f} named {s[8] / st:4.1f} rows {s[10] / st / 40:.2f} layers that wait {s[6] / st if s[6] < 40.5 * st else np.nan:.1f} GiB {s[12] / st / 1024:.2f} idle {s[13] / st:4.1f} ms{steps_}", flush=True)
        if len(s) >= 22:  # a missing expert of a prompt: 17 MiB from the drive
            whole = lambda n: np.array([(r[:, 4].sum() + 1.44 * policies[n].size * r[:, -2].sum()) / r[:, 0].sum() for r in (res[n, o] for o in off)]); print(f"      with the prompts' reads, 1.44 ms each: {100 * (whole(ref) / whole(n) - 1).mean():+.2f}%", flush=True)
        if len(s) >= 22: print(f"      experts read for each question: before the first token {s[-2] / len(off) / len(KIND):.0f}, in the answer {(s[5] + s[9]) / len(off) / len(KIND):.0f}", flush=True)
        if len(s) == 22: print(f"      experts that the prompts used and did not find in memory: {100 * s[20] / s[21]:.1f}%, {s[20] / len(off) / len(KIND):.0f} for each prompt", flush=True)
        elif os.environ.get("READS") and len(s) > 20:
            u = s[20:] / st; mb = (S13 * N13 + S2 * N2) * policies[n].size; total = s[12] / st; print(f"      MiB a step {total:.0f}: missing {u[1] * mb:.0f}, used guesses {(u[2] + u[3]) * mb:.0f}, unused {total - u[1:4].sum() * mb:.0f} | experts a step: " + ", ".join(f"{n} {v:.1f}" for n, v in zip(sim.SUMS[1:], u[1:])), flush=True)
        if os.environ.get("LOST") and len(s) > 22 + 2 * L: g = ((0, 1), (1, 2), (2, 3), (3, 4), (4, 10), (10, 20), (20, 30), (30, 40)); v = s[-2 - 2 * L:-2] / st; print("      ms a step that layers wait (experts waited for): " + ", ".join(f"{a if b == a + 1 else f'{a}-{b - 1}'}: {v[a:b].sum():.2f} ({v[L + a:L + b].sum():.2f})" for a, b in g), flush=True)
        if len(s) > 22: print(f"      experts that the prompts used and did not find in memory: {100 * s[-2] / s[-1]:.1f}%, {s[-2] / len(off) / len(KIND):.0f} for each prompt", flush=True)
    return table
