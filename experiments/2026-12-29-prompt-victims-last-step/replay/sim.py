"""A numpy copy of the pool's slot choice in decode and prompts (same rules as cache.py and _reader.c, no reads)."""
import json, pickle, sys, importlib.util
from pathlib import Path
import numpy as np
E, L = 384, 40
SRC = "hotlist.py"
spec = importlib.util.spec_from_file_location("hotlist", SRC); hl = importlib.util.module_from_spec(spec); spec.loader.exec_module(hl)
HOT = {l: np.argsort(-c, kind="stable") for l, c in hl.load_expert_hotlist(E).items()}
f32 = np.float32

def load(runs, mode):
    asked = json.load(open(Path(runs) / mode / "client.json"))["requests"]
    answers = [dict(name=a["name"], prefill=[], prompt=None, steps=[]) for a in asked]
    starts = np.array([a["started"] for a in asked])
    with open(Path(runs) / f"{mode}.pkl", "rb") as f:
        while True:
            try: kind, t, *rest = pickle.load(f)
            except EOFError: break
            i = int(np.searchsorted(starts, t)) - 1
            if i < 0: continue
            if kind == "prefill":
                answers[i]["prefill"].append((rest[0], rest[2].astype(np.int32))); continue
            s = rest[0]
            if not s["staged"]: continue
            seq, n, _ = (int(v) for v in s["misc"])
            if seq == n:
                answers[i]["prompt"] = np.stack([r[:n] for r in s["routes"]]); continue
            answers[i]["steps"].append(dict(t=s["t"], at=seq - n, n=n, live=int((s["routes"][0][:, 0] >= 0).sum()),
                routes=np.stack([r[:n] for r in s["routes"]]), missing=sum(len(m) for m in s["missing"]), held=s["held"], plan=s["plan"]))
    return answers


class Pool:
    def __init__(s, slots, half_life=128.0, window=0.5, count="today", chunk=4, power=0.25, norm=0):
        s.S = slots; s.decay = f32(0.5 ** (1 / half_life)); s.window = window
        s.ol = np.full(slots, -1, np.int32); s.oe = np.full(slots, -1, np.int32); s.score = np.zeros(slots, f32)
        s.lc = np.zeros(slots, np.int64); s.prob = np.zeros(slots, bool); s.count_l = np.zeros(L, np.int64)
        s.e2s = np.full((L, E), -1, np.int32); s.es = np.zeros((L, E), f32); s.tick = 1; s.dc = 0
        s.floor = min(48, max(1, slots // (2 * L))); s.free = list(range(slots - 1, -1, -1))
        s.pc = np.zeros((L, E, E), np.int32); s.pu = np.zeros((L, E), np.int32); s.pp = np.zeros((L, E), bool); s.ps = np.zeros(L, np.int64)
        s.gain = np.ones((L, E), f32); s.lg = {}; s.journal = {}
        s.count, s.chunk, s.power, s.norm = count, chunk, power, norm
        s.missed_copy = 0
        for l in range(L):
            ex = HOT[l][: slots // L + (l < slots % L)]
            s.es[l, ex] = 0.01 + 0.08 * (1.0 - np.arange(len(ex)) / len(ex))
            s.tick += 1
            s.place(l, np.sort(ex), [], prefill=False, init=True)
    def place(s, l, ex, prot, prefill, init=False):
        k = len(ex); chosen = []
        while s.free and len(chosen) < k: chosen.append(s.free.pop())
        rem = k - len(chosen)
        if rem:
            ok = np.ones(s.S, bool); ok[prot] = False; ok[chosen] = False
            c = np.flatnonzero(ok); ow = s.ol[c]; o0 = np.maximum(ow, 0)
            low = (ow >= 0) & (s.count_l[o0] <= s.floor)
            sv = np.maximum(s.score[c].astype(float), 0.0)
            if not prefill: sv = (sv + 0.05) * s.gain[o0, s.oe[c]].astype(float) - 0.05
            if s.oracle is not None and not prefill: sv = s.oracle[o0, s.oe[c]] + 1e-3 * sv
            p = np.minimum((sv + 0.05) / 32.05, 1.0)
            d = (ow - l) % L; d = np.where(d == 0, L, d) / L
            prio = 100.0 / (d + 1.0 / p) + s.lc[c] * 1e-12
            if not prefill:
                pool = ~s.prob[c] & ~low; n = int(pool.sum())
                if len(c) > max(rem * 2, 16) and n > rem:
                    w = max(rem, int(n * s.window))
                    if w < n:
                        cut = np.partition(s.lc[c[pool]], w - 1)[w - 1]
                        prio = np.where(s.lc[c] > cut, prio + 1e3, prio)
            else:
                cur = (s.lc[c] > 0) & (s.tick - s.lc[c] < L)
                if s.prule: prio = s.prule(s, l, c, ow, prio, cur)
                else: prio = np.where(cur, prio + 2e3, np.where(s.score[c] >= 1.0, prio + 1e3, prio))
            prio = np.where(low, prio + 1e4, prio)
            prio = np.where(s.prob[c], -1e6 + s.lc[c] * 1e-9, prio)
            v = c[np.argpartition(prio, rem - 1)[:rem]] if rem < len(c) else c
            np.subtract.at(s.count_l, s.ol[v], 1); s.e2s[s.ol[v], s.oe[v]] = -1
            chosen += v.tolist()
        ch = np.sort(np.array(chosen)); ex = np.sort(ex)
        s.ol[ch] = l; s.oe[ch] = ex; s.e2s[l, ex] = ch; s.count_l[l] += k; s.prob[ch] = False
        if init: s.lc[ch] = 0
        elif prefill:
            s.lc[ch] = s.tick; e = s.es[l, ex]; s.es[l, ex] = np.where(e < f32(s.init_score), f32(s.init_score), e + f32(0.05))
        else:
            s.lc[ch] = s.tick; s.es[l, ex] = np.minimum(s.es[l, ex] + f32(1), f32(32))
        s.score[ch] = s.es[l, ex]
    def prompt_layer(s, l, ex):
        s.tick += 1; sl = s.e2s[l, ex]; h = sl >= 0
        s.lc[sl[h]] = s.tick; s.es[l, ex[h]] += f32(0.05); s.score[sl[h]] = np.maximum(s.score[sl[h]], s.es[l, ex[h]])
        if (~h).any(): s.place(l, ex[~h], sl[h], prefill=True)
        return int((~h).sum())
    def add(s, l, cur, w=1):
        pc = s.pc[l]
        if w: 
            pc[np.ix_(cur, cur)] += w; pc[np.ix_(np.flatnonzero(s.pp[l]), cur)] += w; s.pu[l, cur] += w; s.ps[l] += w
        s.pp[l] = False; s.pp[l, cur] = True
        if s.ps[l] >= s.halve * s.unit: s.ps[l] //= 2; s.pu[l] //= 2; s.pc[l] //= 2
    unit = 1; init_score = 0.2; prule = None; oracle = None; cap = 10**9; halved = {}; spans = None; pp2 = None; approx = None; future = None; boost = 0.0; known = 40; count_prompts = False
    def weigh(s, l, cur, power=None):
        """log2 of the weight"""
        steps, uses = s.ps[l] / s.unit, s.pu[l] / s.unit
        lift = f32(16) * f32(steps + 1) / (uses + 1).astype(f32)
        seen = (s.pc[l][cur] / s.unit).astype(f32) * lift + f32(s.smooth); exp = uses[cur].astype(f32) * f32(16 * (1 + s.useprev)) + f32(s.smooth)
        diff = seen.view(np.int32) - exp.view(np.int32)[:, None]
        lg = (diff >> 10).sum(0) / 8192.0
        pw = s.power
        if s.norm: pw = s.power * min(1.0, s.norm / len(cur))
        return np.clip(lg * pw, -20, 20)
    mix = "union"; tail = 0; halve = 8192; beta = 0; gainpow = 1.0; smooth = 256; useprev = 1
    def pairs(s, l, ids):
        spans = s.spans or [(0, len(ids))]
        if s.mix == "union": s.gain[l] = 2.0 ** s.weigh(l, np.unique(ids))
        else:
            gs = [np.unique(ids[max(a, b - s.tail) if s.tail else a : b]) for a, b in spans]
            if s.mix == "chunks": gs = [np.unique(ids[c : min(b, c + s.chunk)]) for a, b in spans for c in range(a, b, s.chunk)]
            lg = np.stack([s.weigh(l, q) for q in gs])
            if s.beta:
                old = s.lg.get(l)
                if old is not None and len(old) == len(lg): lg = s.beta * old + (1 - s.beta) * lg
                s.lg[l] = lg
            g = 2.0 ** np.clip(lg * s.gainpow, -20, 20)
            s.gain[l] = g.max(0) if s.mix == "max" else g.mean(0)
        cur = np.unique(ids)
        if s.count == "spans":
            hist = s.pp2[l] if s.pp2 else []
            new = []
            for k, (a, b) in enumerate(spans):
                h = hist[k] if len(hist) == len(spans) else []
                for c in range(a, b, s.chunk):
                    u = np.unique(ids[c : min(b, c + s.chunk)])
                    pc = s.pc[l]
                    pc[np.ix_(u, u)] += 1
                    for q in h: pc[np.ix_(q, u)] += 1
                    s.pu[l, u] += 1; s.ps[l] += 1
                    h = ([u] + h)[: s.useprev]
                new.append(h)
            if s.ps[l] >= s.halve or s.pu[l].max() >= s.cap: s.ps[l] //= 2; s.pu[l] //= 2; s.pc[l] //= 2; s.halved[l] = s.halved.get(l, 0) + 1
            if not s.pp2: s.pp2 = [[] for _ in range(L)]
            s.pp2[l] = new
            return
        n = len(ids)
        if s.count == "today": s.add(l, cur)
        elif s.count == "skip":
            if n <= s.chunk: s.add(l, cur)
            else: s.pp[l] = False; s.pp[l, cur] = True
        elif s.count == "chunks":
            for a in range(0, n, s.chunk): s.add(l, np.unique(ids[a : a + s.chunk]))
        elif s.count == "first":
            s.add(l, np.unique(ids[: s.chunk]))
        elif s.count == "weight":
            s.add(l, cur, max(1, round(s.unit * min(1, s.chunk / n))))
    def step(s, routes, as_prompt=False):
        miss = 0; rows = routes.shape[1]
        if rows > 1: s.journal = {}
        for l in range(L):
            ids = routes[l]
            if as_prompt:
                miss += s.prompt_layer(l, np.unique(ids))
                if s.count_prompts: s.pairs(l, ids)
                continue
            s.tick += 1; s.dc += 1
            if s.dc >= L:
                s.dc = 0; s.es *= s.decay
                r = ~s.prob & (s.ol >= 0); s.score[r] = s.es[s.ol[r], s.oe[r]]
            u = np.unique(ids); sl = s.e2s[l, u]; h = sl >= 0
            if rows > 1:
                s0 = np.maximum(sl, 0)
                s.journal[l] = (ids, u, s.es[l, u].copy(), sl.copy(), np.where(h, s.lc[s0], 0), np.where(h, s.prob[s0], True))
            hs = sl[h]; s.prob[hs] = False; s.lc[hs] = s.tick; s.es[l, u[h]] = np.minimum(s.es[l, u[h]] + f32(1), f32(32)); s.score[hs] = s.es[l, u[h]]
            s.pairs(l, ids)
            if s.future is not None and l < s.known and s.future.shape[1]:
                s.gain[l][np.unique(s.future[l])] *= f32(2.0 ** s.boost)
            if (~h).any(): s.place(l, u[~h], hs, prefill=False); miss += int((~h).sum())
        return miss
    def rejected(s, rows, kept): s.rejected_spans([(0, rows, kept)])
    def rejected_spans(s, spans):
        if any(k < b - a for a, b, k in spans):
            for l, (ids, u, es, sl, lc, pr) in s.journal.items():
                acc = np.isin(u, np.concatenate([ids[a : a + max(1, k)] for a, b, k in spans])); rj = ~acc
                e = u[rj]; s.es[l, e] = np.maximum(es[rj], 0); c = s.e2s[l, e]; h = c >= 0
                s.score[c[h]] = s.es[l, e[h]]; new = sl[rj][h] < 0
                s.lc[c[h]] = np.where(new, 0, lc[rj][h]); s.prob[c[h]] = np.where(new, True, pr[rj][h])
        s.journal = {}
    def prompt(s, a):
        s.lg = {}; s.pp2 = None
        m = sum(s.prompt_layer(l, ids) for l, ids in a["prefill"])
        if a["prompt"] is not None: m += s.step(a["prompt"]); s.journal = {}
        return m

def answer(p, a):
    """prompt misses, steps, rows, step misses"""
    out = np.array([p.prompt(a), 0, 0, 0.0]); last = None
    for st, nx in zip(a["steps"], a["steps"][1:]):
        if last: p.rejected(*last)
        out[1:] += 1, st["live"], p.step(st["routes"][:, : st["live"]])
        last = st["live"], nx["at"] - st["at"]
    p.journal = {}
    return out

def together(p, group, keep=99):
    """Several answers at once: step k of each in one step. ``keep``: at most so many rows of each."""
    out = np.zeros(4)
    for a in group: out[0] += p.prompt(a)
    n = min(len(a["steps"]) for a in group) - 1; last = None
    for k in range(n):
        st = [a["steps"][k] for a in group]; nx = [a["steps"][k + 1] for a in group]
        if last: p.rejected_spans(last)
        rows = [min(x["live"], keep) for x in st]; ends = np.cumsum(rows); true = list(zip(ends - rows, ends))
        d = sum(rows) - len(rows); ev = [1 + d // len(rows) + (i < d % len(rows)) for i in range(len(rows))]
        ee = np.cumsum(ev); even = list(zip(ee - ev, ee))
        p.spans = even if p.approx in ("pairs", "both") else true
        out[1:] += 1, sum(rows), p.step(np.concatenate([x["routes"][:, :r] for x, r in zip(st, rows)], 1))
        last = []
        for x, y, r, e, (ea, eb) in zip(st, nx, rows, ends, even):
            kept = min(r, y["at"] - x["at"])
            if p.approx in ("rollback", "both"):  # the pool keeps the first rows of what it takes for the request's
                last.append((int(ea), int(eb), max(1, int(eb - ea) - (r - kept))))
            else: last.append((int(e - r), int(e), kept))
    p.journal = {}; p.spans = None; p.lg = {}; p.pp2 = None
    return out

def text_of(a):
    """[40, positions, 6]: the routes of each token of an answer of `all`."""
    seen = {}
    for st in a["steps"]: seen.setdefault(st["at"], st["routes"][:, 0])
    return np.stack([seen[k] for k in sorted(seen)], 1)

def copy(p, text, rows, as_prompt=False, ahead=0, right=1.0, rng=None):
    for l in range(L): p.prompt_layer(l, np.unique(text[l]))
    p.lg = {}; p.pp2 = None
    guess = text
    if right < 1.0:  # each named expert is right with this chance, else another token's
        other = text[:, rng.permutation(text.shape[1])]
        guess = np.where(rng.random(text.shape) < right, text, other)
    n = m = 0
    for a in range(0, text.shape[1], rows):
        ids = text[:, a : a + rows]
        p.future = guess[:, a + rows : a + rows + ahead] if ahead else None
        m += p.step(ids, as_prompt); n += 1
    p.future = None; p.journal = {}
    return np.array([n, m])
