"""Port of GlobalExpertSlotPool's choices (scores, pair gain, victims, rollback) to numba, for replays without an engine."""
import importlib.util, numpy as np, numba as nb
from data import *
L, E = 40, 384
from pathlib import Path
PKG = Path(__file__).resolve().parents[3] / "packages/spark_ds41/spark_ds41"
HOTPY = PKG / "expert_slots/hotlist.py"
spec = importlib.util.spec_from_file_location("hotlist", HOTPY); hot = importlib.util.module_from_spec(spec); spec.loader.exec_module(hot)
HOT = np.stack([np.argsort(-hot.load_expert_hotlist(E)[l], kind="stable") for l in range(L)]).astype(np.int32)
J = nb.njit(cache=True)
DECAY = np.float32(0.5 ** (1 / 128))
MAXS = np.float32(32.0)

def new_pool(slots):
    """state: e2s, escore, owner layer, owner expert, sscore, last, prob, count; gain, counts, uses, prev, steps; misc=[tick, floor]"""
    e2s = np.full((L, E), -1, np.int32); esc = np.zeros((L, E), np.float32); ol = np.full(slots, -1, np.int32); oe = np.full(slots, -1, np.int32)
    ss = np.zeros(slots, np.float32); lc = np.zeros(slots, np.int64); pr = np.zeros(slots, np.uint8); cnt = np.zeros(L, np.int32)
    s = 0
    for l in range(L):
        k = slots // L + (l < slots % L)
        for i, e in enumerate(HOT[l][:k]):
            esc[l, e] = 0.01 + 0.08 * (1 - i / k); ss[s] = esc[l, e]; e2s[l, e] = s; ol[s] = l; oe[s] = e; s += 1
        cnt[l] = k
    return (e2s, esc, ol, oe, ss, lc, pr, cnt, np.ones((L, E), np.float32), np.zeros((L, E, E), np.uint16), np.zeros((L, E), np.int32),
            np.zeros((L, E), np.uint16), np.array([L, min(48, max(1, slots // (2 * L)))] + [0] * L, np.int64))

@J
def f2i(x): return np.array([x], np.float32).view(np.int32)

@J
def pair_gain(gain, counts, uses, prev, steps, cur):
    n = len(cur)
    lift = np.empty(E, np.float32); sm = np.zeros(E, np.int32); sc = np.float32(16.0) * np.float32(steps + 1)
    for e in range(E): lift[e] = sc / np.float32(uses[e] + 1)
    seen = np.empty(E, np.float32)
    for f in cur:
        ex = np.empty(1, np.float32); ex[0] = np.float32(32.0) * np.float32(uses[f]) + np.float32(256.0); exb = ex.view(np.int32)[0]
        row = counts[f]
        for e in range(E): seen[e] = np.float32(row[e]) * lift[e] + np.float32(256.0)
        sb = seen.view(np.int32)
        for e in range(E): sm[e] += (sb[e] - exb) >> 10
    out = np.empty(E, np.int32)
    for e in range(E):
        g = sm[e] >> 2; g = min(max(g, -20 * 8192), 20 * 8192); out[e] = 0x3F800000 + g * 1024
    gain[:] = out.view(np.float32)
    for f in cur:
        for x in cur: counts[f, x] += 1
    for f in range(E):
        if prev[f]:
            for x in cur: counts[f, x] += 1
    for f in cur: uses[f] += 1
    prev[:] = 0
    for f in cur: prev[f] = 1
    steps += 1
    if steps >= 8192:
        steps //= 2
        for e in range(E): uses[e] //= 2
        for f in range(E):
            for e in range(E): counts[f, e] //= 2
    return steps

@J
def victims(pool, take, view, prot, prefill, tick):
    e2s, esc, ol, oe, ss, lc, pr, cnt, gain, counts, uses, prev, misc = pool
    S = len(ol); fl = misc[1]; best = np.full(take, 1e30); arg = np.full(take, -1, np.int64); pool_lc = np.empty(S, np.int64); n = 0; nc = 0
    for s in range(S):
        if prot[s]: continue
        nc += 1
        if not prefill and pr[s] == 0 and not (ol[s] >= 0 and cnt[ol[s]] <= fl): pool_lc[n] = lc[s]; n += 1
    use = False; cut = 0
    if not prefill and nc > max(16, 2 * take) and n > take:
        w = max(take, int(n * 0.5))
        if w < n: cut = np.partition(pool_lc[:n], w - 1)[w - 1]; use = True
    worst = 0
    for s in range(S):
        if prot[s]: continue
        o = ol[s]
        if o < 0: p = -2e6 + s * 1e-9
        elif pr[s]: p = -1e6 + lc[s] * 1e-9
        else:
            v = max(0.0, float(ss[s]))
            if not prefill: v = (v + 0.05) * float(gain[o, oe[s]]) - 0.05
            q = min(1.0, (v + 0.05) / 32.05); d = o - view
            if d <= 0: d += L
            p = 100.0 / (d / L + 1.0 / q) + lc[s] * 1e-12
            if use and lc[s] > cut: p += 1e3
            if prefill:
                if lc[s] > 0 and tick - lc[s] < L: p += 2e3
                elif ss[s] >= 1.0: p += 1e3
            if cnt[o] <= fl: p += 1e4
        if p < best[worst]:
            best[worst] = p; arg[worst] = s; worst = int(np.argmax(best))
    return arg[arg >= 0]

@J
def install(pool, s, l, e, tick, prefill):
    e2s, esc, ol, oe, ss, lc, pr, cnt = pool[:8]
    if ol[s] >= 0: e2s[ol[s], oe[s]] = -1; cnt[ol[s]] -= 1
    ol[s] = l; oe[s] = e; e2s[l, e] = s; cnt[l] += 1; pr[s] = 0; lc[s] = tick
    if prefill: esc[l, e] = np.float32(0.2) if esc[l, e] < 0.2 else esc[l, e] + np.float32(0.05)
    else: esc[l, e] = min(MAXS, esc[l, e] + np.float32(1.0))
    ss[s] = esc[l, e]

@J
def prefill_layer(pool, l, ids):
    e2s, esc, ol, oe, ss, lc, pr, cnt, gain, counts, uses, prev, misc = pool
    misc[0] += 1; tick = misc[0]; prot = np.zeros(len(ol), np.uint8); miss = [np.int64(0) for _ in range(0)]
    for e in ids:
        s = e2s[l, e]
        if s >= 0: lc[s] = tick; esc[l, e] += np.float32(0.05); ss[s] = max(ss[s], esc[l, e]); prot[s] = 1
        else: miss.append(np.int64(e))
    if len(miss):
        v = np.sort(victims(pool, len(miss), l, prot, True, tick))
        for k in range(len(v)): install(pool, v[k], l, miss[k], tick, True)

@J
def tick_step(pool, view):
    """step_tick of a decode layer; decays at the end of the first layer's tick of each 40."""
    e2s, esc, ol, oe, ss, lc, pr, cnt, gain, counts, uses, prev, misc = pool
    misc[0] += 1
    if view == L - 1:  # the counter fills on the last layer
        for l in range(L):
            for e in range(E): esc[l, e] = esc[l, e] * DECAY
        for s in range(len(ol)):
            if pr[s] == 0 and ol[s] >= 0: ss[s] = esc[ol[s], oe[s]]
    return misc[0]

@J
def layer(pool, l, routes, jr, prot_extra):
    """One decode layer; routes [rows, 6]. jr: journal [E,4] pre state and mark. Returns the missing experts."""
    e2s, esc, ol, oe, ss, lc, pr, cnt, gain, counts, uses, prev, misc = pool
    tick = tick_step(pool, l); seen = np.zeros(E, np.uint8); prot = prot_extra.copy(); cur = [np.int64(0) for _ in range(0)]; miss = [np.int64(0) for _ in range(0)]
    jr[:, 0] = -9
    for r in range(routes.shape[0]):
        for k in range(6):
            e = routes[r, k]
            if e < 0 or seen[e]: continue
            seen[e] = 1; cur.append(np.int64(e)); s = e2s[l, e]
            jr[e, 0] = s; jr[e, 1] = esc[l, e]; jr[e, 2] = lc[s] if s >= 0 else 0; jr[e, 3] = pr[s] if s >= 0 else 1
            if s >= 0: pr[s] = 0; lc[s] = tick; esc[l, e] = min(MAXS, esc[l, e] + np.float32(1)); ss[s] = esc[l, e]; prot[s] = 1
            else: miss.append(np.int64(e))
    c = np.array(cur); misc[2 + l] = pair_gain(gain[l], counts[l], uses[l], prev[l], misc[2 + l], c)
    m = np.sort(np.array(miss)) if len(miss) else np.zeros(0, np.int64)
    if len(m):
        v = np.sort(victims(pool, len(m), l, prot, False, tick))
        for k in range(len(v)): install(pool, v[k], l, m[k], tick, False)
    return m

@J
def rollback(pool, routes, jr, keep):
    """The rows from ``keep`` on were rejected: take back what only they used."""
    e2s, esc, ol, oe, ss, lc, pr, cnt = pool[:8]
    if keep >= routes.shape[1]: return
    for l in range(L):
        acc = np.zeros(E, np.uint8)
        for r in range(keep):
            for k in range(6): acc[routes[l, r, k]] = 1
        for r in range(keep, routes.shape[1]):
            for k in range(6):
                e = routes[l, r, k]
                if e < 0 or acc[e]: continue
                acc[e] = 1; esc[l, e] = max(0.0, jr[l, e, 1]); s = e2s[l, e]
                if s >= 0:
                    ss[s] = esc[l, e]
                    if jr[l, e, 0] < 0: lc[s] = 0; pr[s] = 1
                    else: lc[s] = np.int64(jr[l, e, 2]); pr[s] = np.uint8(jr[l, e, 3])

@J
def step(pool, routes, jr):
    """routes [40, rows, 6]; returns the missing per layer."""
    out = np.zeros(L, np.int64); none = np.zeros(len(pool[2]), np.uint8)
    for l in range(L): out[l] = len(layer(pool, l, routes[l], jr[l], none))
    return out

@J
def added(pool, routes):
    e2s = pool[0]; out = np.zeros(routes.shape[1], np.int64)
    for l in range(L):
        seen = np.zeros(E, np.uint8)
        for r in range(routes.shape[1]):
            for k in range(6):
                e = routes[l, r, k]
                if not seen[e]:
                    seen[e] = 1; out[r] += e2s[l, e] < 0
    return out

def prefills(d):
    out = {}
    for k in d:
        if k.startswith("pre_"): out.setdefault(int(d[k][0]), []).append((int(k[4:]), int(d[k][1]), d[k][2:]))
    return {i: [(l, ids.astype(np.int64)) for _, l, ids in sorted(v, key=lambda x: x[0])] for i, v in out.items()}

FITS = np.array([[0.15, 1.05], [0.5, 1.12], [1.11, 1.2], [1.2, 1.2], [1.2, 1.25]])
W = (60.5, 7.21, 0.926)
