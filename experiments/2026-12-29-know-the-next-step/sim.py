"""One replay for all of it: the slot pool (its scores, pair gain and victims, from sim.py of 2026-12-28-better-draft-choice), the drive and the layer times (replay.py of
2026-12-28-read-two-layers-ahead with its constants, fitted there on r10), named experts that take a slot when their read is queued, and rows that stop partway through a step.

A step begins when the routes of layer 0 are known and ends when those of the next step's layer 0 are. A missing expert is 12 pieces of matrices 1 and 3, then 6 of matrix 2. Named experts
are read only while no needed read waits, nearest layer first, with at most ``window`` pieces with the drive. A name whose layer has run without it loses what is not yet with the drive; if any of it is missing
the slot is free again, else the expert stays on probation, the first to go. What stays in memory, what leaves it and when is therefore replayed, not priced.
"""
import ast, os
from pathlib import Path
import numpy as np, numba as nb
L, E = 40, 384
J = nb.njit(cache=True, nogil=True)
OLD = Path(__file__).resolve().parent.parent / "2026-12-28-better-draft-choice" / "replay" / "sim.py"
# --- the pool: taken from the older replay as it is
want = {"DECAY", "MAXS", "pair_gain", "victims", "install", "prefill_layer", "tick_step"}
# one thing is new in it: ``need`` [40, 384], uses that are expected soon, count in the choice of victims like uses that were
_src = OLD.read_text(); _n = _src.count("misc = pool"); _src = _src.replace("misc = pool", "misc, need, past, hold, often, own, own_par, mine_, when, gone, sums, lg, total, fresh, common = pool"); _old = "q = min(1.0, (v + 0.05) / 32.05)"; assert _n >= 3 and _src.count(_old) == 1
_src = _src.replace(_old, "q = min(1.0, (v + need[o, oe[s]] + 0.05) / 32.05)")
tree = ast.parse(_src); exec(compile(ast.Module([n for n in tree.body if getattr(n, "name", None) in want or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in want)], []), str(OLD), "exec"))
def new_pool(slots, hot):
    """hot: [40, 384] the experts of each layer in the order of the engine's start list."""
    e2s = np.full((L, E), -1, np.int32); esc = np.zeros((L, E), np.float32); ol = np.full(slots, -1, np.int32); oe = np.full(slots, -1, np.int32)
    ss = np.zeros(slots, np.float32); lc = np.zeros(slots, np.int64); pr = np.zeros(slots, np.uint8); cnt = np.zeros(L, np.int32); s = 0
    for l in range(L):
        k = slots // L + (l < slots % L)
        for i, e in enumerate(hot[l][:k]):
            esc[l, e] = 0.01 + 0.08 * (1 - i / k); ss[s] = esc[l, e]; e2s[l, e] = s; ol[s] = l; oe[s] = e; s += 1
        cnt[l] = k
    return (e2s, esc, ol, oe, ss, lc, pr, cnt, np.ones((L, E), np.float32), np.zeros((L, E, E), np.uint16), np.zeros((L, E), np.int32), np.zeros((L, E), np.uint16), np.array([L, min(48, max(1, slots // (2 * L)))] + [0] * L, np.int64), np.zeros((L, E), np.float32),
            np.full((L, SEATS, BACK, 6), -1, np.int64), np.full(L, 1 << 60), np.zeros((L, E), np.uint8), np.zeros((SEATS, L, E), np.float32), np.array([0.0, 32.0, 1.0] + [0.0] * (11 + L) + [1.0] * SEATS), np.zeros((L, E), np.float32),
            np.full((2, L, E), -1, np.int32), np.full((L, E), NEVER, np.int64), np.zeros(len(SUMS)), np.zeros((L, E + 1)), np.zeros((L, E), np.int32), np.zeros((2, slots), np.int64), np.zeros((L, E), np.float32))
# own_par[3]: so many rows to come count with each expert's long-run uses a row x its pair weight, in units of past uses, also for an expert that this text has not used yet. own_par[4]: the share of the pair weights' logarithm that
# stays from step to step (lg [40, 384], and the sum of the shares), so that they rest on the whole answer and not on the last step. own_par[5]: ``when`` knows this answer only: what it still uses goes last, today's rule chooses among the rest
# own_par[6]: an expert that was read, used in one step and not used again for so many steps goes before all others. fresh [2, slots]: in how many steps a slot's expert was used since it was read (0: held from the start), and the last of them
# own_par[7]: the least number of own uses that an expert counts with that most prompts use. own_par[8] > 0: ``when`` only protects what is used in so many layers or fewer from now on; own_par[9]: the number of the step, as ``when`` counts
# own_par[10]: the least pair weight of an expert that most prompts use; own_par[11]: that of any expert, below 0: no pair weights at all
# own_par[12]: a layer whose experts are read again at most own_par[13] steps after they left has too few slots: each such read raises the logarithm of the layer's weight (own_par[14:], times every expert's chance) by so much, less what all layers got on average
# common [40, 384]: the least number of uses that an expert counts with when a victim is chosen, by how many of the recent prompts used it (walk.py): its value is the largest of score x pair weight, the score and this; with each request's own uses, own_par[7] x as much
# total [40, 384]: in how many steps the whole answer uses each expert, for the counts only
# when [2, 40, 384]: an oracle: the number of the step that uses each expert next, this step included (0) or not (1); -1 at the very first place: not in use. With it the victim is the expert whose next use is the latest.
# gone: the number of the step in which each expert left the memory for another one. sums: SUMS, over the steps so far; sums[0] is the number of the step
NEVER, SUMS = -(10 ** 9), ("step", "missing", "used guess, late", "used guess, in time") + tuple(f"{w} again after {n}" for w in ("missing", "guess") for n in ("0 or 1", "2", "3 or 4", "5 to 8", "9 to 32", "more", "new")) + tuple(f"read, the answer uses it in {n}" for n in ("1 step", "2", "3 or 4", "5 to 8", "9 or more"))

# own [seat, 40, 384]: each request's own uses, halved every own_par[1] rows; with own_par[0] > 0 its uses x its own pair weights x own_par[0], summed over the requests, count in the choice of victims like uses that were.
# own_par[2]: the share of the pool's common score that stays
# --- the rule of the stack (exp/2026-12-29-one-eviction-rule), with STACK=1: pairs are counted by row and request, what the latest step used goes last, the newer half stays only while a step uses less than
# WINDOW_SHARE of the slots, and what OFTEN of the recent prompts used weighs at least FLOOR in an answer (``often``: 1, and 2 for the set that own_par[7] is for; kept by walk.py). Without STACK the rule is r10's.
# WINDOW=2 HELD=0: as the proven branch has it before that rule: the newer half always stays, and nothing is held for the latest step (each with a NUMBA_CACHE_DIR of its own)
STACK, SEATS, BACK = int(os.environ.get("STACK", 1)), 8, 12
WINDOW_SHARE, HELD, FLOOR = float(os.environ.get("WINDOW", 0.3)), int(os.environ.get("HELD", 1)), np.float32(float(os.environ.get("FLOOR", 1 / 6)))
@J
def bits(x):
    a = np.empty(1, np.float32); a[0] = x; return a.view(np.int32)[0]
@J
def weigh_pairs(gain, counts, uses, steps, ids, ends, seats, l, own, own_par, need):
    lift = np.empty(E, np.float32); sc = np.float32(16.0) * np.float32(steps + 1); total = np.zeros(E, np.float32); weighed = 0; start = 0; seen = np.empty(E, np.float32); sb = seen.view(np.int32)
    for e in range(E): lift[e] = sc / np.float32(uses[e] + 1)
    if own_par[0] > 0: need[l] = 0
    for weighed_at in range(len(ends)):
        end = ends[weighed_at]; first = start; cur = np.zeros(E, np.uint8); sm = np.zeros(E, np.int64); n = 0
        for r in range(start, end):
            for k in range(6):
                f = ids[r, k]
                if f < 0 or cur[f]: continue
                cur[f] = 1; n += 1; ex = bits(np.float32(16.0 * (BACK + 1)) * np.float32(uses[f]) + np.float32(128.0)); row = counts[f]
                for e in range(E): seen[e] = np.float32(row[e]) * lift[e] + np.float32(128.0)
                for e in range(E): sm[e] += (sb[e] - ex) >> 10
        start = end
        if n == 0: continue
        weighed += 1; share = 12 * 1024 // max(n, 12); o = np.empty(E, np.int32)
        for e in range(E): o[e] = 0x3F800000 + min(max((sm[e] * share) >> 12, -20 * 8192), 20 * 8192) * 1024
        g = o.view(np.float32); total += g
        if own_par[0] > 0:
            mine = own[seats[weighed_at], l]; keep = np.float32(0.5 ** ((end - first) / own_par[1]))
            for e in range(E): mine[e] *= keep
            for r in range(first, end):
                for k in range(6):
                    if ids[r, k] >= 0: mine[ids[r, k]] += np.float32(1)
            part = np.float32(own_par[0] * own_par[14 + L + seats[weighed_at]])  # the last SEATS numbers: how much each request's own uses count
            for e in range(E): need[l, e] += part * mine[e] * g[e]
    if weighed: gain[:] = total * (np.float32(1) / np.float32(weighed))
@J
def count_pairs(counts, uses, past, steps, ids, ends, seats):
    start = 0
    for q in range(len(ends)):
        p = past[seats[q]]
        for r in range(max(start, ends[q] - 256), ends[q]):
            cur = np.empty(6, np.int64); n = 0
            for k in range(6):
                if ids[r, k] >= 0: cur[n] = ids[r, k]; n += 1
            if not n: continue
            for i in range(n):
                for j in range(n): counts[cur[i], cur[j]] += 1
            for b in range(BACK):
                for k in range(6):
                    f = p[b, k]
                    if f >= 0:
                        for j in range(n): counts[f, cur[j]] += 1
            top = 0
            for i in range(n): uses[cur[i]] += 1; top = max(top, uses[cur[i]])
            for b in range(BACK - 1): p[b] = p[b + 1]
            p[BACK - 1] = -1
            for i in range(n): p[BACK - 1, i] = cur[i]
            steps += 1
            if steps >= 8192 or top >= 4096:
                steps //= 2
                for f in range(E):
                    uses[f] //= 2
                    for e in range(E): counts[f, e] //= 2
        start = ends[q]
    return steps
@J
def victims_stack(pool, take, l, prot):
    e2s, esc, ol, oe, ss, lc, pr, cnt, gain, counts, uses, prev, misc, need, past, hold, often, own, own_par, mine_, when, gone, sums, lg, total, fresh, common = pool
    if when[0, 0, 0] >= 0 and own_par[5] == 0:
        o = np.empty(len(ol))
        for s in range(len(ol)):
            a = ol[s]; o[s] = 1e9 if prot[s] else -1e15 if a < 0 else -float(when[0 if a > l else 1, a, oe[s]]) * L - a
        v = np.argpartition(o, take - 1)[:take]; return v[o[v] < 1e9]
    S = len(ol); fl = misc[1]; held = np.zeros(S, np.uint8); pl = np.empty(S, np.int64); n = 0; nc = 0; nu = 0
    for s in range(S):
        if prot[s]: nu += 1; continue
        nc += 1; a = ol[s]
        if a < 0 or pr[s]: continue
        held[s] = HELD and lc[s] > 0 and a != l and lc[s] >= hold[a]; nu += held[s]
        if cnt[a] > fl: pl[n] = lc[s]; n += 1
    use = False; cut = 0
    if nc > max(16, 2 * take) and n > take and nu < WINDOW_SHARE * S:
        w = max(take, n // 2)
        if w < n: cut = np.partition(pl[:n], w - 1)[w - 1]; use = True
    o = np.empty(S)
    for s in range(S):
        a = ol[s]
        if prot[s]: o[s] = 1e9
        elif a < 0: o[s] = -2e6 + s * 1e-9
        elif pr[s]: o[s] = -1e6 + lc[s] * 1e-9
        else:
            v = (max(0.0, float(ss[s])) * own_par[2] + 0.05) * float(gain[a, oe[s]]) - 0.05; v = max(v, float(common[a, oe[s]]), float(ss[s])) if common[a, oe[s]] > 0 and own_par[2] > 0 else v; q = min(1.0, (v + need[a, oe[s]] + mine_[a, oe[s]] + 0.05 + (own_par[3] * uses[a, oe[s]] / max(1, misc[2 + a]) * float(gain[a, oe[s]]) if own_par[3] > 0 else 0.0)) / 32.05); d = a - l
            if d <= 0: d += L
            if own_par[12] > 0: q *= np.exp(own_par[14 + a])
            o[s] = 100.0 / (d / L + 1.0 / q) + lc[s] * 1e-12 + (1e3 if use and lc[s] > cut else 0.0) + (2e3 if held[s] else 0.0) + (1e4 if cnt[a] <= fl else 0.0)
            if own_par[6] > 0 and fresh[0, s] == 1 and sums[0] - fresh[1, s] > own_par[6]: o[s] = -1e5 + fresh[1, s]
            if own_par[5] > 0 and when[0, 0, 0] >= 0:
                x = when[0 if a > l else 1, a, oe[s]]
                if x < 32000 and (own_par[8] == 0 or (x - own_par[9]) * L + a - l <= own_par[8]): o[s] = 1e8 - float(x * L + a)
    v = np.argpartition(o, take - 1)[:take] if take < S else np.arange(S)
    return v[o[v] < 1e9]
@J
def leaves(pool, s):
    """The expert in slot s makes room for another one."""
    ol, oe, gone, sums = pool[2], pool[3], pool[21], pool[22]
    if ol[s] >= 0: gone[ol[s], oe[s]] = int(sums[0])
@J
def comes(pool, l, e, guess):
    """A needed expert that was not in memory when it was asked for: how many steps ago did it leave?"""
    gone, sums, own_par = pool[21], pool[22], pool[18]; n = int(sums[0]) - gone[l, e]
    if own_par[12] > 0 and n <= own_par[13]:
        own_par[14 + l] += own_par[12]
        for a in range(L): own_par[14 + a] -= own_par[12] / L
    at = 4 + 7 * guess
    sums[at + (6 if n > 10 ** 8 else 0 if n <= 1 else 1 if n == 2 else 2 if n <= 4 else 3 if n <= 8 else 4 if n <= 32 else 5)] += 1
    n = pool[24][l, e]; sums[18 + (0 if n <= 1 else 1 if n == 2 else 2 if n <= 4 else 3 if n <= 8 else 4)] += 1
@J
def choose(pool, take, l, prot, tick):
    return victims_stack(pool, take, l, prot) if STACK else victims(pool, take, l, prot, False, tick)

# --- the constants of runs/analysis/replay.json of 2026-12-28-read-two-layers-ahead
RES = np.array([3.1458, 1.4889, 1.3569, 1.2999, 1.2362, 1.2190, 1.1882, 1.3028, 1.1861, 1.1588, 1.1553, 1.1509, 1.2068, 2.0070, 1.2110, 1.3362, 1.2646, 1.1910, 1.1695, 1.4648, 1.2085, 1.1883, 1.2063, 1.2804, 1.1794, 1.1056,
                1.1160, 1.1799, 1.1464, 1.1695, 1.1520, 1.1918, 1.1820, 1.1896, 1.2020, 1.2533, 1.2265, 1.2115, 1.1907, 11.2464])
ROW, ASK, RATE, LAT, LAUNCH, GLAT = 0.23178, 0.2386, 11.812, 0.1116, 0.3301, 0.18
A2, A13 = np.array([-0.52640, 0.011065, 0.024673, 1.05631]), np.array([-0.073525, 0.10362, -0.10973, 1.02564])
RATE *= float(os.environ.get("DRIVE", 1)); LAT /= float(os.environ.get("DRIVE", 1)); RES = RES * float(os.environ.get("LAYER", 1))  # what if the drive, or a layer's own time, were so many times as large? (with a NUMBA_CACHE_DIR of its own)
RES = RES * float(os.environ.get("STEP", 1)); ROW *= float(os.environ.get("STEP", 1))  # a step with every expert in memory: 95 ms on r10; STEP and DRIVE bring it to a newer build's figures
N13, N2, S13, S2 = 12, 6, 11.33 / 12, 5.67 / 6
EFF = np.array([1, .35, .6, .735, .89, .94, .975] + [1] * 18)
FREE, BUSY13, BUSY2, CLOCK, MIB, NFLY, IDLE, UNPACK = range(8)  # the drive's state; from 8 on the ends of the named pieces with the drive; the last: SIZE
SIZE = 72  # what an expert takes on the drive, as a share of today's bytes; UNPACK: ms from the arrival of its last piece to its use, beside the other reads
LOST = 73  # from here on, by layer: ms that a layer ended later than with all its experts in memory; then how many of them it waited for
PACK, PIECES = LOST + 2 * L, 2048  # packed experts that the GPU unpacks: [ms of the GPU for one expert, the least number of missing experts for which a layer reads the packed form, how many guessed pieces wait], then their arrival, slot and part (0: matrices 1 and 3)
def new_drive(size=1.0, unpack=0.0, gpu_unpack=0.0, pack_from=1):
    d = np.zeros(PACK + 3 + 3 * PIECES); d[:3] = -1e9; d[SIZE] = size; d[UNPACK] = unpack; d[PACK] = gpu_unpack; d[PACK + 1] = pack_from; return d
@J
def packed_piece(d, s, first, part, at):
    """A piece of a guessed expert that is with the drive and has to be unpacked. first: the slot's first one, so older ones of this slot are of an expert that is gone."""
    a = PACK + 3; n = int(d[PACK + 2])
    if first or n == PIECES:
        m = 0
        for i in range(n):
            if (first and d[a + PIECES + i] == s) or (n == PIECES and i == 0): continue
            for j in range(3): d[a + j * PIECES + m] = d[a + j * PIECES + i]
            m += 1
        n = m
    d[a + n] = at; d[a + PIECES + n] = s; d[a + 2 * PIECES + n] = part; d[PACK + 2] = n + 1
@J
def unpacked(d, mine, asked, n13, n2, start):
    """A layer waits: from ``start`` on (its kernels for the experts in memory are done) the GPU unpacks piece after piece as they arrive, those of the layer's own experts first (slots mine; asked: the arrival of the n13 + n2 pieces it asked for),
    in between guessed ones. Returns when the last piece of matrices 1 and 3, and the last of all, is unpacked."""
    a = PACK + 3; n = int(d[PACK + 2]); one = d[PACK] / (N13 + N2); own = np.empty(n + n13 + n2); part = np.empty(n + n13 + n2); k = m = 0
    for i in range(n):
        if mine[int(d[a + PIECES + i])]: own[k] = d[a + i]; part[k] = d[a + 2 * PIECES + i]; k += 1
        else:
            for j in range(3): d[a + j * PIECES + m] = d[a + j * PIECES + i]
            m += 1
    for i in range(n13 + n2): own[k] = asked[i]; part[k] = i >= n13; k += 1
    g = start; done = np.array([start, start]); order = np.argsort(own[:k]); q = 0  # the others lie in the order of their arrival
    for i in order:
        while q < m and g < own[i] and d[a + q] < own[i]: g = max(g, d[a + q]) + one; q += 1
        g = max(g, own[i]) + one; done[int(part[i])] = g
    for i in range(q, m):
        for j in range(3): d[a + j * PIECES + i - q] = d[a + j * PIECES + i]
    d[PACK + 2] = m - q; return done[0], max(done[0], done[1])
# a slot's read: pieces sent, when matrices 1 and 3 are there, when all is there, 1 while it waits in the queue, 2 once sent and not used yet, else 0
def new_reads(slots): r = np.zeros((slots, 4)); r[:, 0] = N13 + N2; r[:, 1:3] = -1e9; return r
NEAR, FAR, NEXT = 0.0, 1.0, 2.0  # who named it: the running look-ahead, the names for this step, those for the step that comes
STAT = ("ms", "missing", "waits", "in time", "named", "late", "rows", "dropped")

@J
def issue(d, now, size):
    d[IDLE] += max(0.0, now - max(d[FREE], d[CLOCK])); size *= d[SIZE]; d[FREE] = max(d[FREE], now + LAT) + size / RATE; d[MIB] += size; return d[FREE]

@J
def pump(d, rd, queue, nq, now, until, window):
    """Sends named pieces from ``now`` on until ``until``. queue: [slot, key, who], the smallest key first."""
    t = max(now, d[BUSY13])
    if t > until: return nq
    fly = d[8:SIZE]; cur = -1
    while nq > 0:
        n = 0
        for i in range(int(d[NFLY])):
            if fly[i] > t: fly[n] = fly[i]; n += 1
        d[NFLY] = n
        if n >= window: nxt = fly[n - window]
        elif t < d[BUSY2] and d[FREE] - t >= 24.0 / RATE: nxt = d[FREE] - 24.0 / RATE + 1e-6
        else:
            if cur < 0:
                cur = 0
                for i in range(1, nq):
                    if queue[i, 1] < queue[cur, 1]: cur = i
            s = int(queue[cur, 0]); k = int(rd[s, 0]); size = S13 if k < N13 else S2
            if t >= d[BUSY2]: size *= d[SIZE]; d[FREE] = max(d[FREE], t + GLAT) + size / (RATE * EFF[window]); d[MIB] += size; f = d[FREE]
            else: f = issue(d, t, size)
            fly[n] = f; d[NFLY] = n + 1; k += 1; rd[s, 0] = k
            if d[PACK] > 0: packed_piece(d, s, k == 1, k > N13, f)
            if k == N13: rd[s, 1] = f + d[UNPACK]; cur = -1
            elif k == N13 + N2: rd[s, 2] = f + d[UNPACK]; rd[s, 3] = 2; nq -= 1; queue[cur] = queue[nq]; cur = -1
            continue
        if nxt > until or nxt <= t: return nq
        t = nxt
    return nq

@J
def drop(pool, rd, queue, nq, i):
    """Takes name i out of the queue; its slot, which is not whole, is free again."""
    s = int(queue[i, 0]); e2s, esc, ol, oe, ss, lc, pr, cnt = pool[:8]
    e2s[ol[s], oe[s]] = -1; cnt[ol[s]] -= 1; ol[s] = -1; oe[s] = -1; pr[s] = 0; lc[s] = 0; ss[s] = 0
    rd[s, 0] = N13 + N2; rd[s, 1] = rd[s, 2] = -1e9; rd[s, 3] = 0; queue[i] = queue[nq - 1]; return nq - 1

@J
def offer(pool, rd, queue, nq, l, T, ex, ch, low, most, who, prot, stat):
    """Queues the experts ``ex`` of layer T with chance ``ch`` >= low, while fewer than ``most`` names of this kind or an earlier one wait. l: the running layer."""
    e2s, esc, ol, oe, ss, lc, pr, cnt = pool[:8]; m = 0; todo = np.empty(len(ex), np.int64); cd = np.empty(len(ex)); w = 0
    for i in range(nq): w += queue[i, 2] <= who
    for k in range(len(ex)):
        if ch[k] < low or w + m >= most or nq + m >= len(queue): break
        if ex[k] >= 0 and e2s[T, ex[k]] < 0: todo[m] = ex[k]; cd[m] = ch[k]; m += 1
    if not m: return nq
    v = choose(pool, m, l, prot, pool[12][0])
    for k in range(len(v)):
        s = v[k]; e = todo[k]
        leaves(pool, s)
        if ol[s] >= 0: e2s[ol[s], oe[s]] = -1; cnt[ol[s]] -= 1
        pool[25][0, s] = 0; ol[s] = T; oe[s] = e; e2s[T, e] = s; cnt[T] += 1; pr[s] = 1; lc[s] = pool[12][0]; ss[s] = esc[T, e]; rd[s, 0] = 0; rd[s, 1] = rd[s, 2] = 1e18; rd[s, 3] = 1
        queue[nq, 0] = s; queue[nq, 1] = (T + (L if who == NEXT else 0)) * 10 + (0.5 if who > NEAR else 0.0) - cd[k]; queue[nq, 2] = who; nq += 1; prot[s] = 1; stat[4] += 1
    return nq

@J
def layer_pool(pool, rd, l, routes, until, prot, seen, miss, ends, seats):
    """The pool's part of a decode layer (``layer`` of the older replay without its journal): returns the number of missing experts, in ``miss``, now installed."""
    e2s, esc, ol, oe, ss, lc, pr, cnt, gain, counts, uses, prev, misc, need, past, hold, often, own, own_par, mine_, when, gone, sums, lg, total, fresh, common = pool
    tick = tick_step(pool, l); hold[l] = tick; cur = np.empty(routes.shape[0] * 6, np.int64); nc = 0; nm = 0; seen[:] = 0
    for r in range(routes.shape[0]):
        if until[r] <= l: continue
        for k in range(6):
            e = routes[r, k]
            if e < 0 or seen[e]: continue
            seen[e] = 1; cur[nc] = e; nc += 1; s = e2s[l, e]
            if s >= 0 and (pr[s] or fresh[0, s]): fresh[0, s] += 1; fresh[1, s] = int(sums[0])
            if s >= 0: pr[s] = 0; lc[s] = tick; esc[l, e] = min(MAXS, esc[l, e] + np.float32(1)); ss[s] = esc[l, e]; prot[s] = 1
            else: miss[nm] = e; nm += 1
    if nc and STACK:
        ids = routes.copy()
        for r in range(len(ids)):
            if until[r] <= l: ids[r] = -1
        weigh_pairs(gain[l], counts[l], uses[l], misc[2 + l], ids, ends, seats, l, own, own_par, mine_); misc[2 + l] = count_pairs(counts[l], uses[l], past[l], misc[2 + l], ids, ends, seats)
        if own_par[4] > 0:
            lg[l, E] = own_par[4] * lg[l, E] + 1 - own_par[4]
            for e in range(E): lg[l, e] = own_par[4] * lg[l, e] + (1 - own_par[4]) * np.log2(float(gain[l, e])); gain[l, e] = np.float32(2.0 ** (lg[l, e] / lg[l, E]))
        for e in range(E):
            if often[l, e] & 1: gain[l, e] = max(gain[l, e], np.float32(own_par[10]))
            if own_par[0] <= 0: mine_[l, e] = 0  # one request goes by the shared score
            if often[l, e] & 2: mine_[l, e] = max(mine_[l, e], np.float32(own_par[7]))
            gain[l, e] = max(gain[l, e], np.float32(own_par[11])) if own_par[11] >= 0 else np.float32(1)
            if own_par[0] > 0 and common[l, e] > 0: mine_[l, e] = max(mine_[l, e], np.float32(own_par[7]) * common[l, e])
    elif nc: misc[2 + l] = pair_gain(gain[l], counts[l], uses[l], prev[l], misc[2 + l], cur[:nc])
    if nm:
        miss[:nm] = np.sort(miss[:nm]); v = np.sort(choose(pool, nm, l, prot, tick))
        sums[1] += nm
        for k in range(nm): comes(pool, l, miss[k], 0)
        for k in range(len(v)): leaves(pool, v[k])
        for k in range(len(v)): install(pool, v[k], l, miss[k], tick, False); s = v[k]; fresh[0, s] = 1; fresh[1, s] = int(sums[0]); rd[s, 0] = N13 + N2; rd[s, 1] = rd[s, 2] = -1e9; rd[s, 3] = 0; prot[s] = 1
    return nm

@J
def busy_slots(rd, queue, nq, t, prot):
    prot[:] = 0
    for i in range(len(prot)): prot[i] = rd[i, 2] > t

# par: ahead_low < 1: while a layer waits for the drive, the GPU runs the next layer's attention and router on what the experts in memory gave, and the names from that replace the guesses for the layers ahead (ahead_e/p [D, 40, K])
#      Before the reads are back it goes on to the layer after, up to D layers, each with ahead_gpu ms on top of the layer's own time.
#      ahead_early > 0: no attention, only the next router on the sum that is known, so the names come so many ms before the layer would end, in every layer; ahead_gpu is then added to the layer's own time
# par: worth, per_miss, per_layer, stop_from: from that layer on ``weigh_rows`` decides at every layer, after the routes are known, which rows still pay; rows_run: a stopped row only reads nothing more, its computing goes on
# par: window, then the least chance and the most that wait of near, far and next names; the layer from which on names for the next step are offered; ms a layer for the guesses' kernels; ms a step for all else
PAR = ("window", "near_low", "near_most", "far_low", "far_most", "next_low", "next_most", "next_from", "gpu", "extra", "worth", "per_miss", "per_layer", "stop_from", "rows_run", "ahead_low", "ahead_most", "ahead_gpu", "ahead_early", "ahead_hold", "ahead_keep", "pre_low", "pre_most", "pre_layers", "pre_first", "pre_rest")
# par: ahead_hold: the run ahead may end so many ms after the reads and holds the layer up for that time; ahead_keep: at the next layer that waits it goes on from where it stopped, not from that layer (its names are then as good as at that depth)
EXPERTS_PART = 0.35  # of a layer's time from routes to routes: its experts, before the next layer's attention
@J
def weigh_rows(e2s, l, routes, until, sight, worth, per_miss, per_layer):
    """Ends the rows that no longer pay at layer l: of all prefixes of the rows the one with the largest sum of worth x chance - ms for the experts that only it misses here - ms for the layers to come. sight [row, 40]: the chance that a row counts, as seen at each layer."""
    best = total = 0.0; keep = 0
    for r in range(1, routes.shape[0]):
        if until[r] <= l: break
        own = 0
        for k in range(6):
            e = routes[r, k]
            if e < 0 or e2s[l, e] >= 0: continue
            new = True
            for q in range(r):
                for j in range(6): new = new and routes[q, j] != e
            own += new
        total += worth * sight[r, l] - per_miss * own - per_layer * (L - l)
        if total > best: best = total; keep = r
    for r in range(keep + 1, routes.shape[0]):
        if until[r] > l: until[r] = l

@J
def step(pool, d, rd, queue, nq, routes, until, near_e, near_p, far_e, far_p, next_e, next_p, par, stat, sight, ahead_e, ahead_p, ends, seats):
    """routes [40, rows, 6]; row r runs in the layers below until[r]. near_e/p [D, 40, K]: experts of layer T named one (D = 0), two, ... layers before it. far_e/p [40, K]: named before the step.
    next_e/p [40, K]: for the next step, offered once their layer has run in this one. Returns the number of names still queued."""
    window, near_low, near_most, far_low, far_most, next_low, next_most, next_from, gpu, extra, worth, per_miss, per_layer, stop_from, rows_run, ahead_low, ahead_most, ahead_gpu, ahead_early, ahead_hold, ahead_keep, pre_low, pre_most, pre_layers, pre_first, pre_rest = par; window = int(window); front = base = -1; ev_t, ev_T, ev_d = np.zeros(64), np.zeros(64, np.int64), np.zeros(64, np.int64)
    e2s, esc, ol, oe = pool[:4]; t = d[CLOCK]; t0 = t; seen = np.zeros(E, np.uint8); miss = np.empty(routes.shape[1] * 6, np.int64); prot = np.zeros(len(ol), np.uint8)
    if pre_low < 1:  # names of the first layers before the step starts: next_e/p those of the last token (known pre_first ms before), far_e/p those of all rows (pre_rest ms before)
        for T in range(int(pre_layers)): nq = offer(pool, rd, queue, nq, L - 1, T, next_e[T], next_p[T], pre_low, pre_most, FAR, prot, stat)
        nq = pump(d, rd, queue, nq, t0 - pre_first, t0 - pre_rest, window)
        for T in range(int(pre_layers)): nq = offer(pool, rd, queue, nq, L - 1, T, far_e[T], far_p[T], pre_low, pre_most, FAR, prot, stat)
        nq = pump(d, rd, queue, nq, t0 - pre_rest, t0, window)
    for l in range(L):
        if worth > 0 and l >= stop_from: weigh_rows(e2s, l, routes[l], until, sight, worth, per_miss, per_layer)
        n = 0
        for r in range(routes.shape[1]): n += until[r] > l or rows_run > 0
        stat[6] += n; cpu = t + ASK; busy_slots(rd, queue, nq, t, prot)
        nm = layer_pool(pool, rd, l, routes[l], until, prot, seen, miss, ends, seats); waiting = nm; f13 = cpu; f2 = cpu; need13 = nm * N13; need2 = nm * N2; stat[1] += nm
        gpu_unpacks = d[PACK] > 0; size_ = d[SIZE]
        if gpu_unpacks:
            mine = np.zeros(len(ol), np.uint8); asked = np.empty(E * (N13 + N2)); held_up = 0; late_ = nm
            for e in range(E):
                if seen[e] and rd[e2s[l, e], 3] > 0:
                    s = e2s[l, e]; mine[s] = 1; there = rd[s, 2] <= t; late_ += not there
                    if there:
                        for i in range(int(d[PACK + 2])):
                            if d[PACK + 3 + PIECES + i] == s: held_up += 1; break
            if late_ < d[PACK + 1]: d[SIZE] = 1.0
        for e in range(E):  # named before
            if not seen[e]: continue
            s = e2s[l, e]
            if rd[s, 3] > 0: pool[22][2 if rd[s, 2] > t else 3] += 1; comes(pool, l, e, 1)
            if rd[s, 2] > t:
                waiting += 1; stat[5] += 1; k = int(rd[s, 0])
                if k < N13: need13 += N13 - k; need2 += N2
                else:
                    f13 = max(f13, rd[s, 1])
                    if k < N13 + N2: need2 += N13 + N2 - k
                    else: f2 = max(f2, rd[s, 2])
                if rd[s, 3] == 1:
                    for i in range(nq):
                        if int(queue[i, 0]) == s: queue[i] = queue[nq - 1]; nq -= 1; break
                rd[s, 0] = N13 + N2; rd[s, 1] = rd[s, 2] = -1e9
            elif rd[s, 3] == 2: stat[3] += 1
            rd[s, 3] = 0
        i = 0
        while i < nq:  # names for this layer that were wrong
            if ol[int(queue[i, 0])] == l and queue[i, 2] < NEXT: nq = drop(pool, rd, queue, nq, i); stat[7] += 1
            else: i += 1
        for k in range(need13):
            f = issue(d, cpu, S13) + d[UNPACK]; f13 = max(f13, f)
            if gpu_unpacks: asked[k] = f
        if need13: d[BUSY13] = d[FREE]
        for k in range(need2):
            f = issue(d, cpu, S2) + d[UNPACK]; f2 = max(f2, f)
            if gpu_unpacks: asked[need13 + k] = f
        if need2: d[BUSY2] = d[FREE]
        if gpu_unpacks:
            waiting += held_up
            if waiting:
                plain_form = d[SIZE] != size_  # the few that this layer asked for came as they are; guesses come packed
                u13, u2 = unpacked(d, mine, asked, 0 if plain_form else need13, 0 if plain_form else need2, t + EXPERTS_PART * (RES[l] + ROW * n)); f13 = max(f13, u13); f2 = max(f2, u2)
            d[SIZE] = size_
        busy_slots(rd, queue, nq, t, prot)
        for e in range(E):
            if seen[e]: prot[e2s[l, e]] = 1
        for q in range(near_e.shape[0]):
            if l + 1 + q < L: nq = offer(pool, rd, queue, nq, l, l + 1 + q, near_e[q, l + 1 + q], near_p[q, l + 1 + q], near_low, near_most, NEAR, prot, stat)
        if far_low < 1:
            for T in range(l + 1, L):
                if nq >= far_most: break
                nq = offer(pool, rd, queue, nq, l, T, far_e[T], far_p[T], far_low, far_most, FAR, prot, stat)
        if next_low < 1 and l >= next_from:
            for T in range(l + 1):
                if nq >= next_most: break
                nq = offer(pool, rd, queue, nq, l, T, next_e[T], next_p[T], next_low, next_most, NEXT, prot, stat)
        plain = t + RES[l] + ROW * n + 0.0113 + gpu; end = plain; a13 = cpu; a2 = cpu; m = 0; D = ahead_e.shape[0]
        if waiting: stat[2] += 1; a13 = f13; a2 = f2
        ready = max(a13, a2)
        if ahead_low < 1 and ahead_early > 0 and l + 1 < L:
            end = max(end, plain + ahead_gpu)
            for j in range(D):
                if l + 1 + j < L: ev_t[m] = plain + ahead_gpu - ahead_early; ev_T[m] = l + 1 + j; ev_d[m] = j; m += 1
        if ahead_low < 1 and ahead_early == 0 and waiting:  # one layer after the other on what is in memory, while the next one ends before the reads do, or at most ahead_hold after them
            if ahead_keep == 0 or front <= l or front - base >= D: front = base = l
            s_ = t if front == l else t + EXPERTS_PART * (RES[l] + ROW * n)
            while front + 1 < L and front - base < D:
                s_ += RES[front] + ROW * n + 0.0113 + ahead_gpu + (gpu if front == l else 0.0)
                if s_ > ready + ahead_hold: break
                ev_t[m] = s_; ev_T[m] = front + 1; ev_d[m] = front - base; m += 1; front += 1
            if m: a13 = max(a13, ev_t[m - 1])  # the missing experts' kernels wait for it
        if waiting: end = max(end, max(a13 + A13[0] + A13[1] * n + A13[2] * waiting + A13[3] * RES[l], a2 + A2[0] + A2[1] * n + A2[2] * waiting + A2[3] * RES[l]))
        k = 0; stat[2] += 1000 * m; d[LOST + l] += end - plain; d[LOST + L + l] += waiting  # m counted in thousands
        for w in range(3):
            if w == 0: x, y = cpu, cpu
            elif w == 1: x, y = max(a13, cpu), max(a2, a13, cpu)
            else: x, y = max(a2, cpu) + LAUNCH, end
            if w == 1 and not waiting: continue
            while k < m and (ev_t[k] <= y or w == 2):
                at = ev_t[k]; T = ev_T[k]; nq = pump(d, rd, queue, nq, x, min(y, max(x, at)), window); x = max(x, at)
                i = 0
                while i < nq:
                    if ol[int(queue[i, 0])] == T and queue[i, 2] == NEAR and rd[int(queue[i, 0]), 0] == 0: nq = drop(pool, rd, queue, nq, i)
                    else: i += 1
                nq = offer(pool, rd, queue, nq, l, T, ahead_e[ev_d[k], T], ahead_p[ev_d[k], T], ahead_low, ahead_most, NEAR, prot, stat); k += 1
            nq = pump(d, rd, queue, nq, x, y, window)
        t = end
    for i in range(nq):  # names for the step that comes take their place among that step's
        if queue[i, 2] == NEXT: queue[i, 2] = FAR; queue[i, 1] -= 10 * L
    t += extra; stat[0] += t - t0; d[CLOCK] = t; return nq

@J
def join(ne, np_, until, w, held, out_e, out_p):
    """Per layer the chance that any of the rows needs an expert that is not in memory, from each row's candidates [row, 40, K]; the best first. w: a factor for each row's chances."""
    K = out_e.shape[1]; miss = np.empty(E)
    for T in range(L):
        miss[:] = 1.0
        for r in range(ne.shape[0]):
            if until[r] <= T: continue
            for k in range(ne.shape[2]):
                e = ne[r, T, k]
                if e >= 0: miss[e] *= 1 - w[r] * np_[r, T, k]
        for k in range(K): out_e[T, k] = -1; out_p[T, k] = 0
        for e in range(E):
            p = 1 - miss[e]
            if p < 0.02 or held[T, e] >= 0 or p <= out_p[T, K - 1]: continue
            k = K - 1
            while k > 0 and out_p[T, k - 1] < p: out_p[T, k] = out_p[T, k - 1]; out_e[T, k] = out_e[T, k - 1]; k -= 1
            out_p[T, k] = p; out_e[T, k] = e

@J
def expect(need, dense, w, until, soon, g_now, g_soon):
    """need = g_now x the chance that one of the rows uses an expert + g_soon x the chance that the answer uses it soon. dense [row, 40, 384] and soon [40, 384]: chances x 255; w: a factor for each row."""
    for l in range(L):
        for e in range(E):
            m = 1.0
            for r in range(dense.shape[0]):
                if until[r] > l: m *= 1 - w[r] * dense[r, l, e] / 255.0
            need[l, e] = g_now * (1 - m) + (g_soon * soon[l, e] / 255.0 if g_soon > 0 else 0.0)
