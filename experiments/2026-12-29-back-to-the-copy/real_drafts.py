"""Replay the copy-resumption rules of back.py on real DSpark drafts recorded in drafts.pkl.

Usage:
    python3 real_drafts.py DRAFTS.pkl CLIENT.json [OUT.json]

Checks:
1. Reconstructs each recorded request (at_once=1, 2, 4) from drafts.pkl and matches it to CLIENT.json.
2. Compares Rule("today") directly against the engine's actual recorded steps and rows in drafts.pkl.
3. Replays every rule of back.py at at_once=1 using real recorded DSpark drafts (taking the latest
   recorded step <= p when step boundaries shift, and reporting exact vs shifted step counts).
4. Replays multi-request steps (at_once=2 and at_once=4) under the engine's joint adaptive verification
   budget (price 0.20/row, 0.7x above knee 16, cap 31 rows/request) to ensure multi-stream safety.
"""

from __future__ import annotations

import bisect
import collections
import json
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import back  # noqa: E402


@dataclass
class RecordedStep:
    pos: int
    chosen: tuple[int, int, int]
    estimate: float
    own_drafts: list[int]
    own_chances: list[float]
    sent_drafts: list[int]
    sent_chances: list[float]
    sampled: int = 0
    verified: int = 0


@dataclass
class RecordedTrack:
    slot: int
    first_pos: int
    end_pos: int
    ids: list[int]
    steps: dict[int, RecordedStep]
    t_start: float
    t_end: float
    name: str = "unknown"
    at_once: int = 1


def compute_matches(ids: list[int], a: int, b: int, lookahead: int = 15, max_level: int = 256) -> list[tuple[int, int]]:
    """Exact replica of tilelang_copy.copy_match's (best_run, source) selection for positions p in a..b."""
    out: list[tuple[int, int]] = []
    for p in range(a, b + 1):
        best_score = -1
        best_run = 0
        best_src = -1
        full_last = p - lookahead
        if p > 1:
            for e in range(1, p):
                # Count exact suffix match ending at e vs p (up to max_level)
                if ids[e - 1] != ids[p - 1]:
                    continue
                run = 1
                lim = min(max_level, e, p)
                while run < lim and ids[e - 1 - run] == ids[p - 1 - run]:
                    run += 1
                priority = (e + lookahead) if e <= full_last else (p - e)
                score = (run << 32) | priority
                if score > best_score:
                    best_score = score
                    best_run = run
                    best_src = e
        out.append((best_run, best_src))
    return out


class RealDrafter:
    """Adapter presenting recorded DSpark drafts to back.walk()."""

    def __init__(self, track: RecordedTrack, fallback: str = "previous"):
        self.track = track
        self.ids = track.ids
        self.a = track.first_pos - 1  # prompt length; first offered step is at a + 1 == first_pos
        self.b = track.end_pos
        self.matches = compute_matches(self.ids, self.a, self.b)
        self.positions = sorted(track.steps)
        self.fallback = fallback
        self.exact_steps = 0
        self.shifted_in_block = 0
        self.previous_steps = 0

    def proposal(self, p: int, b: int, depth: int) -> tuple[list[int], list[float], str]:
        steps = self.track.steps
        if p in steps:
            st = steps[p]
            self.exact_steps += 1
            d = [int(x) for x in st.own_drafts[:depth]]
            c = [float(x) for x in st.own_chances[:depth]]
            while len(d) < depth:
                d.append(-1)
                c.append(0.0)
            return d, c, "exact"

        idx = bisect.bisect_right(self.positions, p) - 1
        p_rec = self.positions[max(0, idx)]
        st = steps[p_rec]
        delta = p - p_rec
        # If p lies inside p_rec's own DSpark block and all intermediate tokens matched DSpark's drafts,
        # the remaining suffix of own_drafts is literally what DSpark predicted for p..
        if 0 < delta < len(st.own_drafts) and all(
            p_rec + k < len(self.ids) and int(st.own_drafts[k]) == self.ids[p_rec + k]
            for k in range(delta)
        ):
            self.shifted_in_block += 1
            rem_d = [int(x) for x in st.own_drafts[delta:depth]]
            rem_c = [float(x) for x in st.own_chances[delta:depth]]
            # Fill tail up to depth using the tail confidence decay of st
            tail_c = rem_c[-1] * 0.75 if rem_c else 0.15
            while len(rem_d) < depth:
                rem_d.append(-1)
                rem_c.append(tail_c if self.fallback != "zero" else 0.01)
                tail_c *= 0.75
            return rem_d, rem_c, "shifted"

        self.previous_steps += 1
        c = [float(x) for x in st.own_chances[:depth]]
        while len(c) < depth:
            c.append((c[-1] * 0.75) if c else 0.1)
        if self.fallback == "zero":
            return [-1] * depth, c, "previous"
        # Count how many tokens DSpark got right at p_rec, and preserve that exact accuracy count at p
        rec_right = 0
        while (
            rec_right < len(st.own_drafts)
            and p_rec + rec_right < len(self.ids)
            and int(st.own_drafts[rec_right]) == self.ids[p_rec + rec_right]
        ):
            rec_right += 1
        d = [
            self.ids[p + j] if (j < rec_right and p + j < b) else -1
            for j in range(depth)
        ]
        return d, c, "previous"


def walk_real(track: RecordedTrack, R: back.Rule, fallback: str = "previous") -> dict:
    """Exact walk of back.py using real DSpark draft token IDs (including at changed spots!)."""
    dr = RealDrafter(track, fallback=fallback)
    ids, a, b = dr.ids, dr.a, dr.b
    p = a + 1
    full = 0
    laid = 5
    rate = None
    h = tr = hr = ht = h2 = t2 = 0.0
    dbl = 0
    cur = None
    words: dict[int, list[int]] = {}
    since = 0
    W = 32
    cap_max = R.cap or back.CAP
    f_h = [0.0] * 9
    f_t = [0.0] * 9
    eq = 0
    pend = None
    change = 10**9
    paid = 0.0
    same = 0.0
    fails = 0
    won = 0
    root = None
    steps = 0
    rows = 0
    tokens = 0
    copy_steps = 0
    resumed_steps = 0
    dead_rows = 0

    while p < b:
        run, src = dr.matches[p - a]
        depth = 7 if full >= 2 else 5
        own_d, conf, _mode = dr.proposal(p, b, depth)
        right = 0
        while right < depth and p + right < b and own_d[right] == ids[p + right]:
            right += 1

        exact = run >= 16
        T, C, Wd = None, conf, None
        n = depth
        after = 0
        dy = back.ssum(conf)
        kind = 0
        x = 8
        if exact:
            est = (h + back.PRIOR_H) / (tr + back.PRIOR_T)
            cap = cap_max if R.first else min(back.INITIAL << dbl, cap_max)
            o = min(cap, p - src)
            cur = src
            since = 0
            T = ids[src : src + o]
            C = [est] * o
            Wd = [0] * o
            kind = 1
            after = min(2 * cap, cap_max, p - src)
        elif R.need is not None and cur is not None and since <= (R.hold or 10**9):
            x, cur = back.locate(ids, p, cur, W, words if R.learn else None, root=root if R.gap else None)
            if x >= (R.need if not R.wait or won else R.wait) and not (R.fails and fails >= R.fails) and same >= (R.share or 0):
                e2 = (h2 + (R.prior or 0.88) * 10) / (t2 + 10)
                c0 = (f_h[x] + back.FIRST[x] * 4) / (f_t[x] + 4)
                o = min(cap_max, p - cur)
                T = ids[cur : cur + o]
                C = [min(c0, 1.0)] + [e2] * (o - 1)
                Wd = [0] * o
                kind = 2
        if T is not None:
            T, C = list(T), list(C)
            if R.learn:
                for j, t1 in enumerate(T):
                    if t1 in words and words[t1][1] >= (R.least or 1):
                        y, k = words[t1]
                        T[j] = y
                        C[j] = (k + 0.5 * hr) / (k + 0.5 * ht + 1)
                        Wd[j] = 1
            if R.over and change <= (R.near or 10**9):
                for j in range(min(depth, len(T))):
                    if p + j >= b or j > right:
                        break
                    # Real DSpark token ID at position j!
                    d = own_d[j]
                    if d < 0:
                        break
                    q, e = back.norm(conf[j]), back.norm(C[j])
                    if d == T[j]:
                        C[j] = max(e, q * e / (q * e + (1 - q) * (1 - e) * 0.3))
                        continue
                    odds = q / (1 - q) * (1 - e) / e
                    if odds > (R.odds or 1.0):
                        T[j] = d
                        C[j] = odds / (1 + odds)
                        Wd[j] = 2
                    else:
                        C[j] = e / (1 + 0.5 * odds)
            ok = (back.ssum(C) >= dy) if kind == 1 else back.rate_of(C) >= back.rate_of(conf) * (R.margin or 1.0)
            if kind == 1 and R.always:
                ok = True
            if ok:
                n = len(T)
            else:
                T, C, kind = None, conf, 0

        if (
            R.lay
            and cur is not None
            and not (R.fails and fails >= R.fails)
            and not (R.wait and not won)
            and since <= (R.hold or 10**9)
            and (kind == 2 or R.lay == 1 or x >= R.lay or (R.trust and paid >= R.trust))
            and kind != 1
        ):
            after = cap_max

        if T is None and 8 <= run < 16 and src >= 0:
            m = min(depth, p - src)
            ag = 0
            while ag < m and p + ag < b and own_d[ag] == ids[src + ag]:
                ag += 1
            spliced = list(own_d)
            C = [max(c, 0.88) if j < ag else c for j, c in enumerate(conf)]
            if ag < m and conf[ag] < 0.8:
                for j in range(ag, m):
                    spliced[j] = ids[src + j]
                    C[j] = 0.82
            right = 0
            while right < depth and p + right < b and spliced[right] == ids[p + right]:
                right += 1

        width = n if T is None else min(n, max(laid, 5))
        surv, s, e, best, bk = [], 1.0, 1.0, 1 / back.cost(1), 0
        for j in range(width):
            s *= C[j]
            surv.append(s)
            e += s
            if e / back.cost(2 + j) > best:
                best = e / back.cost(2 + j)
                bk = j + 1
        if T is None:
            rate = best if rate is None else rate + 0.05 * (best - rate)
            live = sum(x_ >= rate * back.PRICE for x_ in surv)
            acc = min(right, live)
            dbl = 0
        else:
            live = sum(x_ >= best * back.PRICE for x_ in surv[:bk])
            acc = 0
            while acc < live and p + acc < b and T[acc] == ids[p + acc]:
                acc += 1
            if live:
                if kind == 1 and not (R.over or R.learn):
                    h = h * back.DECAY + acc
                    tr = tr * back.DECAY + min(acc + 1, live)
                else:
                    for j in range(min(acc + 1, live)):
                        if Wd[j] == 1:
                            hr = hr * 0.9 + (j < acc)
                            ht = ht * 0.9 + 1
                        elif Wd[j] == 2:
                            pass
                        elif kind == 1:
                            h = h * 0.99 + (j < acc)
                            tr = tr * 0.99 + 1
                        elif j == 0:
                            f_h[x] = f_h[x] * 0.9 + (acc > 0)
                            f_t[x] = f_t[x] * 0.9 + 1
                        else:
                            h2 = h2 * 0.98 + (j < acc)
                            t2 = t2 * 0.98 + 1
                dbl = min(dbl + 1, 16) if acc >= live else max(dbl - 1, 0) if acc >= back.INITIAL else 0
        if kind == 2 or (kind == 1 and change <= 32):
            paid = paid * 0.8 + (acc >= 6)
        if kind == 2 and live:
            fails = 0 if acc >= min(4, live) else fails + 1
            won = 1 if acc >= min(4, live) else won
        take = min(acc + 1, b - p)
        steps += 1
        rows += 1 + live
        tokens += take
        copy_steps += int(kind == 1)
        resumed_steps += int(kind == 2)
        dead_rows += max(0, laid - live)

        for i in range(p, p + take):
            if cur is not None and cur < i:
                u, v = ids[cur], ids[i]
                change = change + 1 if u == v else 0
                same = same * (1 - 1 / (R.span or 32)) + (u == v or (u in words and words[u][0] == v)) / (R.span or 32)
                if u == v:
                    root = cur + 1 if eq >= 2 else root
                    eq += 1
                    words.pop(u, None)
                    if pend and eq >= 2:
                        w0, w1 = pend
                        words[w0] = [w1, 1]
                        pend = None
                else:
                    if u in words and words[u][0] == v:
                        words[u][1] += 1
                        eq += 1
                    else:
                        pend = (u, v) if eq >= 2 else None
                        eq = 0
                cur += 1
            if i + 1 < b and dr.matches[i + 1 - a][0] >= 16 and (i == p + take - 1 or not R.ends):
                if cur is None:
                    same = 0.4
                cur = root = dr.matches[i + 1 - a][1]
                since = 0
                fails = 0
        since += take
        full = full + 1 if acc >= 5 else 0
        laid = max(after, depth)
        p += take

    kind = "prose" if track.name in ("prose", "code") else "edit"
    vec = [steps, rows, tokens, steps - copy_steps - resumed_steps, copy_steps, resumed_steps, 0, 0, dead_rows]
    return {
        "steps": steps,
        "rows": rows,
        "tokens": tokens,
        "copy_steps": copy_steps,
        "resumed_steps": resumed_steps,
        "dead_rows": dead_rows,
        "ms": back.ms(kind, vec),
        "exact_steps": dr.exact_steps,
        "shifted_in_block": dr.shifted_in_block,
        "previous_steps": dr.previous_steps,
    }


def load_tracks(pkl_path: str, client_path: str) -> list[RecordedTrack]:
    records = []
    with open(pkl_path, "rb") as f:
        while True:
            try:
                records.append(pickle.load(f))
            except EOFError:
                break

    active: dict[int, RecordedTrack] = {}
    finished: list[RecordedTrack] = []
    last_offered_by_slot: dict[int, RecordedStep] = {}

    for rec in records:
        tag = rec[0]
        if tag == "judged":
            _, _ts, slots, num_sampled, verified = rec
            for i, slot in enumerate(slots.tolist()):
                if slot >= 0 and slot in last_offered_by_slot:
                    st = last_offered_by_slot[int(slot)]
                    st.sampled = int(num_sampled[i])
                    st.verified = int(verified[i])
        elif tag == "offered":
            _, ts, slots, lengths, chosen, estimates, own_d, own_c, drafts, chances, tokens = rec
            for i, slot_raw in enumerate(slots.tolist()):
                slot = int(slot_raw)
                if slot < 0:
                    continue
                length = int(lengths[i])
                first, arr = tokens[i]
                arr_list = arr.tolist() if arr is not None else []
                tr = active.get(slot)
                # Detect new request on the same slot
                if tr is None or first == 0 or length < tr.end_pos:
                    if tr is not None:
                        finished.append(tr)
                    ids = [0] * first + arr_list
                    tr = RecordedTrack(
                        slot=slot,
                        first_pos=length,
                        end_pos=length,
                        ids=ids,
                        steps={},
                        t_start=float(ts),
                        t_end=float(ts),
                    )
                    active[slot] = tr
                else:
                    if first < len(tr.ids):
                        tr.ids[first:length] = arr_list
                    else:
                        tr.ids.extend([0] * (first - len(tr.ids)))
                        tr.ids.extend(arr_list)
                    tr.end_pos = length
                    tr.t_end = float(ts)
                st = RecordedStep(
                    pos=length,
                    chosen=tuple(int(x) for x in chosen[i].tolist()),
                    estimate=float(estimates[i]),
                    own_drafts=[int(x) for x in own_d[i].tolist()],
                    own_chances=[float(x) for x in own_c[i].tolist()],
                    sent_drafts=[int(x) for x in drafts[i].tolist()],
                    sent_chances=[float(x) for x in chances[i].tolist()],
                )
                tr.steps[length] = st
                last_offered_by_slot[slot] = st

    finished.extend(active.values())
    finished.sort(key=lambda t: t.t_start)

    # Match against client.json requests (skip warm-up which ran before ON was created)
    client_reqs = [r for r in json.load(open(client_path)) if r["name"] != "warm-up"]
    # Append final sampled token if needed and match by prompt length + completion length / timing
    used = set()
    for req in client_reqs:
        p_len = req["prompt"]
        c_len = req["out"]
        best_idx = None
        best_err = 10**9
        for idx, tr in enumerate(finished):
            if idx in used:
                continue
            err = abs((tr.first_pos - p_len)) * 10 + abs((tr.end_pos - (p_len + c_len)))
            if err < best_err:
                best_err = err
                best_idx = idx
        if best_idx is not None and best_err < 100:
            used.add(best_idx)
            finished[best_idx].name = req["name"]
            finished[best_idx].at_once = int(req["at_once"])

    return [tr for i, tr in enumerate(finished) if i in used]


def walk_joint(tracks: list[RecordedTrack], R: back.Rule) -> dict:
    """Step 2..4 concurrent requests together under the engine's joint adaptive verification budget.

    Matches adaptive_verification.py on one Spark:
      step_cost(rows) = 1.0 + 0.20 * min(rows, 16) + 0.14 * max(0, rows - 16)
      admit draft slots across all active requests in descending survival probability order
      maximising (num_reqs + sum(surv)) / step_cost(num_reqs + admitted), capped at 32 total rows.
    """
    n_req = len(tracks)
    drs = [RealDrafter(tr) for tr in tracks]
    p = [dr.a + 1 for dr in drs]
    b = [dr.b for dr in drs]
    full = [0] * n_req
    laid = [5] * n_req
    h = [0.0] * n_req
    tr_cnt = [0.0] * n_req
    hr = [0.0] * n_req
    ht = [0.0] * n_req
    h2 = [0.0] * n_req
    t2 = [0.0] * n_req
    dbl = [0] * n_req
    cur: list[int | None] = [None] * n_req
    words: list[dict[int, list[int]]] = [{} for _ in range(n_req)]
    since = [0] * n_req
    f_h = [[0.0] * 9 for _ in range(n_req)]
    f_t = [[0.0] * 9 for _ in range(n_req)]
    eq = [0] * n_req
    pend: list[tuple[int, int] | None] = [None] * n_req
    change = [10**9] * n_req
    paid = [0.0] * n_req
    same = [0.0] * n_req
    fails = [0] * n_req
    won = [0] * n_req
    root: list[int | None] = [None] * n_req
    W = 32
    cap_max = R.cap or back.CAP

    def joint_cost(rows: int) -> float:
        return 1.0 + 0.20 * min(rows, 16) + 0.14 * max(0, rows - 16)

    steps = 0
    total_rows = 0
    total_tokens = 0
    while any(p[r] < b[r] for r in range(n_req)):
        active = [r for r in range(n_req) if p[r] < b[r]]
        proposals = {}
        candidates = []  # (surv, r, j)
        for r in active:
            dr = drs[r]
            ids, a_r, b_r, p_r = dr.ids, dr.a, b[r], p[r]
            run, src = dr.matches[p_r - a_r]
            depth = 7 if full[r] >= 2 else 5
            own_d, conf, _ = dr.proposal(p_r, b_r, depth)
            right = 0
            while right < depth and p_r + right < b_r and own_d[right] == ids[p_r + right]:
                right += 1
            exact = run >= 16
            T, C, Wd = None, conf, None
            n = depth
            after = 0
            dy = back.ssum(conf)
            kind = 0
            x = 8
            if exact:
                est = (h[r] + back.PRIOR_H) / (tr_cnt[r] + back.PRIOR_T)
                cap = cap_max if R.first else min(back.INITIAL << dbl[r], cap_max)
                o = min(cap, p_r - src)
                cur[r] = src
                since[r] = 0
                T = ids[src : src + o]
                C = [est] * o
                Wd = [0] * o
                kind = 1
                after = min(2 * cap, cap_max, p_r - src)
            elif R.need is not None and cur[r] is not None and since[r] <= (R.hold or 10**9):
                x, cur[r] = back.locate(ids, p_r, cur[r], W, words[r] if R.learn else None, root=root[r] if R.gap else None)
                if x >= (R.need if not R.wait or won[r] else R.wait) and not (R.fails and fails[r] >= R.fails) and same[r] >= (R.share or 0):
                    e2 = (h2[r] + (R.prior or 0.88) * 10) / (t2[r] + 10)
                    c0 = (f_h[r][x] + back.FIRST[x] * 4) / (f_t[r][x] + 4)
                    o = min(cap_max, p_r - cur[r])
                    T = ids[cur[r] : cur[r] + o]
                    C = [min(c0, 1.0)] + [e2] * (o - 1)
                    Wd = [0] * o
                    kind = 2
            if T is not None:
                T, C = list(T), list(C)
                if R.learn:
                    for j, t1 in enumerate(T):
                        if t1 in words[r] and words[r][t1][1] >= (R.least or 1):
                            y, k = words[r][t1]
                            T[j] = y
                            C[j] = (k + 0.5 * hr[r]) / (k + 0.5 * ht[r] + 1)
                            Wd[j] = 1
                if R.over and change[r] <= (R.near or 10**9):
                    for j in range(min(depth, len(T))):
                        if p_r + j >= b_r or j > right:
                            break
                        d = own_d[j]
                        if d < 0:
                            break
                        q, e = back.norm(conf[j]), back.norm(C[j])
                        if d == T[j]:
                            C[j] = max(e, q * e / (q * e + (1 - q) * (1 - e) * 0.3))
                            continue
                        odds = q / (1 - q) * (1 - e) / e
                        if odds > (R.odds or 1.0):
                            T[j] = d
                            C[j] = odds / (1 + odds)
                            Wd[j] = 2
                        else:
                            C[j] = e / (1 + 0.5 * odds)
                ok = (back.ssum(C) >= dy) if kind == 1 else back.rate_of(C) >= back.rate_of(conf) * (R.margin or 1.0)
                if kind == 1 and R.always:
                    ok = True
                if ok:
                    n = len(T)
                else:
                    T, C, kind = None, conf, 0
            if (
                R.lay
                and cur[r] is not None
                and not (R.fails and fails[r] >= R.fails)
                and not (R.wait and not won[r])
                and since[r] <= (R.hold or 10**9)
                and (kind == 2 or R.lay == 1 or x >= R.lay or (R.trust and paid[r] >= R.trust))
                and kind != 1
            ):
                after = cap_max
            spliced = list(own_d)
            if T is None and 8 <= run < 16 and src >= 0:
                m = min(depth, p_r - src)
                ag = 0
                while ag < m and p_r + ag < b_r and own_d[ag] == ids[src + ag]:
                    ag += 1
                C = [max(c, 0.88) if j < ag else c for j, c in enumerate(conf)]
                if ag < m and conf[ag] < 0.8:
                    for j in range(ag, m):
                        spliced[j] = ids[src + j]
                        C[j] = 0.82
                right = 0
                while right < depth and p_r + right < b_r and spliced[right] == ids[p_r + right]:
                    right += 1
            width = n if T is None else min(n, max(laid[r], 5))
            s = 1.0
            surv = []
            for j in range(width):
                s *= C[j]
                surv.append(s)
                candidates.append((s, r, j))
            proposals[r] = (T, C, Wd, kind, x, right, after, depth, surv)

        # Joint budget across active requests (max 32 CUDA-graph rows on TP=1)
        candidates.sort(key=lambda item: -item[0])
        max_drafts = max(0, 32 - len(active))
        candidates = candidates[:max_drafts]
        e_tok = float(len(active))
        best_rate = e_tok / joint_cost(len(active))
        best_k = 0
        for k, (sv, _, _) in enumerate(candidates, 1):
            e_tok += sv
            rate = e_tok / joint_cost(len(active) + k)
            if rate > best_rate:
                best_rate = rate
                best_k = k
        admitted_rows = len(active) + best_k
        marg = joint_cost(admitted_rows) - joint_cost(admitted_rows - 1) if best_k > 0 else 0.20
        cutoff = best_rate * marg
        admitted_by_req = collections.Counter(r for _, r, _ in candidates[:best_k])

        steps += 1
        step_rows = len(active)
        for r in active:
            dr = drs[r]
            ids, a_r, b_r, p_r = dr.ids, dr.a, b[r], p[r]
            T, C, Wd, kind, x, right, after, depth, surv = proposals[r]
            cap_r = admitted_by_req[r]
            live = 0
            while live < cap_r and live < len(surv) and surv[live] >= cutoff:
                live += 1
            step_rows += live
            if T is None:
                acc = min(right, live)
                dbl[r] = 0
            else:
                acc = 0
                while acc < live and p_r + acc < b_r and T[acc] == ids[p_r + acc]:
                    acc += 1
                if live:
                    if kind == 1 and not (R.over or R.learn):
                        h[r] = h[r] * back.DECAY + acc
                        tr_cnt[r] = tr_cnt[r] * back.DECAY + min(acc + 1, live)
                    else:
                        for j in range(min(acc + 1, live)):
                            if Wd[j] == 1:
                                hr[r] = hr[r] * 0.9 + (j < acc)
                                ht[r] = ht[r] * 0.9 + 1
                            elif Wd[j] == 2:
                                pass
                            elif kind == 1:
                                h[r] = h[r] * 0.99 + (j < acc)
                                tr_cnt[r] = tr_cnt[r] * 0.99 + 1
                            elif j == 0:
                                f_h[r][x] = f_h[r][x] * 0.9 + (acc > 0)
                                f_t[r][x] = f_t[r][x] * 0.9 + 1
                            else:
                                h2[r] = h2[r] * 0.98 + (j < acc)
                                t2[r] = t2[r] * 0.98 + 1
                    dbl[r] = min(dbl[r] + 1, 16) if acc >= live else max(dbl[r] - 1, 0) if acc >= back.INITIAL else 0
            if kind == 2 or (kind == 1 and change[r] <= 32):
                paid[r] = paid[r] * 0.8 + (acc >= 6)
            if kind == 2 and live:
                fails[r] = 0 if acc >= min(4, live) else fails[r] + 1
                won[r] = 1 if acc >= min(4, live) else won[r]
            take = min(acc + 1, b_r - p_r)
            total_tokens += take
            for i in range(p_r, p_r + take):
                if cur[r] is not None and cur[r] < i:
                    u, v = ids[cur[r]], ids[i]
                    change[r] = change[r] + 1 if u == v else 0
                    same[r] = same[r] * (1 - 1 / (R.span or 32)) + (u == v or (u in words[r] and words[r][u][0] == v)) / (R.span or 32)
                    if u == v:
                        root[r] = cur[r] + 1 if eq[r] >= 2 else root[r]
                        eq[r] += 1
                        words[r].pop(u, None)
                        if pend[r] and eq[r] >= 2:
                            w0, w1 = pend[r]
                            words[r][w0] = [w1, 1]
                            pend[r] = None
                    else:
                        if u in words[r] and words[r][u][0] == v:
                            words[r][u][1] += 1
                            eq[r] += 1
                        else:
                            pend[r] = (u, v) if eq[r] >= 2 else None
                            eq[r] = 0
                    cur[r] += 1
                if i + 1 < b_r and dr.matches[i + 1 - a_r][0] >= 16 and (i == p_r + take - 1 or not R.ends):
                    if cur[r] is None:
                        same[r] = 0.4
                    cur[r] = root[r] = dr.matches[i + 1 - a_r][1]
                    since[r] = 0
                    fails[r] = 0
            since[r] += take
            full[r] = full[r] + 1 if acc >= 5 else 0
            laid[r] = max(after, depth)
            p[r] += take
        total_rows += step_rows

    ms = 50.0 * steps + 18.1 * total_rows
    return {"steps": steps, "rows": total_rows, "tokens": total_tokens, "ms": ms}


def print_calibration(tracks: list[RecordedTrack]) -> None:
    print("\n=== 4. EMPIRICAL T=0 DSPARK CONFIDENCE CALIBRATION (first draft & prefix survival) ===")
    bins = [(0.0, 0.15), (0.15, 0.25), (0.25, 0.35), (0.35, 0.50), (0.50, 0.70), (0.70, 1.01)]
    for group_name, pred in (
        ("fresh-prose", lambda t: t.at_once == 1 and t.name == "prose"),
        ("fresh-code", lambda t: t.at_once == 1 and t.name == "code"),
        ("edits-solo", lambda t: t.at_once == 1 and t.name in ("edit-code", "edit-prose", "types", "docstrings", "f-strings", "three changes", "past tense")),
    ):
        sub = [t for t in tracks if pred(t)]
        counts = [[0, 0, 0.0] for _ in bins]  # [hits, total, sum_conf]
        for tr in sub:
            for p_pos, st in tr.steps.items():
                # Check draft 0 unconditional and draft j conditional on 0..j-1 right
                surv = 1.0
                for j, (tok, conf) in enumerate(zip(st.own_drafts, st.own_chances)):
                    if tok < 0 or p_pos + j >= len(tr.ids):
                        break
                    surv *= conf
                    hit = int(tok == tr.ids[p_pos + j])
                    for bi, (lo, hi) in enumerate(bins):
                        if lo <= conf < hi:
                            counts[bi][0] += hit
                            counts[bi][1] += 1
                            counts[bi][2] += conf
                            break
                    if not hit:
                        break
        parts = []
        for (lo, hi), (hits, tot, sc) in zip(bins, counts):
            if tot:
                parts.append(f"[{lo:.2f},{hi:.2f}): conf={sc/tot:.2f}->acc={hits/tot:.2f} (n={tot})")
        print(f"  {group_name:12s}: " + " | ".join(parts))


def main() -> None:
    pkl_path, client_path = sys.argv[1], sys.argv[2]
    out_path = sys.argv[3] if len(sys.argv) > 3 else None
    tracks = load_tracks(pkl_path, client_path)
    solo = [t for t in tracks if t.at_once == 1]
    print(f"Loaded {len(tracks)} recorded requests ({len(solo)} at_once=1, {sum(t.at_once==2 for t in tracks)} at_once=2, {sum(t.at_once==4 for t in tracks)} at_once=4)")

    print("\n=== 1. ENGINE RECORDING VS REPLAY 'today' (at_once=1) ===")
    print(f"{'request':16s} {'rec_steps':>9s} {'rep_steps':>9s} {'rec_rows':>9s} {'rep_rows':>9s} {'tokens':>7s} {'exact%':>7s}")
    for tr in solo:
        rec_steps = len(tr.steps)
        rec_rows = sum(1 + max(0, st.verified) for st in tr.steps.values())
        rep = walk_real(tr, back.RULES[0])
        ex_pct = 100.0 * rep["exact_steps"] / max(1, rep["steps"])
        print(f"{tr.name:16s} {rec_steps:9d} {rep['steps']:9d} {rec_rows:9d} {rep['rows']:9d} {rep['tokens']:7d} {ex_pct:6.1f}%")

    print("\n=== 2. SOLO RULES ON REAL DRAFTS (speed % vs today | step reduction % | exact+shifted share) ===")
    key_names = [t.name for t in solo]
    header = f"{'rule':36s} " + " ".join(f"{n[:11]:>11s}" for n in key_names)
    print(header)
    summary: dict[str, dict] = {}
    base_res = {t.name: walk_real(t, back.RULES[0]) for t in solo}
    for R in back.RULES:
        summary[R.name] = {}
        cells = []
        for tr in solo:
            res = walk_real(tr, R)
            res_zero = walk_real(tr, R, fallback="zero")
            b_ms = base_res[tr.name]["ms"]
            gain = 100.0 * (b_ms / res["ms"] - 1.0)
            gain_zero = 100.0 * (b_ms / res_zero["ms"] - 1.0)
            real_share = 100.0 * (res["exact_steps"] + res["shifted_in_block"]) / max(1, res["steps"])
            summary[R.name][tr.name] = {
                **res,
                "gain_pct": round(gain, 2),
                "gain_zero_fallback_pct": round(gain_zero, 2),
                "real_draft_step_pct": round(real_share, 1),
            }
            cells.append(f"{gain:+6.1f}/{real_share:3.0f}%")
        print(f"{R.name:36s} " + " ".join(f"{c:>11s}" for c in cells))

    print("\n=== 3. MULTI-REQUEST JOINT BUDGET (at_once=2 and at_once=4) ===")
    c2 = [t for t in tracks if t.at_once == 2]
    c4 = [t for t in tracks if t.at_once == 4]
    if c2 or c4:
        b2 = walk_joint(c2, back.RULES[0]) if c2 else None
        b4 = walk_joint(c4, back.RULES[0]) if c4 else None
        for R in back.RULES:
            r2 = walk_joint(c2, R) if c2 else None
            r4 = walk_joint(c4, R) if c4 else None
            g2 = 100.0 * (b2["ms"] / r2["ms"] - 1.0) if r2 and b2 else 0.0
            g4 = 100.0 * (b4["ms"] / r4["ms"] - 1.0) if r4 and b4 else 0.0
            summary[R.name]["_joint_c2"] = {**(r2 or {}), "gain_pct": round(g2, 2)}
            summary[R.name]["_joint_c4"] = {**(r4 or {}), "gain_pct": round(g4, 2)}
            print(f"{R.name:36s} | C=2: {g2:+6.2f}% (steps {r2['steps'] if r2 else 0:3d}, rows {r2['rows'] if r2 else 0:4d}) | C=4: {g4:+6.2f}% (steps {r4['steps'] if r4 else 0:3d}, rows {r4['rows'] if r4 else 0:4d})")

    print_calibration(tracks)

    if out_path:
        Path(out_path).write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
