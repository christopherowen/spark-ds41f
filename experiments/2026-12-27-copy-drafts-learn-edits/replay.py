#!/usr/bin/env python3
"""Count the verification steps of recorded replies under today's drafting rules, and with a copy
drafter that learns the edits (learner.py).

Input: JSON lines, one conversation each: ``ids`` (tokens), ``turns`` ([first, end) of every reply)
and ``kinds`` ([first, end, class] spans of the replies). The text is fixed, as greedy text is: a
drafter changes how many steps it takes, never what it says.

Today's rules, from sampling/tilelang_copy.py, spec_decode/adaptive_verification.py and
scheduler/draft_depth.py: the longest match of 16 tokens or more is copied, 8 drafts first and twice
as many after each full acceptance; a step verifies at most the rows laid out for it a step earlier;
a match of 8 to 15 is spliced into DSpark's block where DSpark is unsure; DSpark drafts five, and
seven after two full steps; the cutoff drops drafts that are not worth their row.

Not recorded, so modelled: whether DSpark is right. ``Drafter`` draws one chance for every token and
every arm sees the same draws. Its parameters are fitted to recorded steps (fit.py).
"""
import argparse
import bisect
import json
import math
import random
import sys
from array import array
from collections import defaultdict
from multiprocessing import Pool

from learner import Learner, trust

GRAM, MIN_MATCH, MAX_RUN, INITIAL = 8, 16, 256, 8
DENSE, RECENT = 32768, 16384
PRIOR_HITS, PRIOR_TRIALS, DECAY = 19.0, 20.0, 0.9
SPLICE_CONF = 0.80


class Shape:
    """A cluster shape: its copy cap, the engine's row price and the recorded step time."""

    def __init__(self, name):
        self.name = name
        if name == "ring":  # tp4-ring: row cost 0.035, 2.5 times that at one stream
            self.cap, self.price, self.shared, self.online = 30, 0.0875, 0.035, False
        elif name == "one":  # tp1: every row reads experts from the drive
            self.cap, self.price, self.shared, self.online = 15, 0.41, 0.41, True
        elif name == "agentx":  # candidate-60 at the AgentX hour: cap 16, five drafts
            self.cap, self.price, self.shared, self.online = 16, 0.0875, 0.0875, False
        elif name == "ring-five":  # the ring before the seven-draft rule, as its rewrites were recorded
            self.cap, self.price, self.shared, self.online = 30, 0.0875, 0.035, False
        self.seven = name in ("ring", "one")
        self.costs = [self.cost(r) for r in range(80)]

    def cost(self, rows):
        if self.online:
            return 1.0 + self.price * rows
        c = self.price * min(rows, 8) + self.shared * max(0, min(rows, 16) - 8)
        return 1.0 + c + self.shared * (0.65 * max(0, min(rows, 32) - 16) + 0.5 * max(0, rows - 32))

    def times(self, live, dead):
        """The step in ms by three readings: recorded, the engine's own price, one Spark."""
        # Ring: 1.82 ms a live row, 25.2 ms at 3.4 rows, 31.1 at 5.6, 62.7 at whole-file copies.
        recorded = 20.0 + 1.82 * min(live, 8) + 1.4 * max(0, min(live, 17) - 8) + 1.0 * max(0, live - 17)
        return (recorded + 0.18 * dead, 20.0 * self.costs[live] + 0.18 * dead, 62.9 + 25.9 * live)


class History:
    def __init__(self, ids):
        self.ids = ids
        self.ends, self.short = {}, {}
        for p in range(GRAM, len(ids)):
            self.ends.setdefault(tuple(ids[p - GRAM : p]), []).append(p)
        for p in range(4, len(ids)):
            self.short.setdefault(tuple(ids[p - 4 : p]), []).append(p)

    def match(self, p, look):
        """copy_match and copy_index: (run, source) of the longest earlier match, or (0, -1)."""
        ids = self.ids
        ends = self.ends.get(tuple(ids[p - GRAM : p]), ())
        best = None
        low = p - RECENT if p > DENSE else 0
        for k in range(bisect.bisect_left(ends, p) - 1, max(-1, bisect.bisect_left(ends, p) - 400), -1):
            e = ends[k]
            run = GRAM
            while run < MAX_RUN and run + 8 <= e and ids[e - run - 8 : e - run] == ids[p - run - 8 : p - run]:
                run += 8
            while run < MAX_RUN and run < e and ids[e - 1 - run] == ids[p - 1 - run]:
                run += 1
            run = min(run, MAX_RUN)
            if e <= low and run < MIN_MATCH and not any((e - d) % 8 == 0 for d in range(run - 7)):
                continue
            score = (run, e + look if p - e >= look else p - e)
            if best is None or score > best[0]:
                best = (score, run, e)
        return (best[1], best[2]) if best else (0, -1)

    def near(self, p):
        """The latest match of 4 to 7 tokens: (run, source)."""
        ids = self.ids
        ends = self.short.get(tuple(ids[p - 4 : p]), ())
        best = (0, -1)
        k = bisect.bisect_left(ends, p)
        for e in reversed(ends[max(0, k - 48) : k]):
            run = 4
            while run < 8 and run < e and ids[e - 1 - run] == ids[p - 1 - run]:
                run += 1
            if run > best[0]:
                best = (run, e)
        return best


# Log-odds that a draft is right: level, spread, the part of the spread that carries on from token to
# token, and how much; the level where the text's own past says what comes (after a match of 4, 8 and
# 16 tokens or more), whatever the text; what a match takes away where it is wrong; ``fade`` is lost
# with every place in the block, ``late`` is what a sixth and seventh draft keep. Fitted in fit.py.
MODEL = {"level": 0.83, "spread": 0.865, "shared": 0.925, "carry": 0.979,
         "agree4": 4.05, "agree8": 4.05, "agree16": 4.05, "differ": 0.0, "fade": 0.453, "late": 0.9}
# The level of the text we have recorded steps for: prose 2.23 tokens a step, code 3.87, structured
# 5.45, tool use 3.70, all with five drafts. Agent transcripts keep the level fitted to AgentX.
LEVELS = {"prose": 0.72, "plain code": 2.3, "structured text": 4.3,
          "tool use: answers": 2.2, "tool use: calls": 2.2, "tool use: thinking": 2.2,
          "whole file, real commit": 2.3, "edit calls, real commit": 2.3, "rename, made up": 2.3,
          "one field in every record, made up": 4.3, "table to JSON, made up": 4.3,
          "JSON to table, made up": 4.3, "numbered list, made up": 4.3}


class Drafter:
    def __init__(self, history, a, b, model, seed, levels):
        rng = random.Random(seed)
        self.a = a
        self.q, self.u, self.v = array("d"), array("d"), array("d")
        self.model = model
        x = rng.gauss(0, 1)
        k, keep = model["carry"], math.sqrt(1 - model["carry"] ** 2)
        s1, s2 = math.sqrt(model["shared"]), math.sqrt(1 - model["shared"])
        self.matches = []
        self.fade = [math.exp(-model["fade"] * j) for j in range(8)]
        ids = history.ids
        for t in range(a, b):
            x = k * x + keep * rng.gauss(0, 1)
            z, noise = levels[t - a], model["spread"] * (s1 * x + s2 * rng.gauss(0, 1))
            run, e = history.match(t, 16)
            self.matches.append((run, e))
            if run < GRAM:
                run, e = history.near(t)
            if run >= 4:
                if ids[e] == ids[t]:
                    z = max(z, model["agree4" if run < 8 else "agree8" if run < 16 else "agree16"])
                else:
                    z -= model["differ"]
            self.q.append(1 / (1 + math.exp(-z - noise)))
            self.u.append(rng.random())
            self.v.append(rng.random())

    def draft(self, p, end, depth, late):
        """(how many drafts are right, their chances)."""
        right, chances, ok = 0, [], True
        for j in range(depth):
            i = p + j - self.a
            if p + j >= end:
                chances.append(0.5)
                ok = False
                continue
            q = self.q[i]
            f = self.fade[j] * q  # odds times exp(-fade j)
            q = f / (f + 1 - q) * (late if j >= 5 else 1.0)
            chances.append(q)
            ok = ok and self.u[i] < q
            right += ok
        return right, chances


class Arm:
    """name, what the learner may learn (None: today's rules), and its guards."""

    def __init__(self, name, kinds=None, solid=8, margin=1.0, prior=5.0, rows=True, hindsight=False, keep=0, least=MIN_MATCH, always=False,
                 recent=0):
        self.name, self.kinds, self.solid, self.margin = name, kinds, solid, margin
        self.keep = keep  # without a learner: the copy's size survives this many steps without one
        self.least = least  # and a match this long is enough within them
        self.always = always  # a full copy is taken whatever DSpark expects of its own drafts
        self.recent = recent  # the learner drafts only this many steps after a full copy
        self.prior, self.rows, self.hindsight = prior, rows, hindsight


ARMS = [
    Arm("today"),
    Arm("copies never refused", always=True),
    Arm("keeps its size", keep=8),
    Arm("resumes at 8 tokens", keep=8, least=8),
    Arm("resumes at 4 tokens", keep=8, least=4),
    Arm("find its place", ""),
    Arm("words", "w"),
    Arm("words, numbers", "wn"),
    Arm("words, numbers, pieces", "wnp"),
    Arm("all edits", "wnpf"),
    Arm("find its place, guarded", "", recent=8),
    Arm("all edits, guarded", "wnpf", recent=8),
    Arm("all edits, in hindsight", "wnpf", hindsight=True),
]


def survival_sum(chances):
    s, total = 1.0, 0.0
    for c in chances:
        s *= c
        total += s
    return total


def best_rate(chances, costs):
    """The most tokens a unit of time that a prefix of these drafts can bring."""
    s, total, best = 1.0, 1.0, 1.0 / costs[1]
    for j, c in enumerate(chances):
        s *= c
        total += s
        best = max(best, total / costs[2 + j])
    return best


def walk(hist, offs, blob, text, enc, a, b, drafter, arm, shape, kinds_at, depth_rule, out, late=0.75, trace=None, seen=None):
    """One reply. Adds to ``out[class]``: steps, tokens, rows, ms (three readings), copy steps."""
    ids, cap_max, costs = hist.ids, shape.cap, shape.costs
    learner = None
    if arm.kinds is not None:
        buf = bytearray(blob[: offs[a]])
        learner = Learner(buf, len(buf), arm.kinds)
        buf += blob[offs[a] : offs[a + 1]]
        learner.feed(offs[a], len(buf))
    p = a + 1  # the prompt's own pass gave the first token
    doublings, alloc, hits, trials, l_hits, l_trials = 0, 0, 0.0, 0.0, 0.0, 0.0
    full, depth, rate, since = 0, 5, None, 10**6
    while p < b:
        run, src = drafter.matches[p - a]
        since += 1
        if arm.keep and since <= arm.keep and run < MIN_MATCH:
            if run < arm.least:
                run, src = hist.near(p)
            exact = run >= arm.least
        else:
            exact = run >= MIN_MATCH
        if run >= MIN_MATCH and cap_max != 16:
            run, src = hist.match(p, cap_max)
        next_depth = 7 if depth_rule and full >= 2 else 5
        right, chances = drafter.draft(p, b, depth, late)
        d_yield = survival_sum(chances)
        est = (hits + PRIOR_HITS) / (trials + PRIOR_TRIALS)
        cap = min(INITIAL << doublings, cap_max)
        laid = max(alloc, depth)
        kind, tokens, conf, after, edits, shadow = "dspark", None, None, 0, False, None
        if exact:
            distance = p - src
            offered = min(cap, distance)
            if arm.always or survival_sum([est] * offered) >= d_yield:
                since = 0 if run >= MIN_MATCH or learner is None else since
                kind, tokens, conf = "copy", ids[src : src + offered], [est] * offered
                after = min(2 * cap, cap_max, distance)
        if learner is not None:
            if exact:
                learner.place(offs[src], offs[src] - offs[src - min(run, 64)])
            else:
                learner.seek()
            since = 0 if exact else since
            if arm.recent and since > arm.recent:
                pass
            elif learner.h is not None and (exact or learner.solid >= arm.solid or learner.diff):
                l_est = (l_hits + arm.prior) / (l_trials + arm.prior)  # right against foretold
                raw, marks, first, stopped = learner.draft(cap_max * 6)
                edits = first is not None
                if raw:
                    # The source's own tokens up to the first edit, new ones from there.
                    more, starts, k = [], [], bisect.bisect_left(offs, learner.h, 0, p + 1)
                    upto = first if edits else len(raw)
                    if offs[k] == learner.h:
                        while k < p and offs[k + 1] - learner.h <= upto:
                            more.append(ids[k])
                            starts.append((offs[k] - learner.h, offs[k + 1] - learner.h))
                            k += 1
                    base = starts[-1][1] if starts else 0
                    if base < len(raw):
                        ids_new, spans = enc(raw[base:])
                        more += ids_new
                        starts += [(base + s, base + e) for s, e in spans]
                    marks_at = dict(marks)
                    token = 0.97 if exact else trust(learner.solid if learner.diff is None else learner.diff[2])[1]
                    if exact:
                        marks_at[0] = est
                    l_conf, k = [], 0
                    where = sorted(marks_at)
                    for s, e in starts:
                        c = token
                        while k < len(where) and where[k] < e:
                            c = min(c, marks_at[where[k]])
                            k += 1
                        l_conf.append(c)
                    cut = len(more)
                    if not stopped and cut and cut < cap_max + 4:
                        cut -= 1  # the last token may be half a word
                else:
                    more, l_conf, cut = [], [], 0
                if seen is not None and cut and not exact:
                    ok = 0
                    while ok < cut and p + ok < b and more[ok] == ids[p + ok]:
                        ok += 1
                    seen.append((learner.solid, learner.agreed, learner.trial is not None, learner.diff is not None,
                                 marks[0][1], first == 0, sum(e <= (first or 0) for _, e in starts) if edits else -1,
                                 cut, ok, min(right, 5), run))
                l_conf = [min(0.98, c * l_est) for c in l_conf] if not exact else l_conf
                shadow = (more[:cut], l_conf[:cut])
                offered = min(cap, cut)
                if arm.hindsight:
                    ok, other = 0, right
                    while ok < cut and p + ok < b and more[ok] == ids[p + ok]:
                        ok += 1
                    if kind == "copy":
                        other = 0
                        while other < min(len(tokens), laid) and p + other < b and tokens[other] == ids[p + other]:
                            other += 1
                    if min(ok, laid, offered) > other:
                        kind, tokens, conf = "edit" if edits else "find", more[: min(offered, ok)], [0.98] * min(offered, ok)
                    if kind != "copy":
                        after = min(2 * cap, cap_max, ok) if kind != "dspark" else min(cap_max, max(0, ok - right))
                    offered = 0
                if offered:
                    mine = l_conf[:offered]
                    if kind == "copy":
                        # Where the two differ the learner put an edit in: its word against the source's.
                        take = more[:offered] != list(tokens[:offered]) and edits > 0
                        if take:
                            n = 0
                            while n < min(offered, len(tokens)) and more[n] == tokens[n]:
                                n += 1
                            take = n >= len(tokens) or n >= offered or l_conf[n] > 0.5
                    else:
                        rows = max(laid, 1)
                        take = best_rate(mine[:rows], costs) >= arm.margin * best_rate(chances[:rows], costs)
                    if take:
                        kind, tokens, conf = "edit" if edits else "find", more[:offered], mine
                        after = min(2 * cap, cap_max, max(cut, offered))
                    elif kind == "dspark" and arm.rows and offered >= 8 and best_rate(mine, costs) > best_rate(chances, costs):
                        after = offered  # DSpark's block now, the rows for the copy next
        if kind == "dspark":
            # The splice: a match of 8 to 15 behind the first unsure draft that differs from it.
            if GRAM <= run < MIN_MATCH and src >= 0:
                n = min(depth, p - src)
                agree = 0
                while agree < n and p + agree < b:
                    i = p + agree
                    if agree < right:
                        same = ids[src + agree] == ids[i]
                    else:
                        same = ids[src + agree] != ids[i] and drafter.v[i - a] < 0.7
                    if not same:
                        break
                    agree += 1
                chances = [max(c, 0.88) if j < agree else c for j, c in enumerate(chances)]
                if agree < n and chances[agree] < SPLICE_CONF:
                    chances = [0.82 if agree <= j < n else c for j, c in enumerate(chances)]
                    if agree <= right:
                        right = agree
                        while right < n and p + right < b and ids[src + right] == ids[p + right]:
                            right += 1
            live, s, e_tokens, best = 0, 1.0, 1.0, 1.0 / costs[1]
            survive = []
            for j, c in enumerate(chances):
                s *= c
                e_tokens += s
                survive.append(s)
                best = max(best, e_tokens / costs[2 + j])
            rate = best if rate is None else rate + 0.05 * (best - rate)
            cutoff = rate * shape.price * (1.0 if shape.online else 0.9)
            live = sum(x >= cutoff for x in survive)
            accepted = min(right, live)
            width = depth
        else:
            width = min(len(tokens), laid)
            s, e_tokens, best, best_k = 1.0, 1.0, 1.0 / costs[1], 0
            survive = []
            for j in range(width):
                s *= conf[j]
                e_tokens += s
                survive.append(s)
                if e_tokens / costs[2 + j] > best:
                    best, best_k = e_tokens / costs[2 + j], j + 1
            margin = costs[1 + best_k] - costs[max(1, best_k)] if best_k else 0
            cutoff = min(0.25, best * margin * 0.9)
            live = sum(x >= cutoff for x in survive[:best_k])
            width = best_k
            accepted = 0
            while accepted < live and p + accepted < b and tokens[accepted] == ids[p + accepted]:
                accepted += 1
            if live:
                if accepted >= live:
                    doublings = min(doublings + 1, 16)
                else:
                    doublings = max(doublings - 1, 0) if accepted >= INITIAL else 0
                if kind == "copy" or exact:
                    hits, trials = hits * DECAY + accepted, trials * DECAY + min(accepted + 1, live)
        if kind == "dspark":
            # A learner that still holds its place goes on nearly where it was.
            if since <= arm.keep:
                holds = None
            else:
                holds = learner is not None and learner.h is not None
            doublings = doublings if holds is None else max(doublings - 1, 0) if holds else 0
        take = min(accepted + 1, b - p)
        ms = shape.times(1 + live, width - live)
        row = out[kinds_at(p)]
        row["steps"] += 1
        row["tokens"] += take
        row["rows"] += 1 + live
        row[kind] += 1
        row[kind + " tokens"] += take
        row["refused"] += exact and kind == "dspark"
        row["ms"] += ms[0]
        row["ms price"] += ms[1]
        row["ms one"] += ms[2]
        if kind in ("edit", "find") and right + 1 > take and accepted < live:
            row["worse than dspark"] += 1
        if trace is not None:
            trace.append((p, kind, run, live, accepted, take, right, laid))
        full = full + 1 if accepted >= 5 else 0
        depth = next_depth
        alloc = after
        if shadow and not exact:  # what it proposed against what came, drafted or not
            for x, c, y in zip(shadow[0], shadow[1], ids[p : p + take]):
                l_hits, l_trials = l_hits * 0.97 + (x == y), l_trials * 0.97 + c / l_est
                if x != y:
                    break
        if learner is not None:
            start = len(learner.buf)
            learner.buf += blob[offs[p] : offs[p + take]]
            learner.feed(start, len(learner.buf))
        p += take


# ---- running ---------------------------------------------------------------------------------

_tok = _table = None


def tokenizer(path):
    global _tok, _table
    if _tok is None:
        from tokenizers import Tokenizer

        _tok = Tokenizer.from_file(path)
        chars = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        rest = [c for c in range(256) if c not in chars]
        back = {chr(c): c for c in chars} | {chr(256 + i): c for i, c in enumerate(rest)}
        added = {i: t.content for i, t in _tok.get_added_tokens_decoder().items()}
        _table = {}
        for text, i in _tok.get_vocab().items():
            _table[i] = added[i].encode() if i in added else bytes(back[c] for c in text)
    return _tok, _table


def encoder(tok):
    def enc(raw):
        text = raw.decode("utf-8", "ignore")
        got = tok.encode(text, add_special_tokens=False)
        spans, at = [], 0
        for i in got.ids:
            n = len(_table[i])
            spans.append((at, at + n))
            at += n
        return got.ids, spans

    return enc


def job(args):
    line, opts = args
    conv = json.loads(line)
    tok, table = tokenizer(opts["tokenizer"])
    ids = conv["ids"]
    hist = History(ids)
    offs, blob = array("q", [0]), bytearray()
    for i in ids:
        blob += table[i]
        offs.append(len(blob))
    spans = conv["kinds"]
    firsts = [s[0] for s in spans]
    shape = Shape(opts["shape"])
    results = []
    for n, (a, b) in enumerate(conv["turns"]):
        if b - a < 2:
            continue
        kinds_at = lambda p: spans[max(0, bisect.bisect_right(firsts, p) - 1)][2]  # noqa: E731
        for seed in range(opts["seeds"]):
            model = opts["model"]
            by = opts["levels"]
            levels = [by.get(kinds_at(t), model["level"]) for t in range(a, b)]
            drafter = Drafter(hist, a, b, model, f"{conv['id']}/{n}/{seed}", levels)
            row = {"id": conv["id"], "turn": n, "seed": seed, "set": conv.get("set", ""), "arms": {}}
            for arm in opts["arms"]:
                out = defaultdict(lambda: defaultdict(float))
                walk(hist, offs, blob, None, encoder(tok), a, b, drafter, arm, shape, kinds_at,
                     opts["depth_rule"], out, model["late"])
                row["arms"][arm.name] = {k: dict(v) for k, v in out.items()}
            results.append(row)
    return results


def run(lines, opts, procs):
    with Pool(procs) as pool:
        for rows in pool.imap_unordered(job, ((line, opts) for line in lines), chunksize=1):
            yield from rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", nargs="+")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shape", default="ring", choices=("ring", "one", "agentx", "ring-five"))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--procs", type=int, default=18)
    ap.add_argument("--arms", nargs="*", help="only these")
    ap.add_argument("--model", type=json.loads, default={}, help="changes to MODEL")
    ap.add_argument("--levels", type=json.loads, default={}, help="the drafter's level by class")
    ap.add_argument("--shift", type=float, default=0.0, help="add this to every level: a better or worse DSpark")
    args = ap.parse_args()
    opts = {"tokenizer": args.tokenizer, "shape": args.shape, "seeds": args.seeds,
            "model": MODEL | args.model | {"level": (MODEL | args.model)["level"] + args.shift}, "levels": {k: v + args.shift for k, v in (LEVELS | args.levels).items()}, "depth_rule": Shape(args.shape).seven,
            "arms": [x for x in ARMS if not args.arms or x.name in args.arms]}
    lines = [line for path in args.data for line in open(path)]
    lines.sort(key=len, reverse=True)
    n = 0
    with open(args.out, "w") as out:
        for row in run(lines, opts, args.procs):
            out.write(json.dumps(row) + "\n")
            n += 1
    print(n, "replies", file=sys.stderr)


if __name__ == "__main__":
    main()
