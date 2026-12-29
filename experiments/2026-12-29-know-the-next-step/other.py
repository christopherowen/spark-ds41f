"""usage: other.py row|rate|mix|ramp|cached|turns|price|pairs MIX.pkl|ROWS.pkl...    A rule for the choice of victims on recordings that chose none of its numbers: whole boots, prompts and answers in their order, with the slots of one and of two Sparks (5,869 and 10,240).
row: each request's own uses from two requests on, with a least count for what most prompts use. price: how firmly what most prompts use is held in the pair weights. pairs: today's rule against none. rate: the least count goes to what a prompt of so many rows uses with that chance.
MIX.pkl: per group of questions its name, how many were asked at once, and the routes of every step (mix.py of 2026-12-29-prompt-victims-last-step). rows.pkl of split.py also knows whose rows are whose; with mix.pkl a step's rows are split evenly among its requests. Only experts are counted, no times;
"cost": them at two Sparks' prices, 0.8 ms before a first token, 0.4 in an answer alone and 0.2 beside others, and on one Spark 1.1 ms for all."""
import pickle, sys
from walk import *
import sim
from multiprocessing import get_context

PROMPT_ROWS = {5869: int(os.environ.get("PROMPT_ROWS", 32)), 10240: 64}  # prefill_protect_rows of config/cluster.json: more rows than this go by the prompt's rule
def walk_boot(groups, slots, own=False, floor=0., own_share=.9, own_rows=0, share=.75, weight=1 / 6, least=0., mix=(.5, 24., 0.), ramp=0, answer_only=False, turn=None, between=False, alone=False):
    """own: from two requests on, each one's own uses choose, and count at least ``floor`` for what ``own_share`` of the prompts used. share, weight: what so many of the prompts used has at least this pair weight. least: below 0, no pair weights. mix: what an own use counts, the rows after which it counts half, and the part of the pool's common score that stays. ramp: that part fades with the rows that the requests have had, prompt and answer, to a half every so many, and the own uses come up from a quarter to a half; answer_only: the prompt's rows do not count, as if it had been in memory from an earlier turn. turn: the second half of every answer is asked as the conversation's next turn, with other seats. The recording has no real second turns, so it goes on with its text where a real one would bring a new question. "new": it starts without counts and rows; "kept": with those of its turn before. between: another group runs before that turn. alone: own uses choose with one request as well. Then only the second halves are counted."""
    pool = new_pool(slots, HOT); rd = new_reads(slots); prot, seen, miss = np.zeros(slots, np.uint8), np.zeros(E, np.uint8), np.empty(6 * 8192, np.int64); prompts = Prompts(pool, rd, slots, hold=share, hold_own=own_share, hold_rows=own_rows); out = []; pool[18][10] = weight; pool[18][11] = least
    parts = [(g, 0, len(g["steps"]), "whole") for g in groups]
    if turn:
        many = [g for g in groups if g["n"] > 1]; parts = []
        for i, g in enumerate(groups):
            half = len(g["steps"]) // 2; other = next(o for o in groups[i + 1:] + groups[:i] if o["n"] == g["n"] and o["name"] != g["name"]) if g["n"] not in (8,) else many[0]
            parts += [(g, 0, half, "first")] + [(other, 0, len(other["steps"]), "between")] * between + [(g, half, len(g["steps"]), "second")]
    for g, lo, hi, kind in parts:
        pool[8][:] = 1; pool[23][:] = 0; pool[14][:] = -1; before = after = steps = 0; by = np.zeros(4)
        if kind == "second" and turn == "kept": pool[17][:], seen_rows = saved
        else: pool[17][:] = 0; seen_rows = 0
        for i, st in enumerate(g["steps"][lo:hi]):
            q = len(st["seats"]) if st.get("seats") else max(1, st["reqs"] or g["n"]); several = own and (q > 1 or alone); c = .5 ** (seen_rows / ramp) if ramp else 0.; pool[18][:3] = (mix if not ramp else (.5 - .25 * c, 24., c)) if several else (0., 32., 1.); top = max((len(x) for x in st["ids"].values()), default=0); seen_rows += 0 if answer_only and i == 0 else (sum(st["rows"]) if st.get("rows") else top) / q; pool[18][7] = floor if several else 0.; pool[22][0] += 1; m = 0
            for l in sorted(st["ids"]):
                if l >= L: continue
                ids = st["ids"][l].astype(np.int64)
                if ids.ndim == 1 or len(ids) > PROMPT_ROWS[slots]:  # a prompt that runs as such, or a step of so many rows, dead ones among them, that it goes by the prompt's rule
                    x = np.unique(ids[ids >= 0]); m += (pool[0][l, x] < 0).sum(); prefill_layer(pool, l, x); pool[15][l] = 1 << 60
                    if ids.ndim == 1 or i == 0 or len(ids) > 64: prompts.count(l, x)
                    continue
                live = ids[:, 0] >= 0; n = int(live.sum())
                if not n: continue
                k = min(q, n, SEATS); ends = np.array([n * (j + 1) // k for j in range(k)]); seats = np.arange(k); prot[:] = 0
                if st.get("seats") and live[sum(st["rows"]):].sum() == 0:  # split.py knows whose rows they are; a row that stopped earlier is marked in its place
                    at = np.cumsum(st["rows"]); ends = np.array([live[:x].sum() for x in at]); some = np.diff(ends, prepend=0) > 0; ends, seats = ends[some], np.array(st["seats"])[some] % SEATS
                m += layer_pool(pool, rd, l, np.ascontiguousarray(ids[live]), np.full(n, L), prot, seen, miss, ends, seats)
                if i == 0: pool[15][l] = 1 << 60; prompts.count(l, ids)
            if i == 0: before = m
            else: after += m; steps += 1; by[np.searchsorted((12, 32, 64), steps)] += m
        if kind == "first": saved = pool[17].copy(), seen_rows
        if kind in ("whole", "second"): out.append((before, after, steps, *by))
    return np.array(out, float)
def job(a): name, run, slots, rule = a; return a[:3], walk_boot(pickle.load(open(run, "rb")), slots, **rule)
if __name__ == "__main__":
    today = {"today": {}}
    RULES = today | ({"own uses": dict(own=True)} | {f"at least {f} from {s}": dict(own=True, floor=f, own_share=s) for f, s in ((.3, .9), (.2, .9), (.5, .9), (1., .9), (.3, .8), (.3, .95))} if sys.argv[1] == "row" else {"own uses": dict(own=True), "at least 0.3 from 0.9": dict(own=True, floor=.3)} | {f"own uses x {a}, {b:.0f} rows, common x {c}": dict(own=True, mix=(a, b, c)) for a, b, c in ((.5, 16, 0.), (.25, 24, .5), (.5, 24, .1), (.25, 24, 1.))} | {f"0.3 from {s}, {r} rows": dict(own=True, floor=.3, own_share=s, own_rows=r) for r, s in ((20, .9), (20, .75))} if sys.argv[1] == "rate" else {f"own uses x {a}, {b:.0f} rows, common x {c}": dict(own=True, mix=(a, b, c)) for a, b, c in ((.5, 24, 0.), (.25, 24, .5), (.5, 24, .5), (.1, 24, 1.), (.25, 24, 1.), (.5, 24, 1.), (.25, 48, .5), (.5, 48, 0.))} if sys.argv[1] == "mix" else {"own uses": dict(own=True), "own uses x 0.25, common x 1": dict(own=True, mix=(.25, 24, 1.)), "own uses x 0.5, common x 0.1": dict(own=True, mix=(.5, 24, .1))} | {f"common fades, {r} rows": dict(own=True, ramp=r) for r in (12, 24, 48, 96, 192)} if sys.argv[1] == "ramp" else {f"common fades, {r} rows of the answer": dict(own=True, ramp=r, answer_only=True) for r in (96, 192, 384)} | {"common fades, 192 rows": dict(own=True, ramp=192)} if sys.argv[1] == "cached" else {f"{n}{', another group between' * w}": r | dict(between=w) for w in (False, True) for n, r in (("today", dict(turn="new")), ("new rows only", dict(own=True, ramp=192, turn="new")), ("counts kept", dict(own=True, ramp=192, turn="kept")), ("kept, own alone", dict(own=True, turn="kept")), ("kept, also with one", dict(own=True, ramp=192, turn="kept", alone=True)), ("new rows, also with one", dict(own=True, ramp=192, turn="new", alone=True)))} if sys.argv[1] == "turns" else {"no pair weights": dict(least=-1.), "nothing held": dict(weight=0.)} if sys.argv[1] == "pairs" else
        {"nothing held": dict(weight=0.)} | {f"from {s}, weight {w:.2f}": dict(share=s, weight=w) for s, w in ((.75, 1 / 3), (.75, 1.), (.75, 2.), (.5, 1 / 6), (.5, 1 / 3), (.5, 1.), (.25, 1 / 6), (.25, 1 / 3), (.9, 1 / 3), (.9, 1.), (.9, 2.))})
    with get_context("fork").Pool(int(os.environ.get("WORKERS", 10))) as w: got = dict(w.imap_unordered(job, [(n, run, slots, r) for run in sys.argv[2:] for slots in (5869, 10240) for n, r in RULES.items()]))
    for run in sys.argv[2:]:
        G = pickle.load(open(run, "rb")); many = np.array([g["n"] for g in G]); name = np.array([g["name"] for g in G]); long = np.array([g["name"][:4] in ("copy", "ask1", "ask4") for g in G])
        for slots in (5869, 10240):
            print(f"\n{run.split('/')[-2]}, {slots} slots: experts not in memory for a group, before the first token / in the answers", flush=True); b = got["today", run, slots]
            for n in RULES:
                x = got[n, run, slots]; line = []; b = got["today, another group between" if n.endswith("between") else "today", run, slots]
                for tag, w in (("four prose", name == "four-prose"), ("four code", name == "four-code"), ("eight", name == "eight"), ("one prose", name == "one-prose"), ("one code", name == "one-code"), ("long prompts", long), ("four copies", name == "copy4"), ("four long", name == "ask4")):
                    line.append(f"{tag} {x[w, 0].mean():5.0f} / {x[w, 1].mean():5.0f}")
                price = np.array([[.8, .4 if m == 1 else .2] for m in many]) if slots == 10240 else np.full((len(many), 2), 1.1); cost = lambda y, w: (y[w, :2] * price[w]).sum(); each = [f"{100 * (cost(x, w) / cost(b, w) - 1):+5.1f}%" for w in (many == 1, many > 1)]
                print(f"  {n:46s}" + " | ".join(line) + f" | cost, one {each[0]} several {each[1]}", flush=True)
                if sys.argv[1] in ("ramp", "cached", "turns") and slots == 5869: print(" " * 26 + "in steps 1-12, 13-32, 33-64, later: " + " | ".join(f"{tag} " + " / ".join(f"{v:.0f}" for v in x[name == tag, 3:].mean(0)) for tag in ("four-prose", "four-code", "eight", "copy4", "ask4")), flush=True)
