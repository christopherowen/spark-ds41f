"""usage: split.py RUN...    Whose rows are whose in the steps of a recorded boot. RUN/steps.pkl has every step's routes, and before it each request's text and drafts, but not how many of its drafts a request got.
A request has at least as many rows as tokens it then got. What is open beyond that is settled by the routes of layers 0 to 2, which hang mostly on the row's own token: of all splits that fit, the one whose rows look most like their tokens' other rows.
The rows stand in the order of the record before the step, not by seat: a row then looks like its token (0.479, against 0.480 with one request), by seat it does not (0.247).
Writes RUN/rows.pkl: mix.pkl's groups and steps, a step with ``seats`` and ``rows``, the rows of each, or None where nothing is known; and prints how sure the splits are."""
import itertools, json, pickle, sys
import numpy as np
LOOK = 3
def records(path):
    with open(path, "rb") as f:
        while True:
            try: yield pickle.load(f)
            except EOFError: return
def steps(run):
    gs = json.load(open(run + "/client.json"))["groups"]; spans = [(min(q["t0"] for q in g["requests"]), max(q["last"] for q in g["requests"]) + .05) for g in gs]; out = [dict(name=g["name"], n=len(g["requests"]), steps=[]) for g in gs]; at = 0; cur = src = None
    for r in records(run + "/steps.pkl"):
        while at < len(spans) and r[1] > spans[at][1]: at += 1; cur = src = None
        if at == len(spans): break
        if r[1] < spans[at][0]: continue
        if r[0] == "source": src = r; cur and cur.setdefault("after", r)
        elif r[0] == "layer":
            _, _, v, k, ids, m = r
            if cur is None or v <= cur["v"]: cur = dict(v=-1, reqs=0, ids={}, before=src); out[at]["steps"].append(cur)
            cur["v"] = v; cur["ids"][v] = ids.astype(np.int16)
    return out
def texts(src): return {int(s): (src[5][i], src[4][i][src[4][i] >= 0]) for i, s in enumerate(src[2])} if src is not None else {}
def rows_of(st):
    x = st["ids"].get(0); return None if x is None or x.ndim != 2 else x[x[:, 0] >= 0]
class Looks:
    """How often each token's rows used each expert of the first layers."""
    def __init__(s): s.seen = {}
    def add(s, token, near): s.seen.setdefault(int(token), np.zeros((LOOK, 384), np.float32)); [np.add.at(s.seen[int(token)][l], near[l], 1) for l in range(LOOK)]
    def like(s, token, near):
        t = s.seen.get(int(token))
        return None if t is None else float(np.mean([t[l][near[l]].sum() / max(1., t[l].sum()) for l in range(LOOK)]))
def near(st, r): return [st["ids"][l][r] for l in range(LOOK)]
def splits(least, most, n):
    free = n - sum(least)
    if free < 0: return
    for extra in itertools.product(*(range(min(free, m - a) + 1) for a, m in zip(least, most))):
        if sum(extra) == free: yield tuple(a + b for a, b in zip(least, extra))
if __name__ == "__main__":
    for run in sys.argv[1:]:
        G = steps(run); looks = Looks(); told = dict(steps=0, one=0, forced=0, chosen=0, none=0); mean = []; known = []
        def fits(st):
            n = rows_of(st); b, a = texts(st["before"]), texts(st.get("after"))
            if n is None or len(n) > 64 or not b or any(l not in st["ids"] or st["ids"][l].ndim != 2 for l in range(LOOK)): return None
            seats = list(b); got = [len(a[s][0]) - len(b[s][0]) if s in a and len(a[s][0]) > len(b[s][0]) else 1 for s in seats]; return seats, [np.concatenate((b[s][0][-1:], b[s][1])) for s in seats], got, len(n)
        for rounds in range(2):
            for g in G:
                for i, st in enumerate(g["steps"]):
                    a = texts(st.get("after")); x = st["ids"][min(st["ids"])]
                    if i == 0 and not texts(st["before"]) and a and x.ndim == 2 and sum(len(t[0]) - 1 for t in a.values()) == (x[:, 0] >= 0).sum(): st["seats"], st["rows"] = list(a), tuple(len(t[0]) - 1 for t in a.values()); told["prompt"] = told.get("prompt", 0) + rounds; continue
                    f = fits(st)
                    if f is None: st["seats"] = st["rows"] = None; told["none"] += rounds; continue
                    seats, tokens, got, n = f; every = list(splits(got, [max(len(t), a) for t, a in zip(tokens, got)], n)); told["steps"] += rounds
                    if not every: st["seats"] = st["rows"] = None; told["none"] += rounds; continue
                    if len(every) > 1:
                        if not rounds: continue
                        def score(x):
                            at = 0; v = []
                            for t, k in zip(tokens, x):
                                for j in range(k):
                                    if j < len(t): v.append(looks.like(t[j], near(st, at + j)))
                                at += k
                            v = [y for y in v if y is not None]; return sum(v) / max(1, len(v))
                        marks = sorted(((score(x), x) for x in every), reverse=True); pick = marks[0][1]; mean.append(marks[0][0]); known.append(marks[0][0] - marks[1][0]); told["chosen"] += 1
                    else: pick = every[0]; told["one" if len(seats) == 1 else "forced"] += rounds
                    st["seats"], st["rows"] = seats, pick
                    if not rounds:
                        at = 0
                        for t, k in zip(tokens, pick):
                            for j in range(min(k, len(t))): looks.add(t[j], near(st, at + j))
                            at += k
        # the check: rows whose token is certain, against rows of other tokens
        own, other = [], []; toks = list(looks.seen); rng = np.random.default_rng(1)
        for g in G:
            for st in g["steps"]:
                f = fits(st)
                if f and len(f[0]) == 1 and st["rows"]:
                    for j, t in enumerate(f[1][0][:3]):
                        if j < st["rows"][0] and looks.seen[int(t)][0].sum() > 12: own.append(looks.like(t, near(st, j))); other.append(looks.like(toks[rng.integers(len(toks))], near(st, j)))
        print(run, told, f"likeness of a row to its own token {np.mean(own):.3f}, to another {np.mean(other):.3f}; of the chosen splits {np.mean(mean):.3f}, ahead of the next one by {np.mean(known):.3f}, median {np.median(known):.3f}", flush=True)
        for g in G:
            for st in g["steps"]: a = st.pop("after", None); b = st.pop("before", None); st["reqs"] = len(texts(a)); st["now"] = len(texts(b))
        pickle.dump(G, open(run + "/rows.pkl", "wb"))
