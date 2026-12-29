"""usage: analyse.py STEPS.pkl [OUT.json]    What a recording says about names from a run on the experts in memory: how many are right, how early, at what cost.

"need": an expert of a layer that is neither in memory nor being read when the dry run begins; only for these a name saves anything.
hit    share of the needs that the dry run names (any of the step's rows)          row: share of all rows' six experts that it names for that row
new    share of its named experts that are neither in memory nor being read       wrong: such names that no row then uses, for each need
guess  share of the needs among today's look-ahead's guesses, the two best of a row (the guess is made in the layer before the one that needs them)
from w the same if only names count that have at least the weight w in a row: a wrong name costs the drive a read, so doubtful ones may be better left out
to the end  a dry run through the last layer gives tokens: a draft is right if it and all before it in its request are what the true run chooses
lead   ms from the time a name is known to the time the layer's own routes are known in a plain step, if the dry run begins as soon as the
       routes of its first layer are known; "alone" counts only layers that wait for the drive. The dry run's own GPU time is in it
"""
import collections, json, pickle, sys

import numpy as np

MARGINS = (0., .5, 1., 2., 3., 5.)  # in units of log probability

steps = []
with open(sys.argv[1], "rb") as f:
    while True:
        try: steps.append(pickle.load(f))
        except EOFError: break
for s, after in zip(steps, steps[1:]):  # from the beginning of a step to the beginning of the next
    if s["drive"][0] and not s["prompt"] and not after["prompt"] and np.array_equal(s["seats"], after["seats"]):
        s["whole"] = (1e3 * (after["t"] - s["t"]), (after["drive"][0]["total_bytes_read"] - s["drive"][0]["total_bytes_read"]) / 2**20)
steps = [s for s in steps if not s["prompt"]]
print(len(steps), "steps:", dict(collections.Counter((len(s["seats"]), s["kind"]) for s in steps)), "(requests, kind)")
checks = [s["check"] for s in steps if s["kind"] == "check"]
print("checks:", len(checks), "without a fault:", sum(c["clean"] for c in checks), "| blocks not put back, by kind:", dict(sum((collections.Counter(c["back"]) for c in checks), collections.Counter())),
      "| in the graph memory that is live:", sum(c["back"]["live"] for c in checks), "| a trace after the true run, by kind:", dict(collections.Counter(k for c in checks for k, _ in c["trace"])))
out = {}
for requests in sorted({len(s["seats"]) for s in steps}):
    S = [s for s in steps if len(s["seats"]) == requests]
    plain, dry = [s for s in S if s["kind"] == "plain" and len(s["routes"]) == len(steps[0]["routes"])], [s for s in S if s["runs"]]
    if not plain or not dry: continue
    L = len(plain[0]["routes"]); T = np.array([[l[1:4] for l in s["layers"]] for s in plain])  # [step, layer, routes known | W1 and W3 there | W2 there]
    known = T[:, :, 0]; waits = np.maximum(T[:, :, 1], T[:, :, 2]) > 0
    cost_e, cost_n = [collections.defaultdict(list) for _ in range(2)]; extra = []
    for s in dry:
        for r in s["runs"]:
            extra.append(r["ms_extra"])
            for k, (a, b) in enumerate(zip(r["ms_experts"], r["ms_next"])): cost_e[r["first"] + k].append(a); cost_n[r["first"] + k].append(b)
    piece = np.array([np.mean(cost_e[l]) + np.mean(cost_n[l]) if cost_e[l] else np.nan for l in range(L - 1)])
    print(f"\n== {requests} at once: {len(plain)} plain steps, {len(dry)} with dry runs; rows {np.mean([s['rows'] for s in S]):.2f}, missing {np.mean([sum(map(len, s['missing'])) for s in plain]):.1f} a step "
          f"(being read: {np.mean([sum(l[5] for l in s['layers']) for s in plain]):.1f}), layers that wait {waits.sum(1).mean():.1f}, first to last routes {1e3 * (known[:, -1] - known[:, 0]).mean():.1f} ms")
    W = np.array([s["whole"] for s in plain if "whole" in s])
    if len(W): print(f"   a plain step: {W[:, 0].mean():.1f} ms from its beginning to the next one's (median {np.median(W[:, 0]):.1f}), {W[:, 1].mean():.0f} MiB read in that time; at 11.8 MiB in a ms the drive is busy for {W[:, 1].mean() / 11.812:.1f} ms of it")
    print(f"   GPU for a layer of the dry run: experts {np.mean([x for v in cost_e.values() for x in v]):.3f} ms, attention and router {np.mean([x for v in cost_n.values() for x in v]):.3f} ms; keeping and putting back {np.mean(extra):.3f} ms a run (only the recorder does that so)")
    CUTS = (0., .05, .08, .1, .12, .15, .2); C = np.zeros((4, len(CUTS), 4))  # [depth, cut] -> needs, named ones, reads, wrong reads
    A = collections.defaultdict(lambda: np.zeros(11))  # (depth, first layer's kind, layer) -> sums
    for s in dry:
        today_e, today_s = s["today"]; two = np.take_along_axis(today_e, np.argsort(-today_s.astype(np.float32), -1, kind="stable")[..., :2], -1)
        for r in s["runs"]:
            held = np.unpackbits(r["held"], axis=1).astype(bool); coming = collections.defaultdict(set)
            for v, e in r["coming"]: coming[v].add(e)
            stalled = len(s["missing"][r["first"]]) > 0
            for d, names in enumerate(r["names"]):
                t = r["first"] + 1 + d; true = s["routes"][t][: len(names)]; live = true[:, 0] >= 0; n_, t_ = names[live], true[live]
                if not live.any(): continue
                have = lambda e: held[t, e] or e in coming[t]
                named, used = {int(e) for e in n_.ravel() if e >= 0}, {int(e) for e in t_.ravel()}; need = {e for e in used if not have(e)}; fresh = {e for e in named if not have(e)}
                if d < 3:
                    most = collections.defaultdict(float)
                    w_ = r["weights"][d][: len(names)][live].astype(np.float32); w_ /= np.maximum(w_.sum(-1, keepdims=True), 1e-9)  # a row's six weights add up to one
                    for e, w in zip(n_.ravel(), w_.ravel()): most[int(e)] = max(most[int(e)], float(w))
                    for i, cut in enumerate(CUTS): sure = {e for e in fresh if most[e] >= cut}; C[d + 1, i] += len(need), len(need & sure), len(sure), len(sure - used)
                best = {int(e) for e in two[t - 1][: len(names)][live].ravel() if e >= 0}
                A[d + 1, stalled, t] += (1, t_.size, sum((a[:, None] == b).any(0).sum() for a, b in zip(n_, t_)), len(need), len(need & named), len(named), len(fresh), len(fresh - used), len(need & best), len(need & (best | named)), s["rows"])
    def line(sums, lead):
        _, rows_, right, need, hit, named, fresh, wrong, guess, both, _ = sums; q = lambda a, b: a / b if b else float("nan")
        return dict(row=q(right, rows_), needs=int(need), hit=q(hit, need), new=q(fresh, named), wrong=q(wrong, need), guess=q(guess, need), both=q(both, need), lead=lead[0], alone=lead[1])
    def lead(d, layers):
        """Over the plain steps: routes of layer l + d, less those of layer l and the dry run up to there."""
        got, alone = [], []
        for l in layers:
            if 0 <= l and l + d < L and not np.isnan(piece[l : l + d]).any():
                x = 1e3 * (known[:, l + d] - known[:, l]) - piece[l : l + d].sum(); got.append(x.mean()); alone += list(x[waits[:, l]])
        return (float(np.mean(got)) if got else np.nan, float(np.mean(alone)) if alone else np.nan)
    show = lambda tag, r: print(f"   {tag:<26} row {r['row']:.4f}  hit {r['hit']:.4f} of {r['needs']:<6} new {r['new']:.3f}  wrong {r['wrong']:.3f}  guess {r['guess']:.3f}  either {r['both']:.3f}  lead {r['lead']:6.2f} ms, after a layer that waits {r['alone']:6.2f} ms")
    table = {}
    for d in (1, 2, 3, 4, 5, 6, 8, 12, 20, 39):
        for tag, kinds in (("", (False, True)), (", first layer waits", (True,))):
            some = [v for (d_, k, t), v in A.items() if d_ == d and k in kinds]
            if some: table[f"{d} ahead{tag}"] = r = line(np.sum(some, 0), lead(d, range(L))); show(f"{d} ahead{tag}", r)
    for d in (1, 2, 3):
        if C[d, 0, 0]: print(f"   {d} ahead, only names from a weight on:", "  ".join(f"{cut}: hit {h / n:.3f} wrong {w / n:.3f}" for cut, (n, h, _, w) in zip(CUTS, C[d])))
    V = collections.defaultdict(lambda: np.zeros((len(MARGINS), 4))); same = collections.defaultdict(lambda: np.zeros(3))
    for s in dry:
        if "final" not in s: continue
        n = len(s["tokens"]); ends = [int(e) for e in s["ends"] if e <= n]; after = np.append(s["tokens"][1:], -1); inside = np.ones(n, bool); inside[[e - 1 for e in ends]] = False; inside[ends[-1] if ends else 0:] = False
        good, begin = np.zeros(n, bool), 0  # draft i + 1 is right, and so are all before it in its request: only these are kept
        for e in ends:
            good[begin : e - 1] = np.cumprod(s["final"]["token"][begin : e - 1] == after[begin : e - 1]).astype(bool); begin = e
        for r in s["runs"]:
            f = r["final"]
            if f is None or not inside.any(): continue
            same[r["first"]] += (1, inside.sum(), (f["token"] == s["final"]["token"])[inside].sum())
            for i, m in enumerate(MARGINS):
                said, begin = np.zeros(n, bool), 0
                for e in ends:
                    said[begin : e - 1] = np.cumprod((f["first"] - f["next"])[begin : e - 1] <= m).astype(bool); begin = e
                V[r["first"]][i] += (good & inside).sum(), (good & said & inside).sum(), (~good & inside).sum(), (~good & ~said & inside).sum()
    verdict = {}
    for first in sorted(V):
        n_, rows_, eq = same[first]
        verdict[first] = dict(runs=int(n_), rows=int(rows_), same=eq / rows_, margins=MARGINS, sums=V[first].tolist())
        if n_ >= 3 or requests == 1:
            print(f"   to the end from layer {first:>2} ({int(n_)} runs): same likeliest token {eq / rows_:.3f} | right drafts called right / wrong ones called wrong, by how far a draft may lie below the likeliest: "
                  + "  ".join(f"{m}: {b / max(a, 1):.3f} / {d / max(c, 1):.3f}" for m, (a, b, c, d) in zip(MARGINS, V[first])))
    layers = {}
    for t in range(1, L):
        some = [v for (d_, _, t_), v in A.items() if d_ == 1 and t_ == t]
        if some: layers[t] = r = line(np.sum(some, 0), lead(1, [t - 1])); show(f"layer {t}, 1 ahead", r)
    out[requests] = dict(cuts=dict(weights=CUTS, sums=C.tolist()), ahead=table, verdict=verdict, layers=layers, piece_ms=[None if np.isnan(p) else round(float(p), 4) for p in piece])
if len(sys.argv) > 2: json.dump(out, open(sys.argv[2], "w"), indent=1)
