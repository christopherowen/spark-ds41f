"""usage: back.py OUT.json SEEDS FILE.ids.jsonl...   Rules for going back to the copy after a changed spot, on finished texts, one Spark, one request.

The text is fixed, as greedy text is: a rule changes the number of steps and rows and never the text. The drafter is the model of 2026-12-27-copy-drafts-learn-edits (replay.py there); a file made by four.py names its own levels. SAME=0..1: how often a wrong draft is the source's old word where the source is wrong too."""
import json, math, sys, os, collections, bisect, random
from multiprocessing import Pool
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent/'2026-12-27-copy-drafts-learn-edits'))
from replay import History, Drafter, MODEL, LEVELS
PRIOR_H, PRIOR_T, DECAY, INITIAL, CAP, PRICE, DEAD = 19., 20., .9, 8, 15, .2, .3
SAME = float(os.environ.get('SAME', 0))    # a wrong draft is the source's own old word this often, where the source is wrong too
norm = lambda p: min(max(p, 1e-4), 1-1e-4)
cost = lambda r: 1+PRICE*r
FIRST = (.05, .3, .6, .82, .82, .85, .87, .9, .92)    # the source's next token right, by the tokens that agree before it (table.py, all texts together)
def ssum(c):
    s, t = 1., 0.
    for x in c: s *= x; t += s
    return t
def rate_of(c):
    s, e, best = 1., 1., 1/cost(1)
    for j, x in enumerate(c): s *= x; e += s; best = max(best, e/cost(2+j))
    return best
class Rule:
    def __init__(s, name, **k): s.name = name; s.k = k
    def __getattr__(s, a): return s.__dict__["k"].get(a)
def locate(ids, p, cur, W, words, back=8, root=None):
    best = None; near = range(max(1, cur-W), min(p-1, cur+W)+1)
    for s in near if root is None or abs(root-cur) <= 1 else sorted(set(near) | set(range(max(1, root-4), min(p-1, root+W)+1))):
        a = same = 0
        while a < back and s-1-a >= 0:
            u, v = ids[s-1-a], ids[p-1-a]
            if u != v and not (words and u in words and words[u][0] == v): break
            a += 1; same += u == v
        x = (a-.02*min(abs(s-cur), abs(s-root) if root is not None else 10**9), a, s)
        if best is None or x > best: best = x
    return best[1], best[2]
def walk(ids, a, b, dr, R, kind_at, late=.9, trace=None, true=None):
    p = a+1; full = 0; laid = 5; rate = None; h = tr = hr = ht = h2 = t2 = 0.; dbl = 0; cur = None; words = {}; since = 0; W = 32; cap_max = R.cap or CAP; f_h = [0.]*9; f_t = [0.]*9; out = collections.defaultdict(lambda: [0.]*9); eq = 0; pend = None; change = 10**9; paid = 0.; same = 0.; fails = 0; won = 0; root = None
    while p < b:
        dbl0 = dbl; run, src = dr.matches[p-a]; depth = 7 if full >= 2 else 5; right, conf = dr.draft(p, b, depth, late); exact = run >= 16; T, C, Wd = None, conf, None; n = depth; after = 0; dy = ssum(conf); kind = 0; x = 8
        if exact and not R.oracle:
            est = (h+PRIOR_H)/(tr+PRIOR_T); cap = cap_max if R.first else min(INITIAL << dbl, cap_max); o = min(cap, p-src); cur = src; since = 0
            T = ids[src:src+o]; C = [est]*o; Wd = [0]*o; kind = 1; after = min(2*cap, cap_max, p-src)
        elif R.oracle and any(true.get(q) is not None for q in range(p, min(p+depth, b))):
            cur = next(true[q]-(q-p) for q in range(p, min(p+depth, b)) if q in true); T = []; C = []; q = p
            while len(T) < cap_max and q < b:    # the right place all along: the source where nothing changed, the drafter's own token (as far as its block goes) where something did
                j = q-p; s = true.get(q)
                if s is None and j >= depth: break
                T.append(ids[s] if s is not None else ids[q] if j < right else -1); C.append(.97 if s is not None else conf[j]); q += 1
            o = len(T); Wd = [2]*o; kind = 2; since = 0; x = 8
        elif R.need is not None and cur is not None and since <= (R.hold or 10**9):
            x, cur = locate(ids, p, cur, W, words if R.learn else None, root=root if R.gap else None)
            if x >= (R.need if not R.wait or won else R.wait) and not (R.fails and fails >= R.fails) and same >= (R.share or 0):
                e2 = (h2+(R.prior or .88)*10)/(t2+10); c0 = (f_h[x]+FIRST[x]*4)/(f_t[x]+4); o = min(cap_max, p-cur); T = ids[cur:cur+o]; C = [min(c0, 1.)]+[e2]*(o-1); Wd = [0]*o; kind = 2
        if T is not None:
            T, C = list(T), list(C)
            if R.learn:
                for j, t1 in enumerate(T):
                    if t1 in words and words[t1][1] >= (R.least or 1): y, k = words[t1]; T[j] = y; C[j] = (k+.5*hr)/(k+.5*ht+1); Wd[j] = 1
            if R.over and change <= (R.near or 10**9):
                for j in range(min(depth, len(T))):
                    if p+j >= b or j > right: break
                    d = ids[p+j] if j < right else ids[cur+j] if ids[cur+j] != ids[p+j] and random.Random(p*31+j).random() < SAME else -1; q, e = norm(conf[j]), norm(C[j])
                    if d == T[j]: C[j] = max(e, q*e/(q*e+(1-q)*(1-e)*.3)); continue
                    odds = q/(1-q)*(1-e)/e
                    if odds > (R.odds or 1.): T[j] = d; C[j] = odds/(1+odds); Wd[j] = 2
                    else: C[j] = e/(1+.5*odds)
            ok = (ssum(C) >= dy) if kind == 1 else rate_of(C) >= rate_of(conf)*(R.margin or 1.)
            if kind == 1 and R.always: ok = True
            if ok: n = len(T)
            else: T, C, kind = None, conf, 0
        if R.lay and cur is not None and not (R.fails and fails >= R.fails) and not (R.wait and not won) and since <= (R.hold or 10**9) and (kind == 2 or R.lay == 1 or x >= R.lay or (R.trust and paid >= R.trust)) and kind != 1: after = cap_max
        if R.oracle: after = cap_max
        if T is None and 8 <= run < 16 and src >= 0:
            m = min(depth, p-src); ag = 0
            while ag < m and p+ag < b and (ids[src+ag] == ids[p+ag] if ag < right else False): ag += 1
            C = [max(c, .88) if j < ag else c for j, c in enumerate(conf)]
            if ag < m and conf[ag] < .8:
                C = [.82 if ag <= j < m else c for j, c in enumerate(C)]; right = ag
                while right < m and p+right < b and ids[src+right] == ids[p+right]: right += 1
        width = n if T is None else min(n, max(laid, 5)); surv, s, e, best, bk = [], 1., 1., 1/cost(1), 0
        for j in range(width):
            s *= C[j]; surv.append(s); e += s
            if e/cost(2+j) > best: best = e/cost(2+j); bk = j+1
        if T is None: rate = best if rate is None else rate+.05*(best-rate); live = sum(x_ >= rate*PRICE for x_ in surv); acc = min(right, live); dbl = 0
        else:
            live = sum(x_ >= best*PRICE for x_ in surv[:bk]); acc = 0
            while acc < live and p+acc < b and T[acc] == ids[p+acc]: acc += 1
            if live:
                if kind == 1 and not (R.over or R.learn): h = h*DECAY+acc; tr = tr*DECAY+min(acc+1, live)
                else:
                    for j in range(min(acc+1, live)):
                        if Wd[j] == 1: hr = hr*.9+(j < acc); ht = ht*.9+1
                        elif Wd[j] == 2: pass
                        elif kind == 1: h = h*.99+(j < acc); tr = tr*.99+1
                        elif j == 0: f_h[x] = f_h[x]*.9+(acc > 0); f_t[x] = f_t[x]*.9+1
                        else: h2 = h2*.98+(j < acc); t2 = t2*.98+1
                dbl = min(dbl+1, 16) if acc >= live else max(dbl-1, 0) if acc >= INITIAL else 0
        if kind == 2 or (kind == 1 and (change <= 32)): paid = paid*.8+(acc >= 6)
        if kind == 2 and live: fails = 0 if acc >= min(4, live) else fails+1; won = 1 if acc >= min(4, live) else won
        take = min(acc+1, b-p); o = out[kind_at(p)]; o[0] += 1; o[1] += 1+live; o[2] += take; o[3+kind] += 1; o[6] += take if kind == 2 else 0; o[7] += 1+live if kind == 2 else 0; o[8] += max(0, laid-live)
        if trace is not None: trace.append(dict(at=p-a, kind=kind, run=run, x=x, n=n, laid=laid, width=width, live=live, acc=acc, take=take, change=change, depth=depth, text=(T or [])[:live], cap=min(INITIAL << dbl0, cap_max)))
        for i in range(p, p+take):
            if cur is not None and cur < i:
                u, v = ids[cur], ids[i]
                change = change+1 if u == v else 0; same = same*(1-1/(R.span or 32))+(u == v or (u in words and words[u][0] == v))/(R.span or 32)
                if u == v:
                    root = cur+1 if eq >= 2 else root
                    eq += 1; words.pop(u, None)
                    if pend and eq >= 2: w0, w1 = pend; words[w0] = [w1, 1]; pend = None
                else:
                    if u in words and words[u][0] == v: words[u][1] += 1; eq += 1
                    else: pend = (u, v) if eq >= 2 else None; eq = 0
                cur += 1
            elif cur is None: pass
            if i+1 < b and dr.matches[i+1-a][0] >= 16 and (i == p+take-1 or not R.ends):
                if cur is None: same = .4
                cur = root = dr.matches[i+1-a][1]; since = 0; fails = 0
        since += take; full = full+1 if acc >= 5 else 0; laid = max(after, depth); p += take
    return out
B = dict(need=3, hold=64, lay=5, share=.6, span=32, over=1, near=32, odds=3.)
RULES = [Rule("today"), Rule("15 drafts at once", first=1), Rule("a copy is never refused", always=1), Rule("both", first=1, always=1), Rule("a copy from 8 equal tokens", need=8, lay=5), Rule("the old place, from 3 equal", need=3, lay=5, share=.6, span=32, hold=64),
         Rule("  and the drafter at a change", **B), Rule("copies of 16 with replaced words", hold=64, learn=1), Rule("  and the drafter at a change ", hold=64, learn=1, over=1, near=32, odds=3.), Rule("all: old place, drafter, words", **B, learn=1), Rule("all, up to 24 drafts", **B, learn=1, cap=24), Rule("today, up to 24 drafts", cap=24)]
if os.environ.get("ONLY"): RULES = [r for r in RULES if r.name in os.environ["ONLY"].split(";")]
def job(x):
    line, seeds = x; r = json.loads(line); ids = r["ids"]; H = History(ids); firsts = [k[0] for k in r["kinds"]]; kind_at = lambda p: r["kinds"][max(0, bisect.bisect_right(firsts, p)-1)][2]; res = {R.name: collections.defaultdict(lambda: [0.]*9) for R in RULES}; each = collections.defaultdict(list)
    for n, (a, b) in enumerate(r["turns"]):
        if b-a < 2: continue
        for seed in range(seeds):
            dr = Drafter(H, a, b, MODEL | r.get("model", {}), f"{r['id']}/{n}/{seed}", [r["level"] if "level" in r else LEVELS.get(kind_at(t), MODEL["level"]) for t in range(a, b)])
            for R in RULES:
                o = walk(ids, a, b, dr, R, kind_at); each[n].append(sum(ms(k, v) for k, v in o.items()))
                for k, v in o.items(): res[R.name][k] = [x+y for x, y in zip(res[R.name][k], v)]
        L = len(RULES); each[n] = [sum(each[n][i::L]) for i in range(L)]
    return {k: dict(v) for k, v in res.items()}, r['set'], list(each.values())
def ms(kind, v): return ((42*v[0]+24.4*v[1]) if kind in ("prose", "plain code", "structured text") or kind.startswith("tool") else (50*v[0]+18.1*v[1]))+DEAD*v[8]
if __name__ == "__main__":
    lines = [l for f in sys.argv[3:] for l in open(f)]; lines.sort(key=len, reverse=True); tot = {R.name: collections.defaultdict(lambda: [0.]*9) for R in RULES}
    with Pool(12) as w:
        E = collections.defaultdict(list)
        for r, group, each in w.imap_unordered(job, [(l, int(sys.argv[2])) for l in lines]):
            E[group] += each
            for n, d in r.items():
                for k, v in d.items(): tot[n][k] = [x+y for x, y in zip(tot[n][k], v)]
    json.dump({n: dict(d) for n, d in tot.items()}, open(sys.argv[1], "w")); kinds = [k for k in tot["today"] if any(tot[n][k][:3] != tot["today"][k][:3] for n in tot)]
    print("time against today, one Spark, %; steps; and of the steps from a source found again: their part, tokens from rows"); print(" "*38+" ".join(f"{k[:19]:>19s}" for k in kinds))
    for n in tot: print(f"{n:38s}"+" ".join(f"{100*(ms(k, tot['today'][k])/ms(k, tot[n][k])-1):+6.2f} {100*(tot['today'][k][0]/tot[n][k][0]-1):+5.1f} {tot[n][k][5]/tot[n][k][0]:4.2f}".rjust(19) for k in kinds))
    for n in list(tot)[:1]: print("today: steps, rows and tokens a step, part with a copy: "+" | ".join(f"{k} {tot[n][k][0]:.0f} {tot[n][k][1]/tot[n][k][0]:.2f} {tot[n][k][2]/tot[n][k][0]:.2f} {tot[n][k][4]/tot[n][k][0]:.2f}" for k in tot[n]))
    for g, x in E.items():
        for i, R in enumerate(RULES[1:], 1): y = sorted(100*(v[0]/v[i]-1) for v in x); print(f"{g}, {len(x)} answers, {R.name}: {sum(v > 1 for v in y)} at least 1% faster, {sum(v < -1 for v in y)} slower; worst {y[0]:+.1f}, middle {y[len(y)//2]:+.1f}, best {y[-1]:+.1f}")
