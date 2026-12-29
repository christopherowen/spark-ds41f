"""usage: losers.py FIRST SECOND FILE.ids.jsonl...   Do the answers that lose really lose? A changed rule moves the steps' borders, and then other drafts of the modelled drafter fall on them, so a short answer can lose or win a step by chance.
The answers that lose or gain more than 1% in FIRST draws of the drafter are run again with SECOND new draws. What was chance goes back to 0, what the rule causes stays."""
import sys, json, bisect, collections, random, os
from multiprocessing import Pool
from back import walk, ms, Rule, History, Drafter, MODEL, LEVELS
B = dict(need=3, hold=64, lay=5, share=.6, span=32, over=1, near=32, odds=3., learn=1, ends=1)
RULES = [Rule("today"), Rule("all three", **B), Rule("  back to 16 after 1 failure", **B, fails=1), Rule("  5 until one held, 16 after 1 failure", **B, wait=5, fails=1), Rule("  no rows laid out until one held", **(B | dict(lay=9, trust=.1))), Rule("without the old place", hold=64, learn=1, over=1, near=32, odds=3., ends=1)]
def job(x):
    line, draws, which = x; r = json.loads(line); ids = r["ids"]; H = History(ids); firsts = [k[0] for k in r["kinds"]]; kind_at = lambda p: r["kinds"][max(0, bisect.bisect_right(firsts, p)-1)][2]; res = {}
    for n, (a, b) in enumerate(r["turns"]):
        if b-a < 2 or which is not None and (r["id"], n) not in which: continue
        t = []
        for seed in draws:
            dr = Drafter(H, a, b, MODEL | r.get("model", {}), f"{r['id']}/{n}/{seed}", [r["level"] if "level" in r else LEVELS.get(kind_at(q), MODEL["level"]) for q in range(a, b)])
            t.append([sum(ms(k, v) for k, v in walk(ids, a, b, dr, R, kind_at).items()) for R in RULES])
        res[r["id"], n] = (b-a, t, r["set"])
    return res
mean = lambda t, i: 100*(sum(x[0] for x in t)/sum(x[i] for x in t)-1)
if __name__ == "__main__":
    one, two = int(sys.argv[1]), int(sys.argv[2]); lines = [l for f in sys.argv[3:] for l in open(f)]; lines.sort(key=len, reverse=True)
    with Pool(int(os.environ.get("JOBS", 8))) as w:
        F = {}; [F.update(x) for x in w.imap_unordered(job, [(l, range(one), None) for l in lines])]
        print(f"{len(F)} answers, {one} draws each; then {two} new draws")
        for i, R in enumerate(RULES[1:], 1):
            for name, pick in (("lose", {k for k, (_, t, _) in F.items() if mean(t, i) < -1}), ("gain", {k for k, (_, t, _) in F.items() if mean(t, i) > 1})):
                if not pick: print(f"{R.name:42s} {name}: none"); continue
                S = {}; [S.update(x) for x in w.imap_unordered(job, [(l, range(one, one+two), pick) for l in lines if json.loads(l)["id"] in {k[0] for k in pick}])]
                y = sorted(mean(S[k][1], i) for k in pick); err = lambda t: 100*(sum((x[0]/x[i]-1-(sum(q[0]/q[i]-1 for q in t)/len(t)))**2 for x in t)/len(t)/(len(t)-1))**.5
                print(f"{R.name:42s} {name}: {len(pick):3d} answers of {sum(S[k][0] for k in pick)/len(pick):.0f} tokens, first {sum(mean(F[k][1], i) for k in pick)/len(pick):+.2f}%, again {sum(y)/len(y):+.2f}% (worst {y[0]:+.2f}, middle {y[len(y)//2]:+.2f}, best {y[-1]:+.2f}); again beyond 1%: {sum(v < -1 for v in y)} lose, {sum(v > 1 for v in y)} gain")
                if name == "lose" and i in (1, 3):
                    for k in sorted(pick, key=lambda k: mean(S[k][1], i))[:8]: print(f"      {str(k[0])[:60]}/{k[1]} {S[k][2]}, {S[k][0]} tokens: {mean(F[k][1], i):+.1f}%, again {mean(S[k][1], i):+.2f} ±{err(S[k][1]):.2f}")
