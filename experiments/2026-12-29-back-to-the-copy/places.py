"""usage: places.py SEEDS FILE.ids.jsonl...   Edits that differ from spot to spot: what would the right place give, and which rule finds it? Time against today by kind of text, answers that lose, and for how long the old place is lost after a changed spot."""
import sys, json, bisect, collections, difflib, os
from multiprocessing import Pool
import back
from back import walk, ms, Rule, History, Drafter, MODEL, LEVELS
B = dict(need=3, hold=64, lay=5, share=.6, span=32, over=1, near=32, odds=3., learn=1)
RULES = [Rule("today"), Rule("all three, as recorded", **B), Rule("all three, cursor set at the end of a step", **B, ends=1), Rule("  back to 16 after 1 failure", **B, ends=1, fails=1), Rule("  back to 16 after 2 failures", **B, ends=1, fails=2), Rule("  back to 16 after 3 failures", **B, ends=1, fails=3),
         Rule("  5 equal tokens until one held", **B, ends=1, wait=5), Rule("  5 until one held, 16 after 2 failures", **B, ends=1, wait=5, fails=2), Rule("  8 until one held, 16 after 2 failures", **B, ends=1, wait=8, fails=2), Rule("  5 until one held, 16 after 1 failure", **B, ends=1, wait=5, fails=1),
         Rule("  also after an insertion", **B, ends=1, gap=1), Rule("  also after an insertion, for 256 tokens", **(B | dict(hold=256)), ends=1, gap=1), Rule("  the same, 5 until one held, 16 after 2", **(B | dict(hold=256)), ends=1, gap=1, wait=5, fails=2), Rule("  the same without the 60%", **(B | dict(hold=256, share=0)), ends=1, gap=1, wait=5, fails=2),
         Rule("ceiling: the right place always known", oracle=1)]
def align(ids, a, b):
    """For each token of the answer that belongs to an unchanged stretch of 3 and more, its place in what came before."""
    true = {}; new = ids[a:b]; lo = 0
    m = difflib.SequenceMatcher(None, ids[lo:a], new, autojunk=False)
    for i, j, n in m.get_matching_blocks():
        if n >= 3:
            for k in range(n): true[a+j+k] = lo+i+k
    return true
def job(x):
    line, seeds = x; r = json.loads(line); ids = r["ids"]; H = History(ids); firsts = [k[0] for k in r["kinds"]]; kind_at = lambda p: r["kinds"][max(0, bisect.bisect_right(firsts, p)-1)][2]; res = [collections.defaultdict(lambda: [0.]*9) for _ in RULES]; each = []
    for n, (a, b) in enumerate(r["turns"]):
        if b-a < 2: continue
        true = align(ids, a, b) if (b-a)*(a) < 4e7 else {}; t = [0.]*len(RULES)
        for seed in range(seeds):
            dr = Drafter(H, a, b, MODEL | r.get("model", {}), f"{r['id']}/{n}/{seed}", [r["level"] if "level" in r else LEVELS.get(kind_at(t_), MODEL["level"]) for t_ in range(a, b)])
            for i, R in enumerate(RULES):
                o = walk(ids, a, b, dr, R, kind_at, true=true); t[i] += sum(ms(k, v) for k, v in o.items())
                for k, v in o.items(): res[i][k] = [p+q for p, q in zip(res[i][k], v)]
        each.append((kind_at(b-1), t))
    return [dict(d) for d in res], r["set"], each
if __name__ == "__main__":
    lines = [l for f in sys.argv[2:] for l in open(f)]; lines.sort(key=len, reverse=True); tot = [collections.defaultdict(lambda: [0.]*9) for _ in RULES]; E = collections.defaultdict(list)
    with Pool(int(os.environ.get("JOBS", 12))) as w:
        for res, group, each in w.imap_unordered(job, [(l, int(sys.argv[1])) for l in lines]):
            for k, t in each: E[k if group == "constructed" else group].append(t)
            for d, s in zip(res, tot):
                for k, v in d.items(): s[k] = [p+q for p, q in zip(s[k], v)]
    kinds = list(tot[0]); print("time against today, one Spark, one request, %"); print(" "*44+" ".join(f"{k[:15]:>15s}" for k in kinds)); T = lambda i, k: ms(k, tot[i][k])
    for i, R in enumerate(RULES): print(f"{R.name:44s}"+" ".join(f"{100*(T(0, k)/T(i, k)-1):+15.2f}" for k in kinds)+f" | all {100*(sum(T(0, k) for k in kinds)/sum(T(i, k) for k in kinds)-1):+.2f}")
    print("\nsingle answers: at least 1% faster / slower, worst, by group (answers)")
    for i, R in enumerate(RULES):
        s = []
        for g, x in E.items(): y = sorted(100*(t[0]/t[i]-1) for t in x); s.append(f"{g[:15]} ({len(x)}) {sum(v > 1 for v in y)}/{sum(v < -1 for v in y)} {y[0]:+.1f}")
        print(f"{R.name:44s}"+" | ".join(s))
