"""usage: table.py FILE.ids.jsonl...   How often the source goes on at the old place: at every token of an answer that has no 16-token match, the place next to the old one that fits best, and how many of its next tokens are right. Real text, no drafter in it."""
import json, sys, collections, bisect
from multiprocessing import Pool
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent/'2026-12-27-copy-drafts-learn-edits'))
from replay import History
from back import locate
def job(line):
    r = json.loads(line); ids = r["ids"]; H = History(ids); firsts = [k[0] for k in r["kinds"]]; T = collections.defaultdict(lambda: [0]*18)
    for a, b in r["turns"]:
        cur = None; since = 0; conf = {}; good = 0; lastkind = None
        for p in range(a+1, b):
            run, src = H.match(p, 15)
            if run >= 16: cur = src; since = 0;
            elif cur is not None and cur < p-1:
                since += 1
                x, s = locate(ids, p, cur, 32, None)
                g = 0
                while g < 15 and p+g < b and s+g < p and ids[s+g] == ids[p+g]: g += 1
                kind = r["kinds"][max(0, bisect.bisect_right(firsts, p)-1)][2]; key = (kind.split(",")[0], min(x, 8), "near" if since <= 16 else "64" if since <= 64 else "far")
                t = T[key]; t[0] += 1; t[1] += g > 0; t[2] += g; t[3] += g >= 4; t[4] += g >= 8
                cur = s
            if cur is not None: cur += 1
    return dict(T)
if __name__ == "__main__":
    tot = collections.defaultdict(lambda: [0]*18)
    with Pool(12) as w:
        for d in w.imap_unordered(job, [l for f in sys.argv[1:] for l in open(f)]):
            for k, v in d.items(): tot[k] = [x+y for x, y in zip(tot[k], v)]
    for kind in sorted({k[0] for k in tot}):
        print(kind)
        for far in ("near", "64", "far"):
            print("  ", far, " | ".join(f"{x}: {tot[kind, x, far][0]} {tot[kind, x, far][1]/tot[kind, x, far][0]:.2f} {tot[kind, x, far][2]/tot[kind, x, far][0]:.1f}" for x in range(9) if (kind, x, far) in tot))
