"""usage: show.py FOUR.ids.jsonl WORDS.json NAME RULE SEED [LINES]   one answer step by step; and over 30 draws what decides the length of its steps"""
import json, sys, collections, difflib
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent/'2026-12-27-copy-drafts-learn-edits'))
import back as G
from replay import History, Drafter, MODEL
r = next(json.loads(l) for l in open(sys.argv[1]) if json.loads(l)["id"] == sys.argv[3]); words = next(d for d in json.load(open(sys.argv[2])) if d["name"] == sys.argv[3])["words"]; R = next(x for x in G.RULES if x.name == sys.argv[4]); ids = r["ids"]; H = History(ids); a, b = r["turns"][0]
w = lambda x: "".join(words.get(str(i), "?") for i in x).replace("\n", "\\n")
def one(seed):
    t = []; G.walk(ids, a, b, Drafter(H, a, b, MODEL | r["model"], f"{r['id']}/0/{seed}", [r["level"]]*(b-a)), R, lambda p: 0, trace=t); return t
KIND = ("drafter", "copy", "found")
for s in one(int(sys.argv[5]))[:int(sys.argv[6]) if len(sys.argv) > 6 else 0]:
    p = a+s["at"]; print(f"{s['at']:4d} {KIND[s['kind']]:8s} match {s['run']:3d} agree {s['x']} offered {s['n']:2d} laid out {s['laid']:2d} verified {s['live']:2d} right {s['acc']:2d} | {w(ids[p:p+s['take']])}" + (f"   << wrong: {w(s['text'][s['acc']:s['acc']+1])}" if s["text"] and s["acc"] < s["live"] else ""))
why = collections.Counter(); n = 0; after = collections.Counter(); length = collections.defaultdict(list); wait = []
P = ids[:a]; A = ids[a:b]; change = [o[3] for o in difflib.SequenceMatcher(None, P, A, autojunk=False).get_opcodes() if o[0] != "equal" and o[4]-o[3] < 10]
for seed in range(30):
    t = one(seed); n += len(t); last = None
    for s in t:
        if s["kind"] == 0: why["no copy: match shorter than 16" if s["run"] < 16 else "no copy: the drafter expects more"] += 1
        else: why["cut by the budget" if s["live"] < s["width"] else "cut by the rows laid out" if s["width"] < s["n"] else "full length" if s["n"] == 15 else "cut by its start of 8"] += 1
        since = min((s["at"]-c for c in change if c <= s["at"]), default=999)     # tokens since the last changed spot when the step begins
        k = min(since//8, 6); after[k, s["kind"] > 0] += 1; length[k].append((s["live"], s["take"]))
print(sys.argv[3], sys.argv[4], "steps %.1f" % (n/30), "|", ", ".join(f"{k} {v/n:.0%}" for k, v in why.most_common()))
print("tokens written since the last changed spot when a step begins: steps, with a copied draft, drafts verified, tokens: " + " | ".join(f"{8*k}{'+' if k == 6 else '-'+str(8*k+7)}: {(after[k, True]+after[k, False])/30:.1f}, {after[k, True]/max(1, after[k, True]+after[k, False]):.0%}, {sum(x for x, _ in length[k])/len(length[k]):.1f}, {sum(y for _, y in length[k])/len(length[k]):.1f}" for k in range(7) if length[k]))
V = [0]*15; Q = [0]*15
for seed in range(30):
    for s in one(seed):
        for j in range(s["live"]): V[j] += 1; Q[j] += j < s["acc"]
print("a step, drafts verified at each position: ", " ".join(f"{v/30:.0f}" for v in V)); print("and right:", " ".join(f"{v/30:.0f}" for v in Q))
