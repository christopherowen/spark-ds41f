"""usage: parts_report.py OUTDIR TOKENIZER.json BASE NAME...   The short starts (NAME-pN) beside BASE: decode of each group, with the drive's bytes, and whether the answers are the same.
Only starts with the same requests in the same order are comparable; the script says so when they are not."""
import glob, json, sys
from statistics import mean
from tokenizers import Tokenizer
out, tok, names = sys.argv[1], Tokenizer.from_file(sys.argv[2]), sys.argv[3:]
runs = {n: [json.load(open(p)) for p in sorted(glob.glob(f"{out}/{n}-p[1-9]/client.json"))] for n in names}
order = [[g["name"] for g in r["groups"]] for v in runs.values() for r in v]
if any(o != order[0] for o in order): print("NOT COMPARABLE: the starts did not run the same groups")
def first_tokens(r): return len(tok.encode(r["start"], add_special_tokens=False).ids)  # as compare.py
def decode(run, name):
    tokens = seconds = 0
    for g in run["groups"]:
        if g["name"] != name: continue
        rs = [r for r in g["requests"] if r["first"]]
        tokens += sum(r["out"] - first_tokens(r) for r in rs); seconds += max(r["last"] for r in rs) - min(r["first"] for r in rs)
    return tokens / seconds
def drive(run, name): return mean(g.get("gb_decode", 0) for g in run["groups"] if g["name"] == name)
print("| tokens a second, each start; GB read while decoding | " + " | ".join(names) + " |\n|---|" + "---:|" * len(names))
for name in dict.fromkeys(order[0]):
    base = mean(decode(r, name) for r in runs[names[0]]); cells = []
    for n in names:
        v = [decode(r, name) for r in runs[n]]; cells.append(" / ".join(f"{x:.2f}" for x in v) + ("" if n == names[0] else f" ({100 * (mean(v) / base - 1):+.1f}%)") + f"; {mean(drive(r, name) for r in runs[n]):.0f}")
    print(f"| {name} | " + " | ".join(cells) + " |")
sha = lambda r: [q["sha"] for g in r["groups"] for q in g["requests"]]; ref = sha(runs[names[0]][0])
print("answers as in the first:", {f"{n}-p{i}": f"{sum(a == b for a, b in zip(ref, sha(r)))} of {len(ref)}" for n, v in runs.items() for i, r in enumerate(v, 1)})
