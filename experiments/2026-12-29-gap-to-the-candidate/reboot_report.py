"""usage: reboot_report.py OUTDIR TOKENIZER.json BASE_ARM ARM...   Single starts (such as round6-p1 round6-p2 round6-p3) against BASE_ARM: decode, seconds to the first token and bytes read while decoding,
the clock of the GPU, and the mean change over the groups with the number of faster groups, for the rule in reboot-plan.md."""
import json, sys
from statistics import mean
from tokenizers import Tokenizer
out, tok, arms = sys.argv[1], Tokenizer.from_file(sys.argv[2]), sys.argv[3:]
runs = {a: json.load(open(f"{out}/{a}/client.json"))["groups"] for a in arms}
names = list(dict.fromkeys(g["name"] for g in runs[arms[0]]))
if any([g["name"] for g in r] != [g["name"] for g in runs[arms[0]]] for r in runs.values()): print("NOT COMPARABLE: the starts did not run the same groups")
def decode(gs):  # as parts_report.py
    tokens = seconds = 0
    for g in gs:
        rs = [r for r in g["requests"] if r["first"]]
        tokens += sum(r["out"] - len(tok.encode(r["start"], add_special_tokens=False).ids) for r in rs); seconds += max(r["last"] for r in rs) - min(r["first"] for r in rs)
    return tokens / seconds
def first(gs): return mean(r["first"] - r["t0"] for g in gs for r in g["requests"] if r["first"])
def table(title, value, digits):
    print(f"\n| {title} | " + " | ".join(arms) + " |\n|---|" + "---:|" * len(arms)); changes = {a: [] for a in arms[1:]}
    for n in names:
        v = {a: value([g for g in runs[a] if g["name"] == n]) for a in arms}
        for a in arms[1:]: changes[a].append(100 * (v[a] / v[arms[0]] - 1))
        print(f"| {n} | {v[arms[0]]:.{digits}f} | " + " | ".join(f"{v[a]:.{digits}f} ({changes[a][-1]:+.1f}%)" for a in arms[1:]) + " |")
    return changes
for a, c in table("tokens a second", decode, 2).items(): print(f"{a}: mean of the {len(c)} groups {mean(c):+.2f}%, faster in {sum(x > 0 for x in c)}")
table("seconds to the first token", first, 2); table("GB read while decoding", lambda gs: mean(g["gb_decode"] for g in gs), 0)
sha = lambda gs: [q["sha"] for g in gs for q in g["requests"]]; ref = sha(runs[arms[0]])
print("\nanswers as in the first:", {a: f"{sum(x == y for x, y in zip(ref, sha(runs[a])))} of {len(ref)}" for a in arms})
