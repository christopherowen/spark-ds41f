"""usage: accept.py TABLE.txt OUTDIR A B   Is B nowhere slower than A? Reads the table of compare.py and the answers of both builds.
A group fails when every start of B is slower than every start of A and the means differ by more than the group's scatter: the larger spread of the two builds, at least 0.5% (1% for first tokens and prompt speeds).
Without that margin one group in six would fail by chance with two starts each, although nothing is slower. Every group that is slower at all is listed. Exit 0: accepted."""
import glob, json, re, sys
table, out, A, B = sys.argv[1:5]; part = ""; failed, slower, seen = [], [], 0
for l in open(table):
    if l.startswith("| **"): part = l.strip("|* \n")
    c = [x.strip() for x in l.strip().strip("|").split("|")]
    if len(c) != 8 or "%" not in c[5]: continue
    seen += 1; lead = float(c[5].rstrip("%")); margin = max([0.5 if part.startswith(("Decode", "Each")) else 1.0] + [float(x) for x in re.findall(r"[\d.]+(?=%)", c[6])])
    if lead < 0: slower.append(f"{part.split(',')[0]}: {c[0]} {lead:+.1f}% (scatter {margin:.1f}%, {c[7]})")
    if lead < -margin and c[7] == "clear": failed.append(slower[-1])
runs = {e: [json.load(open(p)) for p in sorted(glob.glob(f"{out}/{e}-[1-9]/client.json"))] for e in (A, B)}
sha = lambda r: [q["sha"] for g in r["groups"] for q in g["requests"]]; errors = [q["error"] for v in runs.values() for r in v for g in r["groups"] for q in g["requests"] if q["error"]]
base = sha(runs[A][0]); same = {f"{e}-{i}": f"{sum(x == y for x, y in zip(base, sha(r)))} of {len(base)}" for e, v in runs.items() for i, r in enumerate(v, 1)}
log = [l for e in runs for p in glob.glob(f"{out}/{e}-[1-9]/errors.txt") for l in open(p)]; whole = all(x == f"{len(base)} of {len(base)}" for x in same.values()); starts = {e: len(v) for e, v in runs.items()}
print(f"{seen} groups; starts {starts}; prompts {sorted({r['prompts_sha'][:8] for v in runs.values() for r in v})}; answers as in {A}-1: {same}; failed requests {len(errors)}; errors in the logs {len(log)}")
print("Slower at all:", *(slower or ["none"]), sep="\n  "); print("Slower beyond the scatter:", *(failed or ["none"]), sep="\n  ")
ok = seen >= 30 and not failed and whole and not errors and not log and min(starts.values()) >= 2
print("ACCEPTED" if ok else "NOT ACCEPTED" + ("" if whole else ": answers differ, look at them first")); sys.exit(not ok)
