#!/usr/bin/env python3
"""The boots side by side: table.py RUNS_DIR"""
import glob, gzip, json, os, re, sys

answers = {}
for folder in sorted(glob.glob(sys.argv[1] + "/*/")):
    name = os.path.basename(folder[:-1])
    if not os.path.exists(folder + "lists.jsonl.gz") or not os.path.exists(folder + "engine.log"):
        continue
    rows = [json.loads(line) for line in gzip.open(folder + "lists.jsonl.gz", "rt")]
    log = open(folder + "engine.log").read()
    at = lambda pattern: next((m.group(1) for m in [re.search(r"T(\d\d:\d\d:\d\d)\.\d+Z.*" + pattern, log)] if m), None)
    ready = at("startup complete")
    start = at("non-default args") or rows[0]["t"]
    during = [r for r in rows if start <= r["t"] <= (ready or "99")]
    after = [r for r in rows if ready and r["t"] > ready and r["available"] < 60000]
    print(f"== {name}: from the first line to ready {start} to {ready}")
    print("   compile:", "; ".join(re.findall(r"compile: \d+ of (\d+ kernels left, \d+ worker)", log)), "| seconds:", " + ".join(re.findall(r"warm index: .* in ([\d.]+) s", log)))
    for title, some in (("start", during), ("serving", after)):
        if some:
            low = min(some, key=lambda r: r["available"])
            print(f"   {title}: lowest available {low['available']} MiB at {low['t']} with {low['lists']} on lists; most on lists {max(r['lists'] for r in some)}")
    for line in re.findall(r"Free memory on the lists.*|\d+ expert slots stay without.*", log):
        print("  ", line)
    if os.path.exists(folder + "client.json"):
        answers[name] = json.load(open(folder + "client.json"))
        print("   first token s", [r["first_s"] for r in answers[name]], "tok/s of the short ones", [r["tok_s"] for r in answers[name] if r["prompt"] == "short"])
if answers:
    first = next(iter(answers))
    for name, rows in answers.items():
        print(name, "same answers as", first, [a["sha"] == b["sha"] for a, b in zip(rows, answers[first])])
