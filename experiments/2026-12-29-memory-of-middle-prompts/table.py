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
        for ask in answers[name]:
            if ask["prompt"] in ("1K", "2K", "4K", "30K"):
                h, m, s = map(int, ask["at"].split(":")); begin = h * 3600 + m * 60 + s
                near = [(sum(int(x) * f for x, f in zip(r["t"].split(":"), (3600, 60, 1))) - begin, r) for r in rows]
                before = [r for dt, r in near if -2 <= dt < 0] or rows[:1]
                step = [r for dt, r in near if 0 <= dt <= ask["first_s"] + 1]
                if step:
                    low = min(step, key=lambda r: r["available"])
                    print(f"   {ask['tokens']} tokens: available {before[-1]['available']} -> {low['available']} MiB, on lists {before[-1]['lists']} -> {low['lists']}, both {before[-1]['available'] + before[-1]['lists']} -> {low['available'] + low['lists']}; first token {ask['first_s']} s")
        print("   first token s", [r["first_s"] for r in answers[name]], "tok/s of the short ones", [r["tok_s"] for r in answers[name] if r["prompt"] == "short"])
if answers:
    first = next(iter(answers))
    for name, rows in answers.items():
        print(name, "same answers as", first, [a["sha"] == b["sha"] for a, b in zip(rows, answers[first])])
