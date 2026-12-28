#!/usr/bin/env python3
"""compare.py RUNS_DIR BOOT...: first token, decode, bytes read by each rank and free memory by kind of request,
experts read per chunk of a long prompt, and whether the answers are the same as in the first boot."""
import bisect, json, statistics as st, sys

EXPERT, CHUNK = 8925184, 16384
runs, boots = sys.argv[1], sys.argv[2:]


def samples(path):
    rows = [l.split() for l in open(path) if not l.startswith("gpu")]
    rows = [(float(t), int(r), int(f)) for t, r, f in (r for r in rows if len(r) == 3)]
    return [r[0] for r in rows], rows


def between(node, a, b):
    """GB read from a to b, and the lowest MemAvailable in GiB."""
    times, rows = node
    i, j = max(bisect.bisect(times, a) - 1, 0), min(bisect.bisect(times, b), len(rows) - 1)
    return (rows[j][1] - rows[i][1]) / 1e9, min(r[2] for r in rows[i:j + 1]) / 1048576


data = {}
for b in boots:
    nodes = [samples(f"{runs}/{b}/{n}.samples") for n in ("head", "peer")]
    data[b] = json.load(open(f"{runs}/{b}/client.json"))["groups"]
    for g in data[b]:
        start, end = min(r["start"] for r in g["requests"]), max(r["last"] for r in g["requests"])
        first = max(r["first"] for r in g["requests"])
        g["ttft"] = st.mean(r["first"] - r["start"] for r in g["requests"])
        g["rate"] = sum(r["out"] - 1 for r in g["requests"]) / (end - min(r["first"] for r in g["requests"]))
        g["gb"] = [between(n, start, first)[0] for n in nodes]
        g["gb_after"] = [between(n, first, end)[0] for n in nodes]
        g["free"] = [between(n, start, end)[1] for n in nodes]

names = list(dict.fromkeys(g["name"] for g in data[boots[0]]))
print("first token (s) | decode (tok/s) | GB read by each rank up to the first token\n" + f"{'':17s}" + "".join(f"{b:>38s}" for b in boots))
for n in names:
    line = f"{n:17s}"
    for b in boots:
        pick = [g for g in data[b] if g["name"] == n]
        line += (f"{st.mean(g['ttft'] for g in pick):10.3f} {st.mean(g['rate'] for g in pick):8.2f}"
                 f" {st.mean(g['gb'][0] for g in pick):8.1f}{st.mean(g['gb'][1] for g in pick):7.1f}   ") if pick else f"{'-':>38s}"
    print(line)
print("\nevery long prompt: tokens, chunks, first token (s), experts read by each rank up to the first token, GB read after it")
for b in boots:
    for g in data[b]:
        if g["name"].endswith("K"):
            r = g["requests"][0]
            print(f"  {b:8s}{g['name']:>5s}{r['prompt']:8d}{-(-r['prompt'] // CHUNK):4d}{g['ttft']:9.3f}"
                  f"{g['gb'][0] * 1e9 / EXPERT:9.0f}{g['gb'][1] * 1e9 / EXPERT:8.0f}{g['gb_after'][0]:8.1f}{g['gb_after'][1]:7.1f}")
print("\nexperts read per further chunk, from the 120K to the 260K prompt (both turns), and time per further chunk")
for b in boots:
    pick = {s: [g for g in data[b] if g["name"] == s] for s in ("120K", "260K")}
    if all(pick.values()):
        chunks = st.mean(g["requests"][0]["prompt"] for g in pick["260K"]) - st.mean(g["requests"][0]["prompt"] for g in pick["120K"])
        per = lambda f: (st.mean(map(f, pick["260K"])) - st.mean(map(f, pick["120K"]))) / (chunks / CHUNK)
        print(f"  {b:8s}" + "".join(f"{per(lambda g, k=k: g['gb'][k]) * 1e9 / EXPERT:8.0f}" for k in (0, 1)) + f"{per(lambda g: g['ttft']):9.3f} s")
print("\nlowest MemAvailable, GiB, each node:")
for b in boots:
    print(f"  {b:8s}" + "".join(f"{min(g['free'][k] for g in data[b]):7.1f}" for k in (0, 1)))
answers = {b: [r["sha"] for g in data[b] for r in g["requests"]] for b in boots}
for b in boots[1:]:
    wrong = [g["name"] for g, h in zip(data[boots[0]], data[b]) for x, y in zip(g["requests"], h["requests"]) if x["sha"] != y["sha"]]
    print(f"same answers as {boots[0]}: {b} {len(answers[b]) - len(wrong)} of {len(answers[b])}", wrong or "")
