"""usage: slots_report.py FOLDER   From slots.jsonl and prompt-probe.json: the passes of each long prompt over the layers, their times and bytes, how long the drive had no work, and which layers' experts the slots held at the end of each."""
import json, sys
rows = [json.loads(l) for l in open(f"{sys.argv[1]}/slots.jsonl")]
for p in json.load(open(f"{sys.argv[1]}/prompt-probe.json")):
    inside = [r for r in rows if p["wall"] <= r[0] <= p["wall"] + p["seconds"]]; starts, before = [], None
    for r in inside:
        layer = r[2]
        if layer < 40:
            if before is None or (layer < 5 and before > 14): starts.append(r[0])
            before = layer
    ends = starts[1:] + [p["wall"] + p["seconds"]]; at = lambda t: next((d for d in reversed(p["disk"]) if d[0] <= t - p["wall"]), p["disk"][0])
    print(f"{p['size']:,} tokens, {p['seconds']:.2f} s, {len(starts)} passes")
    for i, (a, b) in enumerate(zip(starts, ends), 1):
        r = [x for x in inside if x[0] <= b][-1]; A, B = at(a), at(b); inside_pass = [d for d in p["disk"] if A[0] <= d[0] <= B[0]]
        gaps, since = [], None  # stretches in which the drive finishes nothing
        for x, y in zip(inside_pass, inside_pass[1:]):
            if y[1] == x[1]: since = x[0] if since is None else since
            elif since is not None: gaps.append(x[0] - since); since = None
        gpu = [g[1] for g in p["gpu"] if a <= p["wall"] + g[0] < b]
        print(f"  pass {i}: {b - a:5.2f} s, read {(B[1] - A[1]) / 1e9:5.1f} GB, drive without work {b - a - (B[2] - A[2]) / 1000:.2f} s, {sum(g > .03 for g in gaps)} gaps over 30 ms with {sum(g for g in gaps if g > .03):.2f} s; GPU busy {sum(gpu) / max(len(gpu), 1):.0f}%; slots at its end: layers 0-19 {sum(r[3][:20])}, layers 20-39 {sum(r[3][20:40])}, drafter {sum(r[3][40:])}, empty {r[1]}; last layer {r[2]}")
