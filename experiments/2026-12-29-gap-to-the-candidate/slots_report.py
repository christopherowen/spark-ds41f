"""usage: slots_report.py FOLDER   From slots.jsonl and prompt-probe.json: the passes of each long prompt over the layers, their times and bytes, and which layers' experts the slots held at the end of each."""
import json, sys
rows = [json.loads(l) for l in open(f"{sys.argv[1]}/slots.jsonl")]
for p in json.load(open(f"{sys.argv[1]}/prompt-probe.json")):
    inside = [r for r in rows if p["wall"] <= r[0] <= p["wall"] + p["seconds"]]; starts, before = [], None
    for r in inside:
        layer = r[2]
        if layer < 40:
            if before is None or (layer < 5 and before > 14): starts.append(r[0])
            before = layer
    ends = starts[1:] + [p["wall"] + p["seconds"]]; read = lambda t: next((b for s, b in reversed(p["disk"]) if s <= t - p["wall"]), p["disk"][0][1])
    print(f"{p['size']:,} tokens, {p['seconds']:.2f} s, {len(starts)} passes")
    for i, (a, b) in enumerate(zip(starts, ends), 1):
        r = [x for x in inside if x[0] <= b][-1]; gpu = [g[1] for g in p["gpu"] if a <= p["wall"] + g[0] < b]
        print(f"  pass {i}: {b - a:5.2f} s, read {(read(b) - read(a)) / 1e9:5.1f} GB, GPU busy {sum(gpu) / max(len(gpu), 1):.0f}%; slots at its end: layers 0-19 {sum(r[3][:20])}, layers 20-39 {sum(r[3][20:40])}, drafter {sum(r[3][40:])}, empty {r[1]}; last layer {r[2]}")
