"""usage: slots_report.py FOLDER   From slots.jsonl and prompt-probe.json: the passes of each long prompt over the layers, their times and bytes, how long the drive had no work, and which layers' experts the slots held at the end of each.
Passes are numbered from 1; a stretch under one second is the rest of an earlier step before the prompt starts, or the short step of the last rows, and has no number.
Gap = a stretch of more than 30 ms in which the drive finishes nothing; "before a layer" = it ends within 50 ms of the moment a layer asks for its experts."""
import json, sys
rows = [json.loads(l) for l in open(f"{sys.argv[1]}/slots.jsonl")]
for p in json.load(open(f"{sys.argv[1]}/prompt-probe.json")):
    inside = [r for r in rows if p["wall"] <= r[0] <= p["wall"] + p["seconds"]]; starts, calls, before = [], [], None
    for r in inside:
        layer = r[2]
        if calls and layer == calls[-1][1]: continue
        calls.append((r[0] - p["wall"], layer))
        if layer < 40:
            if before is None or (layer < 5 and before > 14): starts.append(r[0])
            before = layer
    ends = starts[1:] + [p["wall"] + p["seconds"]]; at = lambda t: next((d for d in reversed(p["disk"]) if d[0] <= t - p["wall"]), p["disk"][0])
    gaps, since = [], None
    for x, y in zip(p["disk"], p["disk"][1:]):
        if y[1] == x[1]: since = x[0] if since is None else since
        elif since is not None: gaps.append((since, x[0])); since = None
    gaps = [g for g in gaps if g[1] - g[0] > .03]; asked = [g for g in gaps if min(abs(t - g[1]) for t, _ in calls) <= .05]
    print(f"{p['size']:,} tokens, {p['seconds']:.2f} s; drive: {len(gaps)} gaps with {sum(b - a for a, b in gaps):.1f} s, of them {len(asked)} with {sum(b - a for a, b in asked):.1f} s right before a layer asks for its experts")
    n = 0
    for a, b in zip(starts, ends):
        r = [x for x in inside if x[0] <= b][-1]; gpu = [g[1] for g in p["gpu"] if a <= p["wall"] + g[0] < b]; A, B = at(a), at(b); n += b - a > 1
        print(f"  {f'pass {n}' if b - a > 1 else 'short '}: {b - a:5.2f} s, read {(B[1] - A[1]) / 1e9:5.1f} GB, drive without work {b - a - (B[2] - A[2]) / 1000:.2f} s, GPU busy {sum(gpu) / max(len(gpu), 1):.0f}%; slots at its end: layers 0-19 {sum(r[3][:20])}, layers 20-39 {sum(r[3][20:40])}, drafter {sum(r[3][40:])}, without an expert {r[1]}")
