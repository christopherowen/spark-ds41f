#!/usr/bin/env python3
"""Summarize a nan-origin run: each watch event's first slot per rank (hidden-state,
big-value and cache-write checkpoints), its step's requests, and the engine's quarantine
lines.

    events.py RUN_DIR

RUN_DIR holds nanwatch-<node>.jsonl (each node's watch file) and engine logs whose names
contain "dgx1" (the head, where the scheduler logs quarantines).
"""

import glob
import json
import os
import re
import sys

run = sys.argv[1]
QUARANTINE = re.compile(
    r"(\d\d-\d\d \d\d:\d\d:\d\d).*Sink: request (\S+), next output position (\d+): "
    r"numerical corruption \(NaN/Inf or runaway residual (\S+) at row (\d+)\)"
)

quarantines = {}
for path in sorted(glob.glob(os.path.join(run, "engine-*dgx1.log"))):
    for line in open(path, errors="replace"):
        m = QUARANTINE.search(line)
        if m:
            quarantines[m.group(2)] = {
                "time": m.group(1), "position": int(m.group(3)),
                "value": m.group(4), "row": int(m.group(5)), "log": os.path.basename(path),
            }

ranks = {}
for path in sorted(glob.glob(os.path.join(run, "nanwatch-*.jsonl"))):
    node = os.path.basename(path)[len("nanwatch-"):-len(".jsonl")]
    records = [json.loads(line) for line in open(path) if line.strip()]
    starts = [r for r in records if r["kind"] == "start"]
    beats = [r for r in records if r["kind"] == "beat"]
    events = [r for r in records if r["kind"] == "event"]
    rank = starts[0]["rank"] if starts else "?"
    ranks[rank] = (node, starts, beats, events)

print(f"{run}")
for rank in sorted(ranks, key=str):
    node, starts, beats, events = ranks[rank]
    last = beats[-1] if beats else {}
    print(f"rank {rank} ({node}): boots {len(starts)}, last beat hstep {last.get('hstep')}, "
          f"forwards {last.get('forwards')}, skipped {last.get('skipped')}, events {len(events)}")

    # The watch saves the first step per slot per dump. A cumulative counter
    # can reveal repeated hits hidden by that sampling interval.
    count = last.get("nonfinite_steps", {}).get("final", 0)
    if count:
        print(f"  final non-finite steps through last beat {count}")
    for key in ("topk_checks", "topk_mismatch_steps", "topk_mismatch_rows"):
        if key in last:
            print(f"  {key} {last[key]}")


def report_topk(rank, item, req):
    # The graph size includes token padding before splitting among four ranks.
    rows = req.get("padded")
    route = "unknown route"
    if rows and isinstance(rank, int) and 0 <= item["row"] < rows:
        owner = item["row"] // ((rows + 3) // 4)
        hop = ("local", "neighbour", "opposite", "neighbour")[(rank - owner) % 4]
        route = f"selector {owner}, {hop}"
    print(f"  rank {rank}: top-k {item['slot']} row {item['row']} col {item['col']}"
          f" got {item['got']} ref {item['ref']} differing entries {item['ndiff']}"
          f" ({route})")


seen_steps = {}
for rank in sorted(ranks, key=str):
    node, _, _, events = ranks[rank]
    for event in events:
        by_step = {}
        for item in event["nonfinite"]:
            by_step.setdefault(item["step"], []).append(item)
        for item in event["big"]:
            by_step.setdefault(item["step"], []).append(dict(item, big=True))
        for item in event.get("cache", []):
            by_step.setdefault(item["step"], []).append(dict(item, cache=True))
        for item in event.get("topk", []):
            by_step.setdefault(item["step"], []).append(dict(item, topk=True))
        requests = {r["step"]: r for r in event["requests"]}
        for step, items in by_step.items():
            entry = seen_steps.setdefault(step, {"ranks": {}, "requests": requests.get(step)})
            entry["ranks"].setdefault(rank, []).extend(items)
            if entry["requests"] is None:
                entry["requests"] = requests.get(step)

for step in sorted(seen_steps):
    entry = seen_steps[step]
    req = entry["requests"] or {}
    print(f"\nstep {step}: tokens {req.get('tokens')} (padded {req.get('padded')})"
          + (f", host query_start_loc {req['qsl']}" if req.get("qsl") else ""))
    for rid, sched, comp in zip(req.get("reqs", []), req.get("scheduled", []), req.get("computed", [])):
        q = quarantines.get(rid)
        print(f"  request {rid}: scheduled upper bound {sched}, computed {comp}"
              + (f"; quarantined at output position {q['position']} value {q['value']} row {q['row']} ({q['time']})" if q else ""))
    for rank in sorted(entry["ranks"], key=str):
        items = entry["ranks"][rank]
        for item in items:
            if item.get("topk"):
                report_topk(rank, item, req)
        items = [item for item in items if not item.get("topk")]
        if not items:
            continue
        cache = next((i for i in items if i.get("cache")), None)
        first = items[0]
        kind = "big" if first.get("big") else "cache write" if first.get("cache") else "non-finite"
        print(f"  rank {rank}: first {kind} {first['slot']} row {first['row']}"
              + (f" maxmag {first['maxmag']:.3g}" if first.get("big") else "")
              + f"; {len(items)} slots: " + ", ".join(i["slot"] for i in items[:8])
              + (" ..." if len(items) > 8 else ""))
        if cache and cache is not first:
            print(f"    first cache-write hit {cache['slot']} row {cache['row']}")

matched = {rid for e in seen_steps.values() for rid in (e["requests"] or {}).get("reqs", [])}
unmatched = {rid: q for rid, q in quarantines.items() if rid not in matched}
print(f"\nquarantines in the engine logs: {len(quarantines)}; without a watch event: {len(unmatched)}")
for rid, q in unmatched.items():
    print(f"  {rid}: position {q['position']} value {q['value']} row {q['row']} ({q['time']}, {q['log']})")
