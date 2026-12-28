#!/usr/bin/env python3
"""The host's part of each layer, from layer_log.py: layers.py layers.jsonl traced-1.json traced-2.json
Times are from the moment the routes are on the CPU. FROM and TO (seconds after the request began) cut out what the trace covers."""
import collections, json, os, statistics as st, sys

A, B = float(os.environ.get("FROM", 0)), float(os.environ.get("TO", 1e9))
events = [json.loads(l) for l in open(sys.argv[1])]
windows = []
for path in sys.argv[2:]:
    for r in json.load(open(path))["groups"][0]["requests"]:
        windows.append((max(r["first"], r["t0"] + A) * 1e9, min(r["last"], r["t0"] + B) * 1e9))
layers, layer = [], None
for what, a, b, *n in events:
    if what == "synced":
        layer = dict(t=a, wait=0, run=None, demand=0, background=0)
    elif layer is None:
        continue
    elif what == "split":
        layer.update(split=b, hits=n[0], misses=n[1], rows=n[2]); layers.append(layer)
    elif what == "run":
        layer["run"] = layer["run"] or b
        if "last_run" not in layer or layer["last_run"] < b:
            layer["last_run"] = b
    elif what == "wait":
        layer["wait"] += b - a; layer.setdefault("wait_at", a)
    elif what in ("demand", "background"):
        layer[what] += n[0]; layer.setdefault(what + "_at", b)
inside = [l for l in layers if any(x <= l["t"] <= y for x, y in windows)]
steps = len(inside) / 40
wall = sum(y - x for x, y in windows)
q = lambda v: "mean %.3f  10/50/90%% %.3f/%.3f/%.3f ms" % ((st.mean(v),) + tuple(st.quantiles(v, n=10)[i] for i in (0, 4, 8))) if len(v) > 9 else v
print(f"{steps:.0f} steps of {wall / steps / 1e6:.1f} ms; experts a step {sum(l['hits'] + l['misses'] for l in inside) / steps:.0f}, missing {sum(l['misses'] for l in inside) / steps:.1f}, "
      f"asked of the drive {sum(l['demand'] for l in inside) / steps:.1f} and ahead {sum(l['background'] for l in inside) / steps:.1f}, live rows {st.mean(l['rows'] for l in inside):.2f}")
for name, group in (("nothing missing", [l for l in inside if not l["misses"]]), ("misses", [l for l in inside if l["misses"]])):
    if not group:
        continue
    print(f"{name}: {len(group) / steps:.1f} layers a step")
    for what in ("split", "demand_at", "background_at", "wait_at", "run"):
        v = [(l[what] - l["t"]) / 1e6 for l in group if l.get(what)]
        if v:
            print(f"  {what:14s} {len(v) / steps:5.1f} a step, {q(v)}")
    print(f"  waited on the CPU {sum(l['wait'] for l in group) / steps / 1e6:.2f} ms a step")
