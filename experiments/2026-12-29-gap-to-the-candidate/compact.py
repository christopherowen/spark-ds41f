"""usage: compact.py TRACE.json OUT.tsv.gz   A trace of PyTorch's profiler -> cat, start (s, wall), duration (us), stream, graph node, correlation, bytes, name; for reading elsewhere. The recorded ones hold the kernels only.
Read event by event, because the whole file takes several times its size in memory."""
import gzip, json, re, sys
base, n, piece, events = None, 0, None, []
rest = []
with open(sys.argv[1]) as f:
    for line in f:
        s = line.rstrip()
        if base is None and "baseTimeNanoseconds" in s: base = int(re.search(r'"baseTimeNanoseconds":\s*(\d+)', s)[1])
        if s == "  {": piece = []
        if piece is not None:
            piece.append(s)
            if s in ("  }", "  },"):
                text = "\n".join(piece); piece = None
                if '"cat": "kernel"' in text or '"cat": "gpu_mem' in text:
                    e = json.loads(text.rstrip(",")); a = e.get("args", {})
                    events.append((e["cat"], e["ts"], e["dur"], a.get("stream"), a.get("graph node id"), a.get("correlation"), a.get("bytes"), e["name"][:160]))
if not events or base is None: sys.exit("no events found: another form of the file")
with gzip.open(sys.argv[2], "wt", 3) as out:
    for cat, ts, *more in events: out.write("\t".join(map(str, (cat, f"{base / 1e9 + ts / 1e6:.6f}", *more))) + "\n")
print(f"{len(events)} events")
