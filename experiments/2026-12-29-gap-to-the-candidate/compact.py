"""usage: compact.py FOLDER   kernels-trace.json -> kernels.tsv.gz: cat, start (s, wall), duration (us), stream, graph node, correlation, bytes, name; for reading elsewhere. The recorded one holds the kernels only."""
import gzip, json, sys
d = sys.argv[1]; T = json.load(open(f"{d}/kernels-trace.json")); base = T.get("baseTimeNanoseconds", 0) / 1e9
with gzip.open(f"{d}/kernels.tsv.gz", "wt", 3) as out:
    for e in T["traceEvents"]:
        if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"):
            a = e.get("args", {}); out.write("\t".join(map(str, (e["cat"], f"{base + e['ts'] / 1e6:.6f}", e["dur"], a.get("stream"), a.get("graph node id"), a.get("correlation"), a.get("bytes"), e["name"][:160]))) + "\n")
