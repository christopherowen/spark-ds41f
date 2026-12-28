"""usage: served.py CHECK.json OUT_DIR SHAPE=INDEX...   (on the node) Which served kernels get other machine code?

Joins code_check.py's output with the kernels a served tree declares (TileLang's prepare-index-INDEX*.json of its last start) and writes, for
each shape, served-SHAPE.json (name, config, call, changed, registers and stack) and changed-SHAPE.txt (configurations, for MMA_SERVED)."""
import ast, collections, glob, hashlib, json, os, sys

CACHE = glob.glob(os.path.expanduser("~/projects/spark-ds41f/cache/spark-ds41f/jit/tilelang/0.1.16*/linux-aarch64"))[0]
rows = {r["config"]: r for r in json.load(open(sys.argv[1]))}
for arg in sys.argv[3:]:
    shape, index = arg.split("=")
    path, = glob.glob(f"{CACHE}/prepare-index-{index}*.json")
    out = {}
    for call, entry in json.load(open(path))["entries"].items():
        try:
            config = hashlib.sha256(open(f"{CACHE}/kernels/{entry['cache_key']}/device_kernel.cu", "rb").read()).hexdigest()[:12]
        except OSError:
            continue
        if config in rows:
            _, function, args, kwargs = ast.literal_eval(call)[:4]
            out[config] = rows[config] | {"call": f"{function}({args}, {kwargs})"}
    json.dump(list(out.values()), open(f"{sys.argv[2]}/served-{shape}.json", "w"), indent=0)
    changed = [c for c, r in out.items() if r.get("changed")]
    open(f"{sys.argv[2]}/changed-{shape}.txt", "w").write("\n".join(changed) + "\n")
    count = collections.Counter(out[c]["name"] for c in changed)
    print(f"{shape}: {len(out)} served, {len(changed)} change;", ", ".join(f"{n.removesuffix('_kernel')} {c}" for n, c in count.most_common()))
