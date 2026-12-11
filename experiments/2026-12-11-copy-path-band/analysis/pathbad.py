"""read_file calls whose path is not one RIPAL issued (mangled), per run and level, and the
total per level over every run given.  pathbad.py RUN_JSON..."""
import json, re, sys, collections
GOOD = re.compile(r'^/workspace/session-\d+/file-\d+\.jsonl$')
tot = collections.Counter(); bad_tot = collections.Counter()
for path in sys.argv[1:]:
    raw = json.load(open(path))
    line = []
    for level, run in raw["runs"].items():
        n = b = 0; ex = []
        for lane in run["lanes"]:
            for e in lane["telemetry"]["run"]:
                if e["type"] != "response": continue
                msg = (((e.get("body") or {}).get("choices") or [{}])[0].get("message") or {})
                for c in msg.get("tool_calls") or []:
                    if c["function"]["name"] != "read_file": continue
                    try: p = json.loads(c["function"]["arguments"]).get("path", "")
                    except Exception: p = c["function"]["arguments"]
                    n += 1
                    if not GOOD.match(p): b += 1; ex.append(p[-28:])
        tot[level] += n; bad_tot[level] += b
        line.append(f"{level}: {b}/{n}")
    print(f"{path[-48:]:48s} " + "  ".join(line))
print()
for k in sorted(tot):
    print(f"ALL {k}: {bad_tot[k]}/{tot[k]} read_file paths mangled")
