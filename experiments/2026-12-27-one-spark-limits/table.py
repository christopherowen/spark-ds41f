"""usage: table.py FOLDER : one row per group and boot"""
import json, pathlib, statistics as st, sys
root = pathlib.Path(sys.argv[1]); rows = {}; boots = []
for f in sorted(root.glob("*/client.json"), key=lambda p: json.load(open(p))["started"]):
    boot = f.parent.name; boots.append(boot)
    for g in json.load(open(f))["groups"]:
        rows.setdefault(g["name"], {}).setdefault(boot, []).append(g)
for name, by in rows.items():
    print(name)
    for boot in boots:
        gs = by.get(boot)
        if not gs: continue
        rate = [g.get("decode_tps") for g in gs if g.get("decode_tps")]
        # harmonic mean: the rate of all groups run one after the other
        mean = len(rate) / sum(1 / r for r in rate) if rate else float("nan")
        ttft = [t for g in gs for t in g.get("ttft_s", [])]
        sha = " ".join(r.get("sha", "ERR") [:6] for g in gs for r in g["requests"])
        print(f"  {boot:15s} tok/s {mean:7.2f}  ttft {st.mean(ttft):7.2f}  GB {sum(g['disk_gb'] for g in gs):7.1f}  low {min(g['lowest_available_gib'] for g in gs):5.2f}  {sha}")
