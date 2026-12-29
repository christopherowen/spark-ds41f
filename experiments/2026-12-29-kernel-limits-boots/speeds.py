"""usage: speeds.py CLIENT.json...   Tokens a second after the first token and seconds to it, mean over each group of memory-for-experts' client.py."""
import json, sys
from statistics import mean
import os
boots = [json.load(open(p))["groups"] for p in sys.argv[1:] if os.path.exists(p)]
for name in dict.fromkeys(g["name"] for boot in boots for g in boot):
    cells = [[g for g in boot if g["name"] == name] for boot in boots]
    print(f"{name:15}", " | ".join(f"{mean(g['tps'] for g in c):6.2f} {mean(g['ttft'] for g in c):6.2f} s" if c else " " * 15 for c in cells))
