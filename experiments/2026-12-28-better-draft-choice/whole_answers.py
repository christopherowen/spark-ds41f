"""whole_answers.py RUNS_DIR BOOT...: first token, whole answer and reads by kind of request."""
import json, sys, numpy as np
D=sys.argv[1]+"/"; arms=sys.argv[2:]
G={a: json.load(open(D+a+"/client.json"))["groups"] for a in arms}
for n in ("straight-prose","straight-code","mid","long","four-prose","four-code"):
    print(n)
    for a in arms:
        g=[x for x in G[a] if x["name"]==n]; first=np.array([x["ttft"] for x in g]); tot=np.array([x["last"]-min(r["t0"] for r in x["requests"]) for x in g]); print(f"   {a:12s} first {first.mean():7.3f}  whole answer {tot.mean():7.3f} s  read to first {np.mean([x['gb_first'] for x in g]):7.2f} GB, decode {np.mean([x['gb_decode'] for x in g]):7.2f}")
