import json,gzip,numpy as np,collections
T="spec_decode_num_"; R=collections.defaultdict(list)
for b in ("plan-1","no-pairs-1","proven-1","proven-2","all-1","all-2"):
    r=json.load(gzip.open(f"experiments/2026-12-29-two-spark-window/results/{b}/client.json.gz"))
    for g in r["groups"]:
        q=g["requests"]
        if g["name"] not in ("one prose","one code","again prose","again code","four prose","four code","eight","mix"): continue
        c={k.split(":")[-1]:v for k,v in g["counters"].items()}; n=len(q); v=c[T+"verified_tokens_total"]; out=sum(x["out"]-1 for x in q); t=max(x["last"] for x in q)-min(x["first"] for x in q); st=(out-c[T+"accepted_tokens_total"])/n
        R["pairs" if b[:3]=="all" else "none",g["name"].replace("again","one"),n].append((1000*t/st,v/st+n,out/st/n,c[T+"accepted_tokens_total"]/v,out/t))
for k,x in sorted(R.items()): m=np.mean(x,0); print("%-22s %d groups: step %.1f ms, rows %.2f, tokens a request %.2f, right %.3f, %.1f tok/s"%(" ".join(map(str,k)),len(x),*m))
