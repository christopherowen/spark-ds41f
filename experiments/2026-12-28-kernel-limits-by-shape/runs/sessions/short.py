import json,sys
for path in sys.argv[1:]:
    print("#",path.split("/")[-1])
    for line in open(path):
        r=json.loads(line); arms=r.pop("arms"); c=arms.pop("control",{})
        head=" ".join(f"{k}={v}" for k,v in r.items() if k!="sources")
        for n,a in arms.items():
            t=[]
            for s,v in a.items():
                if s=="same_bytes": continue
                lo,hi=v["spread_pct"]; mark="+" if lo>0 else "-" if hi<0 else " "
                t.append(f"{s} {v['base_us']:.2f}>{v['with_us']:.2f} {v['faster_pct']:+.1f}{mark}")
            print(f"{head:62s} {n:8s}{'' if a['same_bytes'] else 'DIFFERENT '} "+"  ".join(t))
