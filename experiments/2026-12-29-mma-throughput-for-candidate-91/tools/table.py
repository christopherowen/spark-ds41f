import json,sys,collections,re
runs=[json.load(open(f)) for f in sys.argv[1:]]
rows=collections.defaultdict(lambda: collections.defaultdict(list)); call={}
for d in runs:
    for c in d["cases"]:
        k=c["json_key"][1]
        if not c.get("time"): continue
        call[k]=re.sub(r"sm_scale=[0-9.]+, |block_I=32, segment_chunks=4, swa_page_size=128, emit_mxfp8=True, apply_q_rope=False","",d["configs"][k].get("call",""))
        r=c["json_key"][2][0][0]
        t=c["time"]; rows[k][r].append((t["warm"]["without_us"],t["warm"]["faster_pct"],t["cold"]["faster_pct"],c.get("same_bytes",c.get("equal"))))
for k in sorted(call,key=lambda k:call[k]):
    print(k,call[k][:130]); 
    print("   "+"  ".join(f"{r}:{v[0][0]:.0f}us "+"/".join(f"{x[1]:+.1f}" for x in v)+" ("+"/".join(f"{x[2]:+.1f}" for x in v)+")" for r,v in sorted(rows[k].items())))
