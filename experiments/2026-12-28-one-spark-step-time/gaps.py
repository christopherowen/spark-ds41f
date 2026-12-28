#!/usr/bin/env python3
"""The wait between router and first expert kernel, by copies in flight, and what an earlier launch could save: gaps.py TRACE.sqlite..."""
import bisect, collections as C, sqlite3, statistics as st, sys

import steps as S

tot=C.Counter(); sizes=C.Counter(); n=0
kinds=C.defaultdict(list)
for f in sys.argv[1:]:
    d=sqlite3.connect(f"file:{f}?mode=ro",uri=True)
    cp=d.execute("select start,end,bytes,copyKind,streamId from CUPTI_ACTIVITY_KIND_MEMCPY order by start").fetchall()
    for c in cp: sizes[(c[3],c[2]//1024 if c[2]>65536 else 0)]+=1
    big=[c for c in cp if c[2]>65536]
    for s in S.trace(f):
        n+=1
        for l in s["layers"]:
            a,b=l["router"],l["moe"]
            k=[c for c in big if c[0]<b and c[1]>a]
            cov=0; last=a
            for c in k:
                x,y=max(a,c[0],last),min(b,c[1])
                if y>x: cov+=y-x; last=y
            key=("miss" if l["missing"] else "none", "copy" if k else "no copy")
            kinds[key].append(((b-a)/1e6,cov/1e6,len(k)))
for k,v in sorted(kinds.items()): print(k,"layers/step %.1f"%(len(v)/n),"gap mean %.3f"%st.mean(x[0] for x in v),"median %.3f"%st.median(x[0] for x in v),"of it under a copy %.3f"%st.mean(x[1] for x in v),"copies in it %.1f"%st.mean(x[2] for x in v),"ms/step %.2f"%(sum(x[0] for x in v)/n))
print(sizes.most_common(8))
G=0.117; n=0; a=b=c=0; hit=0; m=0; tail=[]
for f in sys.argv[1:]:
    d=sqlite3.connect(f"file:{f}?mode=ro",uri=True)
    k=d.execute("select k.start,k.end from CUPTI_ACTIVITY_KIND_KERNEL k order by start").fetchall()
    starts=[x[0] for x in k]
    for s in S.trace(f):
        n+=1
        for l in s["layers"]:
            g=(l["moe"]-l["router"])/1e6
            if not l["missing"]: c+=max(0,g-G); continue
            end=l.get("next") or l["moe"]+3e6
            i=bisect.bisect_left(starts,l["moe"]); pe=l["moe"]; idle=0
            while i<len(k) and k[i][0]<end:
                if k[i][0]>pe: idle+=(k[i][0]-pe)/1e6
                pe=max(pe,k[i][1]); i+=1
            m+=1; b+=max(0,g-G); a+=max(0,(g-G)-idle); hit+=idle<0.05
print(f"{n} steps; layers without a miss: {c/n:.2f} ms a step above the median gap of {G}")
print(f"layers with a miss: {b/n:.2f} ms a step above it; of that {a/n:.2f} ms would shorten the step even if no expert arrived earlier; layers that never wait for the drive {hit/n:.1f} of {m/n:.1f}")
