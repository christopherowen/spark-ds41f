import sys, itertools; sys.argv=["x"]; sys.path.insert(0,".")
import split, numpy as np
G=split.steps("rec/rec-base"); looks=split.Looks()
for g in G:
    for st in g["steps"]:
        b=split.texts(st["before"]); n=split.rows_of(st)
        if n is None or len(b)!=1 or any(st["ids"].get(l) is None or st["ids"][l].ndim!=2 for l in range(3)): continue
        (h,d),=b.values(); t=np.concatenate((h[-1:],d))
        for j in range(min(len(n),len(t))): looks.add(t[j],split.near(st,j))
def like(tokens,rows,st):
    at=0; v=[]
    for t,k in zip(tokens,rows):
        v+=[looks.like(t[j],split.near(st,at+j)) for j in range(min(k,len(t)))]; at+=k
    v=[x for x in v if x is not None]; return np.mean(v) if v else np.nan
res={"sorted":[],"source":[]}; pr={"sorted":[],"source":[],"slot reversed":[]}
for g in G:
    for i,st in enumerate(g["steps"]):
        b,a=split.texts(st["before"]),split.texts(st.get("after")); n=split.rows_of(st)
        if n is None or any(st["ids"].get(l) is None or st["ids"][l].ndim!=2 for l in range(3)): continue
        if not b and len(a)>1 and sum(len(t[0])-1 for t in a.values())==len(n):
            for nm,o in (("sorted",sorted(a)),("source",list(a)),("slot reversed",sorted(a)[::-1])): pr[nm].append(like([a[s][0][:-1] for s in o],[len(a[s][0])-1 for s in o],st))
        if len(b)<2 or list(b)==sorted(b): continue
        for nm,o in (("sorted",sorted(b)),("source",list(b))):
            got=[len(a[s][0])-len(b[s][0]) if s in a and len(a[s][0])>len(b[s][0]) else 1 for s in o]
            if sum(got)==len(n): res[nm].append(like([np.concatenate((b[s][0][-1:],b[s][1])) for s in o],got,st))
for r in (res,pr): print({k:(len(v),round(float(np.nanmean(v)),3)) for k,v in r.items()})
