import sqlite3,sys,collections,statistics as st
SM=48
rows=[]
for p in sys.argv[1:]:
    d=sqlite3.connect(f"file:{p}?mode=ro",uri=True)
    cols=[r[1] for r in d.execute("pragma table_info(CUPTI_ACTIVITY_KIND_KERNEL)")]
    names=dict(d.execute("select id,value from StringIds"))
    q=d.execute("select start,end,streamId,shortName,gridX*gridY*gridZ,blockX*blockY*blockZ,registersPerThread,staticSharedMemory+dynamicSharedMemory,localMemoryPerThread,gridX,gridY from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
    busy={}
    for s,e,stream,n,g,t,r,sh,loc,gx,gy in q:
        own=max(0,e-max(s,busy.get(stream,0))); busy[stream]=max(e,busy.get(stream,0))
        rows.append((names[n],t,r,sh,g,own/1e3,(e-s)/1e3,gx,gy))
steps=sum(1 for r in rows if r[0]=="vocab_screen_greedy_partials_kernel")
g=collections.defaultdict(list)
for r in rows: g[r[:4]].append(r)
tot=sum(r[5] for r in rows)
print("steps",steps,"kernel ms/step",tot/steps/1e3)
print(f"{'kernel':46s} thr reg shared fit | launches/step ms/step | us median own | grid median (min..max) waves")
for k,v in sorted(g.items(),key=lambda kv:-sum(r[5] for r in kv[1])):
    n,t,r,sh=k
    regs=(r+7)//8*8
    fit=min(2048//t, 65536//(regs*t) if regs else 99, (100*1024)//sh if sh else 99, 24 if False else 99)
    gs=sorted(r[4] for r in v)
    ms=sum(r[5] for r in v)/1e3/steps
    if ms<0.03: continue
    print(f"{n[:46]:46s} {t:4d} {r:3d} {sh:6d} {fit:3d} | {len(v)/steps:6.1f} {ms:7.3f} | {st.median(r[5] for r in v):7.2f} | {gs[len(gs)//2]:6d} ({gs[0]}..{gs[-1]}) {gs[len(gs)//2]/(SM*fit):.2f}")
