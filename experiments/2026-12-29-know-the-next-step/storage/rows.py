import pickle,sys,numpy as np,collections
for f in sys.argv[1:]:
    G=pickle.load(open(f,"rb")); c=collections.defaultdict(list)
    for g in G:
        for st in g["steps"][1:]:
            l=5; ids=st["ids"].get(l) if isinstance(st["ids"],dict) else None
            if ids is None or ids.ndim==1 or len(ids)>64: continue
            q=len(st["seats"]) if st.get("seats") else max(1,st["reqs"] or g["n"]); c[g["name"],q].append((ids[:,0]>=0).sum()/q)
    print(f)
    for k in sorted(c): 
        if len(c[k])>60: print("  ",k,len(c[k]),"rows a request a step %.2f"%np.mean(c[k]))
