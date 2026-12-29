import numpy as np,glob,re,sys,collections
R=collections.defaultdict(dict)
for f in glob.glob(sys.argv[1]+"/*.npy"):
    b=f.split("/")[-1]
    if b.startswith("slopes"): continue
    m=re.match(r"([a-z]+\d)_(.*)_(\d+)\.npy",b); R[m[1],m[2]][int(m[3])]=np.load(f)
# n, of code, copied rows, live, copied wrong, all wrong, missing, tokens, new, ms
ref=sys.argv[2] if len(sys.argv)>2 else "0.2"
for g in sorted({k[0] for k in R}):
    n=int(g[-1])
    for name,col in (("prose",1),("code",2)) if g.startswith("group") else (("all",0),):
        print(g,name)
        for k in sorted(k for k in R if k[0]==g):
            Z=[z for z in R[k] if z in R[g,ref]]
            x=np.concatenate([R[k][z][1:] for z in Z]); y=x[x[:,8]==0]
            if name=="prose": y=y[y[:,1]==0]
            if name=="code": y=y[y[:,1]==y[:,0]]
            tok=y[:,3]-y[:,5]; f=y[:,0]==n; a=np.array([R[k][z][0,col] for z in Z]); b=np.array([R[g,ref][z][0,col] for z in Z]); q=100*(a/b-1); w=y[:,3]>=28
            d=(y[:,3]-y[:,0]).sum()
            print("  %-18s %6.2f tok/s %+5.2f ±%.2f | full steps: rows %5.1f experts %4.0f ms %4.0f | all: right %.3f experts a token %5.2f ms a token %5.2f | 28+ rows %4.1f%%, 33+ %4.1f%%"%(k[1],a.mean(),q.mean(),q.std(ddof=1)/len(q)**.5 if len(q)>1 else 0,y[f,3].mean(),y[f,6].mean(),y[f,9].mean(),1-y[:,5].sum()/max(1,d),y[:,6].sum()/tok.sum(),y[:,9].sum()/tok.sum(),100*w.mean(),100*(y[:,3]>32).mean()))
