import json,numpy as np
L=[list(map(float,l.split("\t"))) for l in open("price-p1-evictions.tsv") if not l.startswith("#")]
c=json.load(open("price-p1-evictions-client.json"))
B=((1,15),(16,19),(20,23),(24,27),(28,32),(1,64)); P=[]
for g in c["groups"]:
    q=g["requests"]; off=g["ended"]-max(r["last"] for r in q)-0.25; a=max(r["first"] for r in q)+off; e=min(r["last"] for r in q)+off; e2=max(r["last"] for r in q)+off
    s=[x for x in L if a<=x[0]<=e]; p=list(zip(s,s[1:]))
    print(g["name"],len(s),"steps; next step: on demand, evicted before, short, same step | ahead, before, short, same")
    for lo,hi in B:
        y=[(u,v) for u,v in p if lo<=u[1]<=hi]; n=len(y)
        if n: print(f"  rows {lo}-{hi} {n:4d} next rows {sum(v[1] for u,v in y)/n:.1f}",[round(sum(v[k] for u,v in y)/n,1) for k in range(3,11)],"| this step: ms",round(1000*sum(v[0]-u[0] for u,v in y)/n),"reads",round(sum(u[3]+u[7] for u,v in y)/n),"ms an expert",round(1000*sum(v[0]-u[0] for u,v in y)/sum(u[3]+u[7] for u,v in y),3))
    s=[x for x in L if a<=x[0]<=e2]; P+=[(u[1],u[3],u[7],1000*(v[0]-u[0])) for u,v in zip(s,s[1:])]
P=np.array(P); P=P[P[:,3]<1500]; r,d,a,t=P.T; m=d+a
def fit(X,n):
    b,*_=np.linalg.lstsq(X,t,rcond=None); e=t-X@b; print("%-34s"%n,np.round(b,4),"rest",round(e.std(),1),"R2",round(1-e.var()/t.var(),4))
o=np.ones(len(t)); print(len(t),"steps")
fit(np.c_[o,m],"1, reads"); fit(np.c_[o,m,r],"1, reads, rows"); fit(np.c_[o,m,m*m],"1, reads, reads^2"); fit(np.c_[o,m,m*m,r],"1, reads, reads^2, rows"); fit(np.c_[o,d,a],"1, demand, ahead"); fit(np.c_[o,d,a,r],"1, demand, ahead, rows")
for lo in range(0,700,50):
    i=(m>=lo)&(m<lo+50)
    if i.sum()>4: print(lo,i.sum(),"ms",round(t[i].mean()),"rows",round(r[i].mean(),1),"replay",round(np.maximum(52.8+1.18*m[i],20+1.46*m[i]).mean()),"bent",round((52.8+1.09*m[i]+.00078*m[i]**2).mean()))
