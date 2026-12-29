"""The recorded boot replayed: misses of the first step (the first token waits for them) and of the other steps, for rules
that keep what most prompts use or let the counts of finished requests fade."""
import sys, time
from multiprocessing import get_context
import numpy as np
import mix, sim
from mix import P, NEW, even, L, S, f32
E=sim.E
class Q(P):
    t=None; c=0.0; lo=1.0; pw=0; least=4; fade=1; reset=False; short=True
    def start(s):
        s.use=np.zeros((L,E),f32); s.ns=np.zeros(L,int)
    def shares(s,l):
        return np.zeros(E,f32) if s.ns[l]<s.least else s.use[l]/(1-(7/8)**s.ns[l])
    def count_prompt(s,l,u):
        x=np.zeros(E,f32); x[u]=1; s.use[l]+=(x-s.use[l])/8; s.ns[l]+=1
    def floor_gain_(s,l):
        if s.t is None: return
        if s.pw:
            s.gain[l]=np.maximum(s.gain[l],f32(s.lo)*s.shares(l)**s.pw); return
        k=s.shares(l)>=s.t; g=s.gain[l]
        if s.c:  # as if used ``c`` at least
            e=np.maximum(s.es[l],0)+f32(.05); g[k]=np.maximum(g[k],np.maximum(1,(s.c+.05)/e[k]))
        else: g[k]=np.maximum(g[k],f32(s.lo))
def run(p,data,new):
    p.start(); res=[]
    for g in data:
        first=dm=dn=0; p.pp2=None; p.lg={}
        if p.fade>1:
            p.pc//=p.fade; p.pu//=p.fade; p.ps//=p.fade
        if p.reset: p.gain[:]=1
        for si,st in enumerate(g["steps"]):
            prompt=st["kinds"]>0 or any(x.ndim==1 for x in st["ids"].values()); q=max(1,st["reqs"] or g["n"]); m0=dm
            for l in sorted(st["ids"]):
                if l>=L: continue
                ids=st["ids"][l].astype(np.int32)
                if ids.ndim==1:
                    dm+=p.prompt_layer(l,ids); 
                    if si==0: p.count_prompt(l,ids)
                    continue
                ids=ids[ids[:,0]>=0]; n=len(ids); u=np.unique(ids[ids>=0])
                if si==0: p.count_prompt(l,u)
                if prompt and n>32 or st["kinds"]>0:
                    dm+=p.prompt_layer(l,u)
                    if new:
                        g0=p.gain[l].copy(); q1=min(q,n); p.spans=[(max(a,b-256),b) for a,b in even(n,q1)]; p.pairs(l,ids); p.gain[l]=g0
                    continue
                q1=min(q,n) if n else 1; p.spans=even(n,q1) if new else None
                p.tick+=1; p.dc+=1
                if p.dc>=L:
                    p.dc=0; p.es*=p.decay; r=~p.prob&(p.ol>=0); p.score[r]=p.es[p.ol[r],p.oe[r]]
                sl=p.e2s[l,u]; h=sl>=0; hs=sl[h]
                p.prob[hs]=False; p.lc[hs]=p.tick; p.es[l,u[h]]=np.minimum(p.es[l,u[h]]+f32(1),f32(32)); p.score[hs]=p.es[l,u[h]]
                p.pairs(l,ids); p.floor_gain_(l)
                if (~h).any(): p.place(l,u[~h],hs,prefill=False); dm+=int((~h).sum())
            if si==0: first=dm; dm=0
            else: dn+=1
        p.spans=None; res.append((g["name"],g["n"],first,dm,dn))
    return res
def job(j):
    name,new,attr=j
    p=Q(S,**(dict(count="spans",chunk=1,norm=12) if new else {}))
    for k,v in {**(NEW if new else {}),**attr}.items(): setattr(p,k,v)
    return name,run(p,DATA,new)
def show(name,res):
    G=[("warm",lambda i,r:i<4),("one<",lambda i,r:3<i<12),("four<",lambda i,r:i in(12,13)),("ask1",lambda i,r:r[0]=="ask1"),("copy",lambda i,r:r[0].startswith("copy")),("four>",lambda i,r:i in(21,22)),("one>",lambda i,r:22<i<31),("8,ask4",lambda i,r:i>30)]
    out=""
    for k,f in G:
        x=[r for i,r in enumerate(res) if f(i,r)]; out+=f" {k} {sum(r[2] for r in x)/len(x):.0f}/{sum(r[3] for r in x)/sum(r[4] for r in x):.1f}"
    print(f"{name:32s}{out} | first {sum(r[2] for r in res)} steps {sum(r[3] for r in res)} sum {sum(r[2]+r[3] for r in res)}",flush=True)
DATA=None
if __name__=="__main__":
    DATA=mix.load(sys.argv[1])
    show("recorded",[(g["name"],g["n"],g["steps"][0]["miss"],sum(s["miss"] for s in g["steps"][1:]),len(g["steps"])-1) for g in DATA])
    if len(sys.argv)>2: J=eval(open(sys.argv[2]).read())
    else: J=[("today's counts",0,{}),("new counts",1,{})]
    if len(sys.argv)<3: J+=[(f"new, weight >=1 at share {t}",1,dict(t=t)) for t in (.25,.5,.75)]
    if len(sys.argv)<3: J+=[(f"new, share {t} as if used {c}",1,dict(t=t,c=c)) for t in (.25,.5) for c in (.5,2.)]
    if len(sys.argv)<3: J+=[(f"new, counts /{k} at a new prompt",1,dict(fade=k)) for k in (2,8)]+[("new, weights 1 at a new prompt",1,dict(reset=True)),("new, counts gone, weights 1",1,dict(fade=10**9,reset=True))]
    t=time.time()
    with get_context("fork").Pool(11) as w:
        for n,r in w.imap(job,J): show(n,r)
    print(round(time.time()-t),"s")
