"""The whole recorded boot replayed in order, prompts and steps: missing experts by group, for rules of the slot choice."""
import sys, json, pickle, os, collections, time
from multiprocessing import get_context
import numpy as np
from steps import records
import sim
L=40; S=5212; f32=np.float32
def load(run):
    cache=run+"/mix.pkl"
    if os.path.exists(cache): return pickle.load(open(cache,"rb"))
    gs=json.load(open(run+"/client.json"))["groups"]
    spans=[(min(q["t0"] for q in g["requests"]),max(q["last"] for q in g["requests"])+.05) for g in gs]
    out=[dict(name=g["name"],n=len(g["requests"]),steps=[]) for g in gs]; at=0; cur=None; slots=None; ln={}; toks=[]
    for r in records(run+"/steps.pkl"):
        while at<len(spans) and r[1]>spans[at][1]: at+=1; cur=None; slots=None; ln={}
        if at==len(spans): break
        if r[1]<spans[at][0]: continue
        if r[0]=="plan": plan=len(r[2])
        elif r[0]=="layer":
            _,_,v,k,ids,m=r
            if cur is None or v<=cur["v"]:
                cur=dict(v=-1,kind=k,reqs=0,ids={},miss=0,acc=None); out[at]["steps"].append(cur)
            cur["v"]=v; cur["ids"][v]=ids.astype(np.int16); cur["miss"]+=len(m); cur["kinds"]=cur.get("kinds",0)+(k=="prompt")
        elif r[0]=="source" and cur is not None:
            sl=[int(x) for x in r[2]]; cur["reqs"]=len(sl)
            if len(sl)==1:
                n=len(r[5][0])
                if ln.get(sl[0]) is not None: cur["acc"]=n-ln[sl[0]]
                ln[sl[0]]=n
    pickle.dump(out,open(cache,"wb")); return out
class P(sim.Pool):
    clip=20.0; protect=None; gprompt=False; blend=0.0; floor_gain=None; plow=None
    def weigh(s,l,cur,power=None):
        return np.clip(super().weigh(l,cur,power),-s.clip,s.clip)
def even(n,k): 
    d=n-k; ev=np.array([1+d//k+(i<d%k) for i in range(k)]); e=np.cumsum(ev); return [(int(a),int(b)) for a,b in zip(e-ev,e)]
def run(p,back,data,new):
    res=[]
    for g in data:
        pm=dm=dn=drows=0; p.pp2=None; p.lg={}; last=None; live_n=g["n"]
        for st in g["steps"]:
            prompt=st["kinds"]>0 or any(x.ndim==1 for x in st["ids"].values())
            if last is not None and not prompt:
                if back: p.rejected_spans([(0,last[0],last[1])])
                p.journal={}
            last=None; q=max(1,st["reqs"] or g["n"])
            for l in sorted(st["ids"]):
                if l>=L: continue
                ids=st["ids"][l].astype(np.int32)
                if ids.ndim==1:
                    m=p.prompt_layer(l,ids); pm+=m; continue
                ids=ids[ids[:,0]>=0]; n=len(ids); u=np.unique(ids[ids>=0])
                if prompt and n>32 or st["kinds"]>0:
                    m=p.prompt_layer(l,u)
                    if new:
                        g0=p.gain[l].copy(); q1=min(q,n); p.spans=[(max(a,b-256),b) for a,b in even(n,q1)]; p.pairs(l,ids); p.gain[l]=g0
                    if g["name"].startswith("copy4") and n<130: dm+=m
                    else: pm+=m
                    continue
                q1=min(q,n) if n else 1
                p.spans=even(n,q1) if new else None
                p.tick+=1; p.dc+=1
                if p.dc>=L:
                    p.dc=0; p.es*=p.decay; r=~p.prob&(p.ol>=0); p.score[r]=p.es[p.ol[r],p.oe[r]]
                sl=p.e2s[l,u]; h=sl>=0; s0=np.maximum(sl,0)
                if back and q==1 and n>1: p.journal[l]=(ids,u,p.es[l,u].copy(),sl.copy(),np.where(h,p.lc[s0],0),np.where(h,p.prob[s0],True))
                hs=sl[h]; p.prob[hs]=False; p.lc[hs]=p.tick; p.es[l,u[h]]=np.minimum(p.es[l,u[h]]+f32(1),f32(32)); p.score[hs]=p.es[l,u[h]]
                p.pairs(l,ids)
                if (~h).any(): p.place(l,u[~h],hs,prefill=False); dm+=int((~h).sum())
                if l==0: dn+=1; drows+=n
            if not prompt and q==1 and st["acc"] is not None and back and 0 in p.journal: last=(len(p.journal[0][0]),max(1,st["acc"]))
        p.journal={}; p.spans=None
        res.append((g["name"],g["n"],pm,dm,dn))
    return res
NEW=dict(mix="mean",useprev=12,smooth=128,halve=4096)
def job(j):
    name,back,new,attr=j
    p=P(S,**(dict(count="spans",chunk=1,norm=12) if new else {}))
    for k,v in {**(NEW if new else {}),**attr}.items(): setattr(p,k,v)
    return name,run(p,back,DATA,new)
def show(name,res,rec=None):
    half=[i for i,r in enumerate(res) if r[0].startswith("copy")]; a,b=min(half),max(half)
    def s(f): x=[r for i,r in enumerate(res) if f(i,r)]; return sum(r[2] for r in x)/len(x), sum(r[3] for r in x)/max(1,sum(r[4] for r in x)), sum(r[2] for r in x),sum(r[3] for r in x)
    G=[("one-prose<",lambda i,r:r[0]=="one-prose" and i<a),("one-code<",lambda i,r:r[0]=="one-code" and i<a),("four<",lambda i,r:r[0].startswith("four") and i<a),("ask1",lambda i,r:r[0]=="ask1"),("copy1",lambda i,r:r[0]=="copy1"),("copy4",lambda i,r:r[0]=="copy4"),
       ("four>",lambda i,r:r[0].startswith("four") and i>b),("one-prose>",lambda i,r:r[0]=="one-prose" and i>b),("one-code>",lambda i,r:r[0]=="one-code" and i>b),("eight",lambda i,r:r[0]=="eight"),("ask4",lambda i,r:r[0]=="ask4")]
    t=s(lambda i,r:not r[0].startswith("warm"))
    print(f"{name:34s} "+" ".join(f"{k}:{s(f)[0]:.0f}+{s(f)[1]:.0f}" for k,f in G)+f" | all: prompts {t[2]} steps {t[3]} sum {t[2]+t[3]}",flush=True)
if __name__=="__main__":
    DATA=load(sys.argv[1]); 
    show("recorded",[(g["name"],g["n"],sum(st["miss"] for st in g["steps"] if st["kinds"]>0 and not (g["name"]=="copy4" and len(st["ids"][0])<130)),sum(st["miss"] for st in g["steps"] if not(st["kinds"]>0) or (g["name"]=="copy4" and len(st["ids"][0])<130)),sum(1 for st in g["steps"] if st["kinds"]==0 or (g["name"]=="copy4" and len(st["ids"][0])<130))) for g in DATA])
    J=[("today",1,0,{}),("today, rejected kept",0,0,{}),("new counts",1,1,{}),("new counts, rejected kept",0,1,{})]
    J+=[(f"new, kept, at most 2^{c:g}",0,1,dict(clip=c)) for c in (1,2,4,8)]
    J+=[(f"new, kept, half-life {h}",0,1,dict(decay=f32(.5**(1/h)))) for h in (64,256,512)]
    t=time.time()
    with get_context("fork").Pool(11) as w:
        for n,r in w.imap(job,J): show(n,r)
    print(round(time.time()-t),"s")
