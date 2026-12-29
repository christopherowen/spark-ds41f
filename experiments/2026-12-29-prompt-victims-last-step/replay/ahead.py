"""The engine's prompt path in the replay: waves, what a layer may keep, the experts of the last 64 rows. And orders of the victims."""
import sys, multiprocessing as mp
import numpy as np
import mix, after
from after import I, run
from first import NEW, f32
from halve import G
E=384
class EP(I):
    prow=None; tau=2.0; ahead=60.; tailneed=0.; sw=.03; hitfloor=False; skip=()
    def retain(s):
        fair=max(16,s.S//40); return min(96,fair//2),max(fair,min(208,int(fair*1.25)))
    def begin(s,g):
        if not hasattr(s,"rate"): s.rate=np.full((40,E),.02)
        s.need=np.zeros((40,E)); st=g["steps"][0]; s.rowsof=np.array([len(st["ids"][l]) if l in st["ids"] and st["ids"][l].ndim>1 else 4000 for l in range(40)],float)
    def end(s,g):
        for l,x in g["steps"][0]["ids"].items():
            if l<40 and x.ndim>1: s.rate[l]+=(np.bincount(x[x>=0].astype(int),minlength=E)/len(x)-s.rate[l])/8
    def prompt_layer(s,l,ex,ids=None):
        s.tick+=1; t=s.tick; sl=s.e2s[l,ex]; h=sl>=0; hs=sl[h]; cold=ex[~h]; wave,keepmax=s.retain(); rows=0 if ids is None else len(ids)
        if s.first and ids is not None: s.need[l]=1-np.exp(-s.ahead*s.share(ids,rows))
        elif s.first: s.need[l,ex]=.3
        tail=[]
        if ids is not None:
            r=ids[::-1][:64].ravel(); r=r[r>=0]; _,i=np.unique(r,return_index=True); tail=r[np.sort(i)]
            if s.first: s.need[l,tail]=np.maximum(s.need[l,tail],s.tailneed)
        def promote(limit=None):
            x=np.asarray(tail[:limit],int); 
            if not len(x): return
            c=s.e2s[l,x]; x=x[c>=0]; c=c[c>=0]; s.prob[c]=False; s.lc[c]=t; s.es[l,x]=np.maximum(s.es[l,x],f32(1)); s.score[c]=np.maximum(s.score[c],np.maximum(f32(1),s.es[l,x]))
        s.lc[hs]=t; s.es[l,ex[h]]+=f32(.05)
        if s.hitfloor and s.first: s.es[l,ex[h]]=np.maximum(s.es[l,ex[h]],f32(.5 if rows and rows<=128 else .2))
        s.score[hs]=np.maximum(s.score[hs],s.es[l,ex[h]])
        if not len(cold): promote(); return 0
        if len(cold)<=wave:
            s.prob[hs]=False; s.init_score=.5 if rows and rows<=128 else .2
            s.place(l,cold,hs,prefill=True); s.init_score=.2; promote(); return len(cold)
        nres=len(hs); cs=np.zeros(E,bool); cs[cold]=True
        tc=[e for e in tail if cs[e]][:max(wave,min(len(tail),max(0,keepmax-nres)))]; tset=np.zeros(E,bool); tset[tc]=True
        cold=np.concatenate([cold[~tset[cold]],np.array(tc[::-1],int)]).astype(int); tk=np.zeros(E,bool); tk[np.asarray(tail[:keepmax],int)]=True
        def tail_prot():
            x=np.asarray(tail[:keepmax],int); c=s.e2s[l,x] if len(x) else np.zeros(0,int); return c[c>=0][:max(0,keepmax-wave)]
        n=len(cold); prev=None
        for b in range(0,n,wave):
            q=cold[b:b+wave]
            if b==0: prot=hs if nres else tail_prot()
            else: prot=np.concatenate([prev,tail_prot()])
            s.place(l,q,prot,prefill=True); now=np.sort(s.e2s[l,q])
            if prev is not None: s.demote(l,prev,nres+b-wave,False,tk,keepmax,wave,t)
            prev=now
        s.demote(l,prev,nres+b,True,tk,keepmax,wave,t); promote(keepmax); return n
    def demote(s,l,w,prior,final,tk,keepmax,wave,t):
        w=w[s.ol[w]==l]; keep=max(0,keepmax-prior)
        if final and tk.any():
            m=tk[s.oe[w]]; k=np.flatnonzero(m)[:min(len(w),max(keep,min(wave,keepmax)))]; good=np.zeros(len(w),bool); good[k]=True
            c=w[good]; s.prob[c]=False; s.lc[c]=t; e=s.oe[c]; s.es[l,e]=np.maximum(s.es[l,e],f32(1)); s.score[c]=np.maximum(f32(1),s.es[l,e]); w=w[~good]
        else: w=w[keep:]
        s.prob[w]=True; s.score[w]=0
import why_core
src=open("why_core.py").read().replace("dm+=p.prompt_layer(l,u)","dm+=p.prompt_layer(l,u,ids)"); exec(compile(src,"why_core","exec"),why_core.__dict__); after.one=why_core.one
def A(s,l,c,ow,prio,cur): return np.where(ow==l,prio+5e3,np.where(ow>l,prio+1e3,prio))
def B(s,l,c,ow,prio,cur):
    hi=s.score[c]>=1.0; return prio+1e3*np.where(ow==l,5,np.where(ow>l,np.where(hi,3,1),np.where(hi,2,0)))
def C(s,l,c,ow,prio,cur):
    "a coming layer's expert is worth what prompts use it"
    o=np.maximum(ow,0); sh=np.stack([s.shares(k) for k in range(40)])[o,np.maximum(s.oe[c],0)]
    v=np.minimum(1,s.score[c]/2); return np.where(ow==l,5e3,np.where(ow>l,np.maximum(v,sh),v)*100)
def A1(s,l,c,ow,prio,cur):
    return A(s,l,c,ow,prio,cur) if s.first and s.gi not in s.skip else np.where(cur, prio + 2e3, np.where(s.score[c] >= 1.0, prio + 1e3, prio))
def D(th):
    def f(s,l,c,ow,prio,cur):
        if not s.first: return A1(s,l,c,ow,prio,cur)
        o=np.maximum(ow,0); sh=np.stack([s.shares(k) for k in range(40)])[o,np.maximum(s.oe[c],0)]
        return np.where(ow==l,prio+5e3,np.where((ow>l)&(sh>=th),prio+1e3,prio))
    return f
def D25(*a): return D(.25)(*a)
def D50(*a): return D(.5)(*a)
def D75(*a): return D(.75)(*a)
def F(s,l,c,ow,prio,cur):
    "coming layers: by share, and what the pass has read itself goes first among the passed"
    if not s.first: return A1(s,l,c,ow,prio,cur)
    o=np.maximum(ow,0); sh=np.stack([s.shares(k) for k in range(40)])[o,np.maximum(s.oe[c],0)]
    v=(s.score[c]+.05)*s.gain[o,np.maximum(s.oe[c],0)]
    return np.where(ow==l,5e3,np.where((ow>l)&(sh>=.5),1e3+v,v))
def cost(s,l,c,ow,prio,cur):
    "what losing it costs: a passed layer's the chance that later steps use it, a coming layer's also that this prompt does"
    if not s.first: return A1(s,l,c,ow,prio,cur)
    o=np.maximum(ow,0); e=np.maximum(s.oe[c],0); P=1-np.exp(-s.rate[o,e]*s.rowsof[o]); v=1-np.exp(-s.score[c]/s.tau)
    return np.where(ow==l,5e3,np.where(ow>l,P+(1-P)*v,v)*100+s.lc[c]*1e-9)
def need(s,l,c,ow,prio,cur):
    "chance that losing it costs a read: a coming layer's that this prompt uses it, another's that the answer's first rows do"
    if not s.first: return A1(s,l,c,ow,prio,cur)
    o=np.maximum(ow,0); e=np.maximum(s.oe[c],0); P=1-np.exp(-s.rate[o,e]*s.rowsof[o])
    return np.where((ow==l)&(s.need[o,e]>0),5e3,np.where(ow>l,P,s.need[o,e])*100+s.score[c]*s.sw+s.lc[c]*1e-9)
R=dict(today=None,A=A,B=B,C=C)
def job(j):
    n,new,attr,sl=j
    p=EP(sl,**(dict(count="spans",chunk=1,norm=12) if new else {}))
    for k,v in {**(NEW if new else {}),**attr}.items(): setattr(p,k,v)
    return n,run(p,after.DATA,new)
H=dict(t=.75,lo=1/12,least=2,reset=True,halve=8192,cap=4096)
def keepl(s,l,c,ow,prio,cur):
    if not s.first: return A1(s,l,c,ow,prio,cur)
    o=np.maximum(ow,0); e=np.maximum(s.oe[c],0); P=1-np.exp(-s.rate[o,e]*s.rowsof[o]); v=np.where(ow>l,P,s.need[o,e])
    return np.where((ow==l)&(s.need[o,e]>0),5e3,(1-(1-v)*np.exp(-s.keep*s.score[c]))*100+s.lc[c]*1e-9)
if __name__=="__main__":
    after.DATA=d=mix.load(sys.argv[1]); print(" "*22+"".join(f"{k:>12s}" for k,_ in G))
    rec=[(g["name"],g["n"],0,g["steps"][0]["miss"],sum(x["miss"] for x in g["steps"][1:]),len(g["steps"])-1) for g in d]
    def show(n,res):
        out="".join(f"{sum(x[3] for x in q)/len(q):6.0f}/{sum(x[4] for x in q)/sum(x[5] for x in q):5.1f}" for k,g in G for q in [[x for i,x in enumerate(res) if g(i,x)]])
        print(f"{n:22s}{out} | first {sum(x[3] for x in res)} steps {sum(x[4] for x in res)} sum {sum(x[3]+x[4] for x in res)}",flush=True)
    show("recorded",rec); by=sys.argv[1].endswith("a2")
    H=dict(H,lo=1/6)
    def mean(s,ids,rows): return np.mean([np.bincount(ids[a:b][ids[a:b]>=0],minlength=E)/(b-a) for a,b in mix.even(rows,min(rows,s.q))],0)
    EP.share=mean
    J=[(f"ahead {a}",1,dict(H,prule=keepl,ahead=float(a),keep=.002),5600) for a in (2,4,8,15,30,60,120)]
    with mp.get_context("fork").Pool(7) as w:
        for n,res in w.imap(job,J): show(n,res)
