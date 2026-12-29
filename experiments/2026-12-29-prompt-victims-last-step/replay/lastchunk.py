"""A prompt that comes while an answer runs, put together from recorded steps: the answer's steps 1 to 40, the prompt with the answer's next rows beside it,
then 40 steps with the rows of both. Same pool before, by rule. Missing experts of the prompt step, and of each of the next 10 and 40 steps."""
import sys, copy, multiprocessing as mp
src0=open('eprompt6.py').read().split('if __name__=="__main__":')[0]
o="s.need[l]=1-np.exp(-s.ahead*np.bincount(ids[ids>=0],minlength=E)/rows)"; assert src0.count(o)==1
src0=src0.replace(o,"s.need[l]=1-np.exp(-s.ahead*s.share(ids,rows))")
exec(src0)
import mix
from mix import even, L
H=dict(H,halve=8192,cap=4096,lo=1/6,ahead=60.,sw=1.2)
def parts(st,l,q):
    x=st["ids"].get(l)
    if x is None or x.ndim==1: return None
    x=x.astype(np.int32); x=x[x[:,0]>=0]; return x,(even(len(x),min(q,len(x))) if len(x) else [])
def joined(a,qa,b,qb,l):
    out=[]; sp=[]; n=0
    for st,q in ((a,qa),(b,qb)):
        if st is None: continue
        r=parts(st,l,q)
        if r is None: return None
        out.append(r[0]); sp+=[(x+n,y+n) for x,y in r[1]]; n+=len(r[0])
    return np.concatenate(out),sp
def step(p,a,qa,b,qb,prompt):
    p.first=prompt; m=0; J=[joined(a,qa,b,qb,l) for l in range(L)]
    if prompt: p.need=np.zeros((L,E)); p.rowsof=np.array([len(j[0]) if j else 2000 for j in J],float)
    for l in range(L):
        if J[l] is None: continue
        ids,sp=J[l]; u=np.unique(ids[ids>=0]); n=len(ids)
        if n>32:
            p.sp=sp; m+=p.prompt_layer(l,u,ids); g0=p.gain[l].copy(); p.spans=[(max(x,y-256),y) for x,y in sp]; p.pairs(l,ids); p.gain[l]=g0; continue
        p.spans=sp; p.tick+=1; p.dc+=1
        if p.dc>=L:
            p.dc=0; p.es*=p.decay; r=~p.prob&(p.ol>=0); p.score[r]=p.es[p.ol[r],p.oe[r]]
        sl=p.e2s[l,u]; h=sl>=0; hs=sl[h]
        p.prob[hs]=False; p.lc[hs]=p.tick; p.es[l,u[h]]=np.minimum(p.es[l,u[h]]+f32(1),f32(32)); p.score[hs]=p.es[l,u[h]]
        p.pairs(l,ids); p.floor_gain_(l)
        if (~h).any(): p.place(l,u[~h],hs,prefill=False); m+=int((~h).sum())
    p.spans=None; return m
class BP(EP):
    mode="all"; live=0.; sp=None
    def share(s,ids,rows):
        if s.mode=="all" or s.sp is None: return np.bincount(ids[ids>=0],minlength=E)/rows
        return np.mean([np.bincount(ids[a:b][ids[a:b]>=0],minlength=E)/(b-a) for a,b in s.sp],0)
def needl(s,l,c,ow,prio,cur):
    if not s.first: return A1(s,l,c,ow,prio,cur)
    o=np.maximum(ow,0); e=np.maximum(s.oe[c],0); P=1-np.exp(-s.rate[o,e]*s.rowsof[o]); v=np.where(ow>l,P,s.need[o,e])
    if s.live: v=1-(1-v)*np.exp(-s.live*s.score[c])
    return np.where((ow==l)&(s.need[o,e]>0),5e3,v*100+s.score[c]*s.sw+s.lc[c]*1e-9)
def keepl(s,l,c,ow,prio,cur):
    if not s.first: return A1(s,l,c,ow,prio,cur)
    o=np.maximum(ow,0); e=np.maximum(s.oe[c],0); P=1-np.exp(-s.rate[o,e]*s.rowsof[o]); v=np.where(ow>l,P,s.need[o,e])
    return np.where((ow==l)&(s.need[o,e]>0),5e3,(1-(1-v)*np.exp(-s.keep*s.score[c]))*100+s.lc[c]*1e-9)
def held(s,l,c,ow,prio,cur):
    if not s.first: return A1(s,l,c,ow,prio,cur)
    o=np.maximum(ow,0); e=np.maximum(s.oe[c],0); P=1-np.exp(-s.rate[o,e]*s.rowsof[o]); v=np.where(ow>l,P,s.need[o,e])
    v=1-(1-v)*np.exp(-s.keep*s.score[c])+s.hold*s.last[o,e]
    return np.where((ow==l)&(s.need[o,e]>0),5e3,v*100+s.lc[c]*1e-9)
def goeson(s,l,c,ow,prio,cur):
    "as held, and while more of the prompt follows a layer that has run is needed again by the next chunk, the last one of the round last"
    if not s.first: return A1(s,l,c,ow,prio,cur)
    o=np.maximum(ow,0); e=np.maximum(s.oe[c],0); P=1-np.exp(-s.rate[o,e]*s.rowsof[o]); v=np.where(ow>l,P,s.need[o,e])
    if s.more:
        n=np.where(s.need[o,e]>0,1-np.exp(-s.size*-np.log1p(-np.minimum(s.need[o,e],1-1e-12))/60),P); v=np.where((ow<=l)&(o<20),n,v)
        v=np.where(o<20,np.floor(v*32)/32-((o-l)%20)/(64*20.),v)
    v=1-(1-v)*np.exp(-s.keep*s.score[c])+s.hold*s.last[o,e]
    return np.where((ow==l)&(s.need[o,e]>0),5e3,v*100+s.lc[c]*1e-9)
def used(st):
    m=np.zeros((L,E))
    for l,x in st["ids"].items():
        if l<L: x=x[x>=0]; m[l,np.unique(x)]=1
    return m
PR=[14,15,16,17,18,19,20]
def longp(l,lo,hi):
    x=np.concatenate([parts(D_[g]["steps"][0],l,1)[0] for g in PR if D_[g]["steps"][0]["ids"].get(l) is not None and D_[g]["steps"][0]["ids"][l].ndim>1]) if l<20 else parts(D_[17]["steps"][0],l,1)
    return x[lo:hi] if l<20 else (x[0] if x is not None else None)
def seg(p,l,ids,rows):
    "one layer of a chunk that runs alone"
    if ids is None: return 0
    p.first=True; p.sp=[(0,len(ids))]; u=np.unique(ids[ids>=0]); m=p.prompt_layer(l,u,ids); g0=p.gain[l].copy(); p.spans=[(max(0,len(ids)-256),len(ids))]; p.pairs(l,ids); p.gain[l]=g0; p.spans=None; p.first=False; return m
class CP(BP):
    twenty=False
    def retain(s):
        if not (s.twenty and getattr(s,'more',False)): return super().retain()
        fair=s.S//20; return min(96,fair//2),max(fair,min(208,int(fair*1.25)))
PLAN=dict(prule=goeson,keep=.012,twenty=True,mode="each")
def job(j):
    n,attr,chunks,back=j; p=copy.deepcopy(BASE); p.first=False; p.hold=0.; p.more=False; p.last=np.zeros((L,E)); p.pp2=None; p.lg={}; p.gain[:]=1
    size=13500//chunks; m=np.zeros((chunks,L),int)
    for c in range(chunks):
        last=c==chunks-1; p.more=not last; p.size=size; p.need=np.zeros((L,E)); p.rowsof=np.array([size]*20+[128 if last else 1]*20,float)
        for k,v in (attr if last else PLAN).items(): setattr(p,k,v)
        for l in range(40 if last else 20): m[c,l]=seg(p,l,longp(l,c*size,(c+1)*size),size)
    b=D_[17]["steps"]; r=[step(p,b[k],1,None,0,False) for k in range(1,41)]
    return m,sum(r[:10])/10,sum(r)/40
if __name__=="__main__":
    D_=mix.load(sys.argv[1]); after.DATA=D_; BASE=CP(5640,count="spans",chunk=1,norm=12)
    for k,v in {**NEW,**H,"prule":needl}.items(): setattr(BASE,k,v)
    run(BASE,D_[:14],True); print(sys.argv[1])
    J=[(f"{c} chunks, last by {n}",a,c,0) for c in (2,3) for n,a in (("today's rule",dict(prule=None,twenty=False)),("the new rule",dict(prule=keepl,mode="each",keep=.012,twenty=False)))]
    with mp.get_context("fork").Pool(4) as w:
        for (n,*_),(m,a,b) in zip(J,w.map(job,J)): print(f"{n:34s} chunk before {m[-2].sum():5d} | last chunk, layers 0-11 {m[-1][:12].mean():4.0f} each, 12-19 {m[-1][12:20].mean():4.0f}, 20-39 {m[-1][20:].mean():4.0f}, all {m[-1].sum():5d} | later {a:.0f} {b:.0f}",flush=True)
