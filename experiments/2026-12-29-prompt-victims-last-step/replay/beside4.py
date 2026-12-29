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
def job(j):
    n,attr,ga,gb=j; p=copy.deepcopy(BASE); p.first=False
    for k,v in attr.items(): setattr(p,k,v)
    A_,B_=D_[ga],D_[gb]; qa=A_["n"]; a=A_["steps"]; b=B_["steps"]
    p.pp2=None; p.lg={}; p.gain[:]=1
    step(p,a[0],qa,None,0,len(parts(a[0],2,qa)[0])>32)
    for i in range(1,41): step(p,a[i],qa,None,0,False)
    f=step(p,a[41],qa,b[0],1,True); r=[]
    for k in range(1,min(41,len(b),len(a)-41)): r.append(step(p,a[41+k],qa,b[k],1,False))
    return f,sum(r[:10])/10,sum(r)/len(r)
if __name__=="__main__":
    D_=mix.load(sys.argv[1]); after.DATA=D_; BASE=BP(5640,count="spans",chunk=1,norm=12)
    for k,v in {**NEW,**H,"prule":needl}.items(): setattr(BASE,k,v)
    run(BASE,D_[:14],True)
    R=[("now, 60 rows",dict(mode="each",keep=.8,prule=keepl,ahead=60.))]+[(f"{x} rows",dict(mode="each",keep=.8,prule=keepl,ahead=float(x))) for x in (15,8,4,2)]
    S=[(ga,gb) for ga in (23,24,21,22) for gb in (14,15,16,17)]
    with mp.get_context("fork").Pool(4) as w: X=w.map(job,[(n,at,ga,gb) for n,at in R for ga,gb in S],chunksize=1)
    print(sys.argv[1]); print(f"{'prompt while':22s}"+"".join(f"{k:>24s}" for k in ("one prose answer","one code answer","four prose","four code")))
    for i,(n,_) in enumerate(R):
        x=np.array(X[i*16:(i+1)*16]).reshape(4,4,3).mean(1); print(f"{n:22s}"+"".join(f"{a:10.0f}/{b:6.1f}/{c:6.1f}" for a,b,c in x),flush=True)
