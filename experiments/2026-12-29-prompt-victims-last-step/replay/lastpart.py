"""A prompt of N rows in one step without a plan, put together from recorded rows, then the whole recorded answer of one of the prompts: what the prompt reads,
and what the answer reads in its first 100 tokens and in all, by the rule for the experts of the layers that have run. Simulation."""
exec(open("one4000d.py").read().split('def rowsfor',1)[0].rsplit("def job(j):",1)[0])
import numpy as np
class LP(CP):
    kp=None; blend=0.; oracle_next=None; mark=False
def tail_(s): return None
def rule(s,l,c,ow,prio,cur):
    "coming layers: that this prompt uses it; layers that have run: by ``mode``"
    if not s.first: return A1(s,l,c,ow,prio,cur)
    o=np.maximum(ow,0); e=np.maximum(s.oe[c],0); P=1-np.exp(-s.rate[o,e]*s.rowsof[o]); sc=s.score[c]
    come=1-(1-P)*np.exp(-.002*sc); need=s.need[o,e]
    if s.oracle_next is not None: need=s.oracle_next[o,e]
    k=.002 if s.kp is None else s.kp
    past=1-(1-need)*np.exp(-k*np.maximum(0,sc-s.off))
    past=np.minimum(past,1)*s.w
    return np.where((ow==l)&(s.need[o,e]>0),5e3,np.where(ow>l,come,past)*100+s.lc[c]*1e-9)
LP.off=0.; LP.w=1.
def rows_of(l,size,G):
    if l>=20: return parts(D_[G]['steps'][0],l,1)[0]
    own=parts(D_[G]["steps"][0],l,1)[0]; x=[own]+[parts(D_[g]["steps"][0],l,1)[0] for g in PR if g!=G and D_[g]["steps"][0]["ids"].get(l) is not None and D_[g]["steps"][0]["ids"][l].ndim>1]
    n=sum(map(len,x))
    if n<size:  # longer prompts: the rows of the other recorded answers as well
        for i,g in enumerate(D_):
            if i==G: continue
            for st in g["steps"][1:]:
                y=st["ids"].get(l)
                if y is None or y.ndim==1: continue
                y=y.astype(np.int32); y=y[y[:,0]>=0]; x.append(y); n+=len(y)
            if n>=size: break
    x=np.concatenate(x)
    return x[:size][::-1].copy()
def next_use(G,k):
    m=np.zeros((L,E))
    for i,st in enumerate(D_[G]["steps"][1:k+1]):
        for l,x in st["ids"].items():
            if l<L and x.ndim>1: x=x[x>=0].astype(int); u=np.unique(x); m[l,u]=np.maximum(m[l,u],1-i/(k+1))
    return m
def job(j):
    n,attr,size,G=j; p=copy.deepcopy(BASE); p.first=False; p.hold=0.; p.more=False; p.last=np.zeros((L,E)); p.pp2=None; p.lg={}; p.gain[:]=1
    m=np.zeros(L,int); p.need=np.zeros((L,E)); p.rowsof=np.array([size]*20+[128]*20,float)
    for k,v in attr.items():
        if k=="oracle": p.oracle_next=next_use(G,v)
        else: setattr(p,k,v)
    got=0
    for l in range(40):
        x=rows_of(l,size,G); got=max(got,len(x)); m[l]=seg(p,l,x,size)
    held=np.array([(p.ol==l).sum() for l in range(L)])
    b=D_[G]["steps"]; tok=0; r=[]; t=[]
    for k in range(1,len(b)):
        r.append(step(p,b[k],1,None,0,False)); tok+=(b[k+1].get("acc") or 0) if k+1<len(b) else 0; t.append(tok)
    r=np.array(r); t=np.array(t); h=int(np.searchsorted(t,100))+1
    return got,m[:20].sum(),m[20:].sum(),held[:20].mean(),r[:h].sum(),r.sum(),t[-1],[r[a:a+20].mean() for a in (0,20,40,60)]
if __name__=="__main__":
    D_=mix.load(sys.argv[1]); after.DATA=D_; BASE=LP(5600,count="spans",chunk=1,norm=12)
    for k,v in {**NEW,**H,"prule":needl}.items(): setattr(BASE,k,v)
    run(BASE,D_[:14],True); print(sys.argv[1],flush=True)
    new=dict(prule=rule,mode="each",twenty=False)
    R=[("before",dict(prule=None,twenty=False)),("now, 60 rows",dict(new,ahead=60.))]+eval(open(sys.argv[2]).read())
    SZ=[int(x) for x in sys.argv[3].split(",")]; GS=(14,15,16)
    J=[(n,a,c,G) for c in SZ for n,a in R for G in GS]
    with mp.get_context("fork").Pool(6) as w: X=list(w.imap(job,J))
    ref={}
    for i in range(0,len(J),len(GS)):
        n,_,c,_=J[i]; x=X[i:i+len(GS)]; f=lambda k: np.mean([y[k] for y in x]); pr=f(1)+f(2); v=(pr,f(4),f(5))
        if n=="before": ref=v
        s="" if n=="before" else " | against before: prompt %+5.1f%%, 100 tokens %+5.1f%%, answer %+5.1f%%, both %+5.1f%%"%(100*(pr/ref[0]-1),100*(v[1]/ref[1]-1),100*(v[2]/ref[2]-1),100*((pr+v[2])/(ref[0]+ref[2])-1))
        print(f"{x[0][0]:6d} rows {n:26s} prompt {pr:5.0f} ({f(1):4.0f}+{f(2):4.0f}) held 0-19 {f(3):3.0f} | 100 tokens {v[1]:5.0f}, answer ({f(6):.0f}) {v[2]:5.0f}, a step "+" ".join(f"{np.mean([y[7][k] for y in x]):4.1f}" for k in range(4))+s,flush=True)
