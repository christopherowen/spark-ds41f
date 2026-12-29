"""The replay of better-draft-choice with what it leaves out: the pause between two requests, and how the fit takes it.
One request (or n) at a time through the real slot pool rules; rejected drafts' experts stay, as in the gains build."""
import sys, os, ast, json, types
R='/tmp/draft-price-replay/experiments/x/replay'
sys.path.insert(0,R)
from many2 import *            # pool, answers, SV (survival of each draft), OnlineStepCostModel of r10
real=[i for i,a in enumerate(A) if a["name"]!="warm"]
# the pauses of eight boots, ms, without the four-request groups
PAUSES=[1754,1428,1538,2081,1699,1809,1619,1579,1643,2052,1543,2055,1507,1807,1456,2052,1641,1891,1626]
def drive(P,order,streams=1,slots=5212,w=W,seed=0,pauses=PAUSES,noise=0.06,spike=0.004):
    """tokens/s of prose, code and all; drafts a step; the price path."""
    g=np.random.default_rng(1000+seed); pool=new_pool(slots); jr=np.zeros((L,E,4)); todo=list(order); act=[]; T={'prose':np.zeros(5),'code':np.zeros(5)}
    fresh=np.zeros((L,E),bool); un,ev=40.,100.; rate=None; now=0.; reads=0; path=[]; nth=0; per=[]
    while todo or act:
        if not act and nth:
            P.pause(); now+=pauses[(nth-1)%len(pauses)]/1e3
        new=False
        while todo and len(act)<streams:
            i=todo.pop(0); nth+=1; new=True
            for l,ids in PRE.get(i,[]): prefill_layer(pool,l,ids)
            if f"prompt_{i}" in d: step(pool,d[f"prompt_{i}"].astype(np.int64),jr)
            fresh&=pool[0]>=0; act.append([i,0,None]); per.append(np.zeros(4))
        if new: rate=None; P.added()
        n=len(act); sv=[SV[A[q[0]]["ix"][q[1]]][:A[q[0]]["nd"][q[1]]] for q in act]
        # the budget sees the confidences of the step before, the cutoff is applied to this step's
        stale=[q[2] if q[2] is not None else np.cumprod([.68,.55,.5,.48,.46]) for q in act]
        price=P.price(n,now,first=new and n==1); allv=np.sort(np.concatenate(stale))[::-1]
        use=np.max((n+np.concatenate([[0],np.cumsum(allv)]))/(1+price*(n+np.arange(len(allv)+1))))
        if n==1: rate=use if rate is None else rate+.05*(use-rate); use=rate
        cut=P.cut(use,price); rows=[]; live=n; acc=0
        for q,v in zip(act,sv):
            a=A[q[0]]; s=a["ix"][q[1]]; k=int((v>=cut).sum()); good=min(k,a["acc"][q[1]]); rows.append((R_[s][:,:good+1],R_[s][:,good+1:k+1])); q[1]+=1+good; q[2]=v; live+=k; acc+=good; t=T[a["name"]]; t[0]+=1+good; t[2]+=k; t[3]+=good
        ok=np.concatenate([x[0] for x in rows],1); bad=np.concatenate([x[1] for x in rows],1); r=np.ascontiguousarray(np.concatenate([ok,bad],1)); pre=(pool[0]>=0).copy()
        miss=step(pool,r,jr).sum(); post=pool[0]>=0; ms=w[0]+w[1]*r.shape[1]+w[2]*miss
        used=np.zeros((L,E),bool)
        for l in range(L): used[l,r[l].ravel()]=True
        fresh&=~used; gone=pre&~post; un=.98*un+(gone&fresh).sum(); ev=.98*ev+miss; fresh&=post; fresh|=post&~pre
        seen=ms*(1+noise*g.normal())+(g.uniform(150,900) if g.random()<spike else 0.)
        P.ran(n,live,int(miss),seen/1e3,min(1.,un/max(ev,1.))); now+=seen/1e3; reads+=int(miss)
        for q in act: t=T[A[q[0]]["name"]]; t[1]+=1/n; t[4]+=ms/n
        if n==1: per[-1]+=(1+acc,1,live-1,ms)
        path.append((nth,price,cut,live,miss)); act=[q for q in act if q[1]<len(A[q[0]]["ix"])]
    b=T['prose']+T['code']; f=lambda t:1e3*t[0]/t[4]
    return dict(all=f(b),prose=f(T['prose']) if T['prose'][4] else 0,code=f(T['code']) if T['code'][4] else 0,drafts=b[2]/b[1],price=np.mean([p[1] for p in path]),sd=np.std([p[1] for p in path]),cut=np.mean([p[2] for p in path]),path=path,per=per)
import base; R_=base.R
class Now:
    """The fit as it is: called at the layout of every step with drafts; a pause of up to 1.5 s is taken for a step."""
    def __init__(s,count=True,**k): s.m=OnlineStepCostModel(.38,**k); s.count=count; s.last=None
    def pause(s):
        if not s.count: s.m._last_t=None
    def added(s):
        if not s.count: s.m._last_t=None
    def price(s,n,now,first=False):
        if s.last is not None: s.m._last_rows=s.last       # live rows of the step that just ran
        c=s.m.row_cost(n); s.m.observe(now_s=now,num_reqs=n,rows=1,pure_decode=True); return c
    def cut(s,use,price): return use*price
    def ran(s,n,live,miss,dt,lost): s.last=live
class Fixed(Now):
    def __init__(s,price): super().__init__(); s.p=price
    def price(s,n,now,first=False): return s.p
def order(z):
    g=np.random.default_rng(z); p=[i for i in real if A[i]["name"]=="prose"]; c=[i for i in real if A[i]["name"]=="code"]; g.shuffle(p); g.shuffle(c)
    return [x for q in zip(p,c) for x in q]
def compare(arms,ref,streams=1,seeds=range(8),slots=5212,**k):
    jobs=[(a,z) for a in arms for z in seeds]
    global _run
    def _run(j): a,z=j; o=drive(arms[a](),order(z),streams,slots=slots,seed=z,**k); o.pop('path'); o.pop('per'); return o
    with get_context("fork").Pool(12) as p: res=dict(zip(jobs,p.map(_call,jobs,chunksize=1)))
    for a in arms:
        g=lambda key: np.array([100*(res[a,z][key]/res[ref,z][key]-1) for z in seeds]); m=lambda key: np.mean([res[a,z][key] for z in seeds]); x=g('all')
        print(f"{a:46s} {m('all'):6.2f} tok/s {x.mean():+5.2f} ±{x.std(ddof=1)/len(x)**.5:.2f}%  prose {g('prose').mean():+5.2f} code {g('code').mean():+5.2f}  drafts {m('drafts'):.2f} price {m('price'):.3f} ±{m('sd'):.3f} cutoff {m('cut'):.3f}",flush=True)
    return res
def _call(j): return _run(j)
if __name__=="__main__":
    import time; t=time.time()
    long=[p+300 for p in PAUSES]
    arms={"as it is, recorded pauses":Now,"pauses never counted":lambda:Now(False)}
    arms.update({f"fixed price {p}":(lambda p=p:Fixed(p)) for p in (.1,.14,.18,.22,.26,.3,.34,.38,.42,.46,.5)})
    print("one request"); compare(arms,"pauses never counted"); print(time.time()-t)
    print("four requests"); compare(arms,"pauses never counted",4); print(time.time()-t)
