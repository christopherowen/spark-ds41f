"""Replay, third version. A step's plan is a rule: price of a row (or of a wrong row) over a step's fixed cost.
Texts: the 28 recorded answers, and four copies built from the recorded copying steps of one request (all drafts right, chance 0CH)."""
import sys,pickle,os; sys.path.insert(0,'/tmp/draft-price-replay/two/budget')
from pauses import *
from engine import Estimator, FEAT, rc
B='/tmp/draft-price-replay/two/budget/'
CH=.985; INIT=np.array([.68,.55,.5,.48,.46]); SHRINK,PRIOR=.25,.60; ALPHA=.05
def copies():
    if os.path.exists(B+'copies.npy'): return np.load(B+'copies.npy',allow_pickle=True)
    import importlib.util as u; from pathlib import Path
    old=sys.argv; sys.argv=['x','.']; sp=u.spec_from_file_location('st','experiments/2026-12-28-long-copies/steps.py'); st=u.module_from_spec(sp); sp.loader.exec_module(st); sys.argv=old
    out=[]
    for g,steps in st.load(Path(B)/'rec-base'):
        if g['name']!='copy1': continue
        r=[np.stack([l[2] for l in s['layers']]) for s in steps if len(s['layers'])==40 and all(l[2].shape==(16,6) for l in s['layers'])]
        r=[x for x in r if (x[:,:,0]>=0).all()]; out.append(np.concatenate(r,1).astype(np.int64))
    o=np.empty(len(out),object); o[:]=out; np.save(B+'copies.npy',o,allow_pickle=True); return o
COP=copies()
ROLL=False   # take back the heat of rejected drafts' experts, as candidate-91 does
PROT=24   # the engine takes a step of more rows for a prompt (prefill_protect_rows)
def as_prompt(pool,r):
    m=0
    for l in range(L): ids=np.unique(r[l]); m+=int((pool[0][l,ids]<0).sum()); prefill_layer(pool,l,ids.astype(np.int64))
    return m

class Text:
    def __init__(s,i): s.a=A[i]; s.i=i; s.name=s.a["name"]; s.n=len(s.a["ix"])
    def at(s,p): x=s.a["ix"][p]; return FEAT[x],s.a["nd"][p],s.a["acc"][p],R_[x]
class Copy:
    def __init__(s,k): s.r=COP[k%3][:,(0 if k<3 else 500):][:,:700]; s.i=None; s.name='copy'; s.n=s.r.shape[1]-16
    def at(s,p): return None,15,15,s.r[:,p:p+16]
def drive(P,texts,streams=1,slots=5640,w=W,seed=0,pauses=PAUSES,noise=0.05,spike=0.004,free_from=0):
    g=np.random.default_rng(1000+seed); pool=new_pool(slots); jr=np.zeros((L,E,4)); act=[]; T={}
    fresh=np.zeros((L,E),bool); un,ev=40.,100.; tok=cost=None; now=0.; path=[]; nth=0; est=Estimator(); cal=rc.RequestCalibration(streams); free=list(range(streams)); todo=list(texts); fs=[]
    while todo or act:
        if not act and nth: P.pause(); now+=pauses[(nth-1)%len(pauses)]/1e3
        new=False
        while todo and free:
            x=todo.pop(0); nth+=1; new=True
            if x.i is not None:
                for l,ids in PRE.get(x.i,[]): prefill_layer(pool,l,ids)
                if f"prompt_{x.i}" in d: step(pool,d[f"prompt_{x.i}"].astype(np.int64),jr)
            fresh&=pool[0]>=0; z=free.pop(0); cal.reset(z); act.append(dict(x=x,p=0,stale=INIT.copy(),z=z,done=1.,c=nth>free_from))
        if new: tok=None; P.added()
        n=len(act); dq=[q for q in act if q['x'].name!='copy']
        if dq: cal.observe(np.array([q['z'] for q in dq]),np.array([q['done'] for q in dq]),np.full(len(dq),6.),np.full(len(dq),True),np.array([q['stale'] for q in dq],np.float32))
        plan=[]
        for q in act:
            if q['x'].name=='copy': plan.append(CH**np.arange(1,16)); continue
            c=q['stale'].astype(float).copy()
            if n>1: c[0]+=SHRINK*(PRIOR-c[0])
            plan.append(np.cumprod(c))
        price=P.price(n,now,any(q["x"].name=="copy" for q in act),any(q["p"]==0 for q in act)); v=np.sort(np.concatenate(plan))[::-1]; k=np.arange(len(v)+1); right=np.concatenate([[0],np.cumsum(v)])
        t_=n+right; c_=P.cost(n+k,price) if hasattr(P,'cost') else 1+price*((k-right) if P.wrong else (n+k)); u=t_/c_; b=int(np.argmax(u)); use=u[b]; last=P.last(n+b,price) if hasattr(P,'cost') else price
        if n==1 and getattr(P,'keep_first_out',False) and act[0]['p']==0: b=99
        elif n==1:
            if P.sums:
                tok,cost=(t_[b],c_[b]) if tok is None else (tok+ALPHA*(t_[b]-tok),cost+ALPHA*(c_[b]-cost)); use=tok/cost
            else: tok=use if tok is None else tok+ALPHA*(use-tok); use=tok
            b=99
        cut=use*price/(1+use*price) if P.wrong else use*last
        cand=[]
        for j,q in enumerate(act):
            f,nd,acc,rt=q['x'].at(q['p']); q['acc'],q['rt']=acc,rt
            if f is None: q['c']=np.full(15,CH); sv=plan[j]
            else:
                pr=est.predict(f); sh=cal.shift[q['z']]; c=pr/(pr+(1-pr)*np.exp(-sh)) if sh else pr; q['f'],q['pr'],q['c']=f,pr,c; sv=np.cumprod(c)[:nd]
            cand+=[(s_,j) for s_ in sv if s_>=cut]
        cand=sorted(cand,reverse=True)[:b]; cal.floor[[q['z'] for q in act]]=cut if n==1 or len(cand)<b or not cand else max(cut,cand[-1][0])
        if getattr(P,'fair',False) and n>1 and not (any(q['p']==0 for q in act)):
            # Each request's own rate: a draft adds s/T of its request's tokens, so one that gets few tokens a step bids more.
            def pick(sv):
                return sorted([(np.log1p(x/t),j) for j,v_ in enumerate(sv) for x,t in zip(v_,1+np.concatenate([[0],np.cumsum(v_)[:-1]]))],reverse=True)
            bids=pick(plan); u=np.concatenate([[0],np.cumsum([x for x,_ in bids])])-n*np.log(P.cost(n+np.arange(len(bids)+1),price)); b=int(np.argmax(u))
            bar=n*np.log(P.cost(np.array([n+b+1.]),price)/P.cost(np.array([n+b+0.]),price))[0]
            sv=[]
            for j,q in enumerate(act): sv.append(plan[j] if q['x'].name=='copy' else np.cumprod(q['c'])[:q['x'].at(q['p'])[1]])
            cand=[x for x in pick(sv) if x[0]>=bar][:b]
        rows=[]; ka=[]; cnt=np.bincount([x[1] for x in cand],minlength=n).astype(int)
        for j,q in enumerate(act): vv=int(cnt[j]); good=min(vv,q['acc']); rows.append((q['rt'][:,:good+1],q['rt'][:,good+1:vv+1])); ka.append((vv,good))
        ok=np.concatenate([x[0] for x in rows],1); bad=np.concatenate([x[1] for x in rows],1); r=np.ascontiguousarray(np.concatenate([ok,bad],1)); pre=(pool[0]>=0).copy(); live=r.shape[1]
        miss=int(step(pool,r,jr).sum()) if live<=PROT else as_prompt(pool,r); (rollback(pool,r,jr,ok.shape[1]) if ROLL and live<=PROT else None); post=pool[0]>=0; ms=w[0]+w[1]*live+w[2]*miss
        used=np.zeros((L,E),bool)
        for l in range(L): used[l,r[l].ravel()]=True
        fresh&=~used; gone=pre&~post; un=.98*un+(gone&fresh).sum(); ev=.98*ev+miss; fresh&=post; fresh|=post&~pre
        seen=ms*(1+noise*g.normal())+(g.uniform(150,900) if g.random()<spike else 0.); tn=n+sum(x[1] for x in ka)
        P.ran(n,live,miss,seen/1e3,min(1.,un/max(ev,1.)),tn); now+=seen/1e3; counted=nth>free_from
        for q,(vv,good) in zip(act,ka):
            if q['x'].name!='copy': est.step(q['f'],q['pr'],vv,good); q['stale']=q['c'].copy(); q['done']+=1+good
            q['p']+=1+good
            if counted: t=T.setdefault(q['x'].name,np.zeros(5)); t+=(1+good,1/n,vv,good,ms/n)
        if counted:
            path.append((nth,price,cut,live,miss,tn,n,ms))
            if new: fs.append(ms)
        for q in [q for q in act if q['p']>=q['x'].n]: act.remove(q); free.append(q['z'])
    pa=np.array(path,float); f=lambda t:1e3*t[0]/t[4]; tot=sum(T.values())
    return dict(all=f(tot),**{k:f(t) for k,t in T.items()},drafts=tot[2]/tot[1],right=tot[3]/max(1,tot[2]),price=pa[:,1].mean(),sd=pa[:,1].std(),cut=pa[:,2].mean(),first=np.mean(fs) if fs else 0,path=pa)
class Base:
    wrong=False; sums=False
    def pause(s): pass
    def added(s): pass
    def ran(s,*a): pass
class Fixed(Base):
    def __init__(s,p,wrong=False,sums=False): s.p,s.wrong,s.sums=p,wrong,sums
    def price(s,n,now,copying=False,first=False): return s.p
class Now(Base):
    """The fit as it is (count=True) or with pauses kept out."""
    def __init__(s,count=False): s.m=OnlineStepCostModel(.38); s.count=count; s.last=None
    def pause(s):
        if not s.count: s.m._last_t=None
    added=pause
    def price(s,n,now,copying=False,first=False):
        if s.last is not None: s.m._last_rows=s.last
        c=s.m.row_cost(n); s.m.observe(now_s=now,num_reqs=n,rows=1,pure_decode=True); return c
    def ran(s,n,live,miss,dt,lost,tn): s.last=live
def order(z):
    g=np.random.default_rng(z); p=[i for i in real if A[i]["name"]=="prose"]; c=[i for i in real if A[i]["name"]=="code"]; g.shuffle(p); g.shuffle(c); return [Text(x) for q in zip(p,c) for x in q]
def texts(kind,z,streams):
    if kind in ('prose','code'): o=[x for x in order(z) if x.name==kind]; return (o[:4]+o+o)[:max(16,3*streams)]
    if kind=='pure': return [Copy((k+z)%6) for k in range(streams+2)]
    if kind=='copy': return order(z)[:4]+[Copy(k) for k in range(streams)]
    if kind=='mix': o=order(z)[:12]; return o[:4]+[y for k in range(3) for y in (o[4+2*k],Copy(k),o[5+2*k])]
    o=order(z); return o[:6]+o
def _call(j): return _run(j)
def compare(arms,ref,streams=1,kind='text',seeds=range(5),show=True,**k):
    global _run
    jobs=[(a,z) for a in arms for z in seeds]; ff=dict(text=6,copy=0,mix=0,pure=0,prose=4,code=4)[kind]
    def _run(j): a,z=j; o=drive(arms[a](),texts(kind,z,streams),streams,seed=z,free_from=ff,**k); o['path']=o['path'][:,3:].sum(0).tolist()+[len(o['path'])]; return o
    with get_context("fork").Pool(14) as p: res=dict(zip(jobs,p.map(_call,jobs,chunksize=1)))
    if show:
        for a in arms:
            g=lambda key: np.mean([100*(res[a,z].get(key,np.nan)/res[ref,z].get(key,np.nan)-1) for z in seeds]) if key in res[a,seeds[0]] else np.nan; m=lambda key: np.mean([res[a,z][key] for z in seeds]); x=np.array([100*(res[a,z]['all']/res[ref,z]['all']-1) for z in seeds])
            print(f"{a:36s} {m('all'):6.2f} tok/s {x.mean():+6.2f} ±{x.std(ddof=1)/len(x)**.5:.2f}%  prose {g('prose'):+5.2f} code {g('code'):+5.2f} copy {g('copy'):+5.2f} drafts {m('drafts'):5.2f} right {m('right'):.2f} price {m('price'):.3f} ±{m('sd'):.3f} cutoff {m('cut'):.3f} first step {m('first'):.0f} ms",flush=True)
    return res
if __name__=="__main__":
    print([c.shape for c in COP])
    arms={"now, pauses kept out":Now}
    arms.update({f"rows, {c}":(lambda c=c:Fixed(c)) for c in (.08,.14,.2,.28,.38)}); arms.update({f"wrong rows, {c}":(lambda c=c:Fixed(c,True)) for c in (.05,.08,.12,.16,.2,.25,.32,.4)})
    for n in (1,2,4,8):
        print(n,"at once"); r=compare(arms,"now, pauses kept out",n,seeds=range(4))
        q=np.array([np.mean([r[a,z]['path'] for z in range(4)],0) for a in arms if a!="now, pauses kept out"]); live,miss,tn,_,_,st=q.T; wr=live-tn
        X=np.column_stack([np.ones(len(st)),st,wr]); b,*_=np.linalg.lstsq(X,miss,rcond=None); res=miss-X@b
        print("   reads of the whole text = %.0f + %.1f a step + %.1f a wrong row (rest %.0f of %.0f); a token's own %.1f"%(*b,res.std(),miss.mean(),b[0]/tn.mean()))
    print("four copies"); compare(arms,"now, pauses kept out",4,'copy',seeds=range(3))
    print("one copy between texts"); compare(arms,"now, pauses kept out",1,'mix',seeds=range(3))
