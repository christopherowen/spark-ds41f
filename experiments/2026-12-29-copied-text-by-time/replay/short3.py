"""Two Sparks simulated (10,240 slots): which change makes a short question's first step read more. A long prompt first, as in the two-Spark client, then the
recorded groups of one request in their order. Missing experts of the first step and of each later step.
undone: experts read only for rejected drafts are given up again after the step (as before 9e6aa4fc667); kept: they stay (as since then).
order: what a prompt of more than 64 rows evicts, before (8262b18c686's parent) and new."""
import sys, copy, multiprocessing as mp
exec(open("lastchunk.py").read().rsplit('if __name__=="__main__":',1)[0])
class TP(CP):
    pairs_on=False; hold=None; undo='none'; early=False
    def pairs(s,*a):
        if s.pairs_on: super().pairs(*a)
    def floor_gain_(s,*a):
        if s.pairs_on: super().floor_gain_(*a)
        if s.hold:
            l=a[0]; t,c=s.hold; s.gain[l]=s.gain[l] if s.pairs_on else 1; k=s.shares(l)>=t; e=np.maximum(s.es[l],0)+f32(.05); s.gain[l][k]=np.maximum(s.gain[l][k],np.maximum(1,(c+.05)/e[k]))
def rule(s,l,c,ow,prio,cur):
    l=s.cur
    if not s.first: return A1(s,l,c,ow,prio,cur)
    o=np.maximum(ow,0); e=np.maximum(s.oe[c],0); P=1-np.exp(-s.rate[o,e]*s.rowsof[o]); v=np.where(ow>l,P,s.need[o,e])
    return np.where((ow==l)&(s.need[o,e]>0),5e3,(1-(1-v)*np.exp(-.002*s.score[c]))*100+s.lc[c]*1e-9)
def old(s,l,c,ow,prio,cur): return np.where(cur,prio+2e3,np.where(s.score[c]>=1.0,prio+1e3,prio))
def long(p,rows,size=16384,seed=1):
    r=np.random.default_rng(seed); n=-(-rows//size)
    for c in range(n):
        k=min(size,rows-c*size); p.first=True; p.need=np.zeros((L,E)); p.rowsof=np.array([k]*20+[128 if c==n-1 else 1]*20,float)
        for l in range(40 if c==n-1 else 20):
            x=longp(l,0,10**9); p.cur=l; seg(p,l,x[np.sort(r.integers(0,len(x),k))] if l<20 else x,k)
def group(p,g,back):
    if p.early and p.ns.max()>=4: p.idle()
    p.first=False; p.pp2=None; p.lg={}; p.journal={}; last=None; first=later=n=0
    if p.pairs_on: p.gain[:]=1
    p.begin(g)
    for i,st in enumerate(g["steps"]):
        if last and p.undo=='full': p.rejected_spans([(0,*last)])
        elif last and p.undo=='score':  # as never used, but the slot is an ordinary one, just used
            for l,(ids,u,es,sl,lc,pr) in p.journal.items():
                e=u[~np.isin(u,ids[:max(1,last[1])])]; p.es[l,e]=np.maximum(es[~np.isin(u,ids[:max(1,last[1])])],0); c=p.e2s[l,e]; h=c>=0; p.score[c[h]]=p.es[l,e[h]]
        p.journal={}; last=None; m=0; q=max(1,st["reqs"] or g["n"]); p.first=i==0
        for l in sorted(st["ids"]):
            if l>=L: continue
            ids=st["ids"][l].astype(np.int32); p.cur=l
            if ids.ndim==1:
                m+=p.prompt_layer(l,ids)
                if i==0: p.count_prompt(l,ids)
                continue
            ids=ids[ids[:,0]>=0]; r=len(ids); u=np.unique(ids[ids>=0])
            if i==0: p.count_prompt(l,u)
            if r>64:
                m+=p.prompt_layer(l,u,ids)
                if p.pairs_on: g0=p.gain[l].copy(); q1=min(q,r); p.spans=[(max(a,b-256),b) for a,b in even(r,q1)]; p.pairs(l,ids); p.gain[l]=g0
                continue
            p.spans=even(r,min(q,r)) if r else [(0,0)]
            p.tick+=1; p.dc+=1
            if p.dc>=L:
                p.dc=0; p.es*=p.decay; k=~p.prob&(p.ol>=0); p.score[k]=p.es[p.ol[k],p.oe[k]]
            sl=p.e2s[l,u]; h=sl>=0; s0=np.maximum(sl,0)
            if p.undo!='none' and q==1 and r>1: p.journal[l]=(ids,u,p.es[l,u].copy(),sl.copy(),np.where(h,p.lc[s0],0),np.where(h,p.prob[s0],True))
            hs=sl[h]; p.prob[hs]=False; p.lc[hs]=p.tick; p.es[l,u[h]]=np.minimum(p.es[l,u[h]]+f32(1),f32(32)); p.score[hs]=p.es[l,u[h]]
            p.pairs(l,ids); p.floor_gain_(l)
            if (~h).any(): p.place(l,u[~h],hs,prefill=False); m+=int((~h).sum())
        if q==1 and st["acc"] is not None and 0 in p.journal: last=(len(p.journal[0][0]),max(1,st["acc"]))
        if i==0: first=m
        else: later+=m; n+=1
    p.end(g); p.spans=None; return first,later,n
def job(j):
    name,attr,back,rows=j; p=TP(10240,count="spans",chunk=1,norm=12)
    for k,v in {**NEW,**H,**attr}.items(): setattr(p,k,v)
    p.start(); p.begin(D_[0]); p.pp2=None; out=[]
    if rows: long(p,rows)
    for g in D_:
        if g["n"]==4 and not g["name"].startswith("copy"): p.idle()
        out.append((g["name"],g["n"],0)+tuple(group(p,g,back)))
    return out
if __name__=="__main__":
    D_=mix.load(sys.argv[1]); after.DATA=D_; print(sys.argv[1],[g["name"] for g in D_[:12]],flush=True)
    new=dict(prule=rule,mode="each",ahead=60.); O=dict(prule=old)
    from halve import show, G
    print(" "*26+"".join(f"{k:>12s}" for k,_ in G))
    C=[("given up",new,"full"),("kept",new,"none")]+[(f"{t} as {c}",dict(new,hold=(t,c)),"none") for t in (.25,.375,.5) for c in (2.,4.,32.)]
    C+=[("pairs",dict(new,pairs_on=True),"none")]+[(f"pairs {t} as {c}",dict(new,pairs_on=True,hold=(t,c)),"none") for t in (.25,.5) for c in (1.,2.,4.)]
    J=[(n,dict(a,undo=b),None,110000) for n,a,b in C]
    with mp.get_context("fork").Pool(6) as w:
        for j,x in zip(J,w.imap(job,J)): show(j[0],x)
