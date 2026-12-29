import numpy as np
from mix import even, L, f32
ROWS=4096
def one(p,g,new):
    first=dm=dn=dr=0; p.pp2=None; p.lg={}
    if p.reset: p.gain[:]=1
    for si,st in enumerate(g["steps"]):
        prompt=st["kinds"]>0 or any(x.ndim==1 for x in st["ids"].values()); q=max(1,st["reqs"] or g["n"]); nr=0; rows=max((x.shape[0] for x in st["ids"].values() if x.ndim>1),default=999); counts=si==0 and rows<=getattr(p,'rows_max',ROWS)
        p.first=si==0; p.q=q
        for l in sorted(st["ids"]):
            if l>=L: continue
            ids=st["ids"][l].astype(np.int32)
            if ids.ndim==1:
                dm+=p.prompt_layer(l,ids)
                if counts: p.count_prompt(l,ids)
                continue
            ids=ids[ids[:,0]>=0]; n=len(ids); u=np.unique(ids[ids>=0]); nr=max(nr,n)
            if counts: p.count_prompt(l,u)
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
        else: dn+=1; dr+=nr
    p.spans=None; return first,dm,dn,dr

def one_later(p,g,st,new):
    q=max(1,st["reqs"] or g["n"]); prompt=st["kinds"]>0 or any(x.ndim==1 for x in st["ids"].values()); p.first=False
    for l in sorted(st["ids"]):
        if l>=L: continue
        ids=st["ids"][l].astype(np.int32)
        if ids.ndim==1: p.prompt_layer(l,ids); continue
        ids=ids[ids[:,0]>=0]; n=len(ids); u=np.unique(ids[ids>=0])
        if prompt and n>32 or st["kinds"]>0:
            p.prompt_layer(l,u,ids)
            g0=p.gain[l].copy(); q1=min(q,n); p.spans=[(max(a,b-256),b) for a,b in even(n,q1)]; p.pairs(l,ids); p.gain[l]=g0
            continue
        q1=min(q,n) if n else 1; p.spans=even(n,q1)
        p.tick+=1; p.dc+=1
        if p.dc>=L:
            p.dc=0; p.es*=p.decay; r=~p.prob&(p.ol>=0); p.score[r]=p.es[p.ol[r],p.oe[r]]
        sl=p.e2s[l,u]; h=sl>=0; hs=sl[h]
        p.prob[hs]=False; p.lc[hs]=p.tick; p.es[l,u[h]]=np.minimum(p.es[l,u[h]]+f32(1),f32(32)); p.score[hs]=p.es[l,u[h]]
        p.pairs(l,ids); p.floor_gain_(l)
        if (~h).any(): p.place(l,u[~h],hs,prefill=False)
