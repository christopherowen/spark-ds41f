"""The recorded boot in the order of the dgx2 runs' end: warm-up, single requests, four, copies, four copies, then four prose and four code, with the
reads of an idle engine before each group of four. Missing experts per group: first step / each later step, and how many per row."""
import sys
from multiprocessing import get_context
import numpy as np
import first, mix
from first import Q, NEW, E, L, f32
class I(Q):
    idle_on=True
    def idle(s):
        n=0; kept=np.zeros(s.S,bool); want=[]
        for l in range(L):
            sh=s.shares(l); sl=s.e2s[l]; k=(sl>=0)&(sh>=.25); kept[sl[k]]=True
            cold=np.flatnonzero((sl<0)&(sh>=.5)); cold=cold[np.argsort(-sh[cold],kind="stable")][:16]
            if len(cold): want.append((l,cold))
        for l,ex in want:
            ex=ex[:s.S-int(kept.sum())]
            if not len(ex): break
            free0=s.tick; s.place(l,np.sort(ex),np.flatnonzero(kept),prefill=False,init=True); ch=s.e2s[l,ex]; s.lc[ch]=s.tick; kept[ch]=True; n+=len(ex)
        return n
def run(p,data,new):
    p.start(); res=[]
    for gi,g in enumerate(data):
        p.gi=gi
        idle=p.idle() if g["n"]==4 and not g["name"].startswith("copy") else 0
        if hasattr(p,'begin'): p.begin(g)
        r=one(p,g,new)
        if hasattr(p,'end'): p.end(g)
        res.append((g["name"],g["n"],idle)+r)
    return res
from why_core import one
def job(j):
    name,new,attr=j
    p=I(5640,**(dict(count="spans",chunk=1,norm=12) if new else {}))
    for k,v in {**(NEW if new else {}),**attr}.items(): setattr(p,k,v)
    return name,run(p,DATA,new)
if __name__=="__main__":
    DATA=mix.load(sys.argv[1]); print([(i,g["name"],g["n"]) for i,g in enumerate(DATA)])
    H=lambda k:dict(t=.75,lo=1/k,least=2,reset=True)
    J=[("old counts",0,{}),("by row",1,{}),("1/32",1,H(32)),("1/12",1,H(12)),("1/8",1,H(8))]
    with get_context("fork").Pool(5) as w: R=dict(w.imap(job,J))
    print(f"{'group':14s}"+"".join(f"{n:>30s}" for n in R)); 
    for i,g in enumerate(DATA):
        if g["n"]==1 and not g["name"].startswith("copy"): continue
        print(f"{i:2d} {g['name']:11s}"+"".join(f"{r[i][2]:6d} {r[i][3]:6d} {r[i][4]/max(1,r[i][5]):7.1f} {r[i][4]/max(1,r[i][6]):6.2f}" for r in R.values()))
