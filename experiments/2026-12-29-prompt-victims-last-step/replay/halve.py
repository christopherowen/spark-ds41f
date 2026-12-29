"""How long the pair counts remember: halving after H rows. Missing experts by group (pauses with idle reads), first step / later step."""
import sys
from multiprocessing import get_context
import numpy as np
import after, mix
from after import I, run
from first import NEW
def job(j):
    name,new,attr=j
    p=I(5640,**(dict(count="spans",chunk=1,norm=12) if new else {}))
    for k,v in {**(NEW if new else {}),**attr}.items(): setattr(p,k,v)
    return name,run(p,after.DATA,new)
G=[("warm",lambda i,r:i<4),("prose<",lambda i,r:3<i<12 and "prose" in r[0]),("code<",lambda i,r:3<i<12 and "code" in r[0]),("4prose<",lambda i,r:i==12),("4code<",lambda i,r:i==13),("ask",lambda i,r:13<i<17),("copy1",lambda i,r:16<i<20),("copy4",lambda i,r:i==20),("4prose>",lambda i,r:i==21),("4code>",lambda i,r:i==22),("prose>",lambda i,r:22<i<31 and "prose" in r[0]),("code>",lambda i,r:22<i<31 and "code" in r[0]),("8",lambda i,r:i==31),("ask4",lambda i,r:i==32)]
def show(n,res):
    out=""
    for k,f in G:
        x=[r for i,r in enumerate(res) if f(i,r)]; out+=f"{sum(r[3] for r in x)/len(x):6.0f}/{sum(r[4] for r in x)/max(1,sum(r[5] for r in x)):5.1f}"
    print(f"{n:26s}{out} | first {sum(r[3] for r in res)} steps {sum(r[4] for r in res)} sum {sum(r[3]+r[4] for r in res)}",flush=True)
if __name__=="__main__":
    after.DATA=mix.load(sys.argv[1]); print(" "*26+"".join(f"{k:>12s}" for k,_ in G))
    H=lambda k,**m:dict(t=.75,lo=1/k,least=2,reset=True,**m)
    J=eval(open(sys.argv[2]).read(),dict(H=H))
    with get_context("fork").Pool(11) as w:
        for n,r in w.imap(job,J): show(n,r)
