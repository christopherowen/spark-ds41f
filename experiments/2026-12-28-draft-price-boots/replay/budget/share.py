"""A draft price in two parts and the discount above 32 rows, chosen by the share of copied rows in the step before."""
import sys; sys.path.insert(0,'/tmp/draft-price-replay/two/budget')
import row4
src=row4.TXT
def r_(a,b):
    global src
    assert src.count(a)==1,(src.count(a),a); src=src.replace(a,b)
r_("t_=n+right; c_=P.cost3(","t_=n+right; c_=P.cost5(n,v) if hasattr(P,'cost5') else P.cost3(")
r_("cut=use*(P.a+P.b)/(1+use*P.b) if hasattr(P,'cost3') and not P.now else","cut=use*P.m(b)*(P.a+P.b)/(1+use*P.m(b)*P.b) if hasattr(P,'cost5') else use*(P.a+P.b)/(1+use*P.b) if hasattr(P,'cost3') and not P.now else")
r_("P.ran(n,live,miss,","P.rows(sum(1+vv for q,(vv,_) in zip(act,ka) if q['x'].name=='copy'),live,miss); LOG.append((n,sum(q['x'].name=='copy' for q in act),sum(1+vv for q,(vv,_) in zip(act,ka) if q['x'].name=='copy'),live,sum(vv-g_ for q,(vv,g_) in zip(act,ka) if q['x'].name=='copy'),bad.shape[1],miss,tn_(n,ka),new,ms)) if LOG is not None else P.rows(sum(1+vv for q,(vv,_) in zip(act,ka) if q['x'].name=='copy'),live,miss); P.ran(n,live,miss,")
r_("ms=(w[0]+w[1]*live+w[2]*miss) if live<=24 else 16.5+3.60*next(","ms=STEP(w,live,miss) if STEP else (w[0]+w[1]*live+w[2]*miss) if live<=24 else 16.5+3.60*next(")
def bridge(w,live,miss):
    """No jump between the two fits: from the one up to 24 rows to the one of 40 and more in a straight line."""
    one=w[0]+w[1]*live+w[2]*miss
    if live<=24: return one
    two=16.5+3.60*(live if live<=32 else next(g for g in (40,48,56,64,72,80,96,112,128,144) if g>=live))+1.386*miss
    return one+(two-one)*min(1.,(live-24)/16)
import types
BM=types.ModuleType('sharemodel'); BM.__file__='x'; import poolrow
BM.__dict__.update({k:getattr(poolrow,k) for k in ('new_past','step_v','prompt_row','step_a','step_w','PICK')}); BM.LOG=None; BM.STEP=None; BM.tn_=lambda n,ka:n+sum(x[1] for x in ka)
exec(compile(src,'sharemodel','exec'),BM.__dict__)
import numpy as np
from multiprocessing import get_context
drive,texts=BM.drive,BM.texts
W_=row4.KW['w']
class Share(BM.Base):
    """by(share) -> price of a row, price of a wrong row, share of both above 32 rows."""
    keep_first_out=True
    def __init__(s,by): s.by=by; s.share=0.; s.victims=(.25,4,999)
    def price(s,n,now,copying=False,first=False):
        s.now=first; s.a,s.b,s.d=(.45,0.,1.) if first else s.by(s.share); s.n=n; return s.a
    def cost5(s,n,v):
        k=np.arange(1,len(v)+1); return 1+s.a*n+np.concatenate([[0],np.cumsum((s.a+s.b*(1-v))*np.where(n+k>32,s.d,1.))]) if n<=32 else 1/0
    def m(s,b): return s.mm
    def cost(s,rows,price): return 1+price*rows
    def last(s,rows,price): s.mm=s.d if rows>32 else 1.; return price
    def rows(s,copied,live,miss): s.share=copied/max(1,live); s.miss=.9*getattr(s,'miss',20.)+.1*miss/max(1,live)
class Ref:
    pass
def ref():
    x=row4.arm(.2,.25,4,999)(); x.rows=lambda *a:None; return x
class Miss(Share):
    """The price of a row from the experts that a row has missed lately: (2.9 ms + f x 1.28 ms x missing a row) over a step's 57.2 ms."""
    def __init__(s,f,d=1.): super().__init__(None); s.f,s.d_=f,d; s.miss=20.; s.by=lambda _: (.051+.0224*s.f*s.miss,0.,s.d_)
def flat(a,b,d): return lambda: Share(lambda s:(a,b,d))
G=(('text',1),('text',2),('text',4),('text',8),('pure',2),('pure',4),('pure',8),('mix',2),('mix',4),('mix',8))
def table(A,G,seeds,procs,ref_='ref',slots=5380):
    global go
    J=[(k,g,z) for k in A for g in G for z in range(seeds)]
    def go(j): k,(kind,n),z=j; o=drive(A[k](),texts(kind,z,n),n,slots=slots,w=W_,seed=z); return o['all']
    with get_context('fork').Pool(procs) as p: R=dict(zip(J,p.map(go,J,chunksize=1)))
    print('tok/s, % against '+ref_+': '+', '.join(f'{k} {n}' for k,n in G))
    for k in A:
        t=[]
        for g in G: q=np.array([R[k,g,z]/R[ref_,g,z] for z in range(seeds)]); t.append(f'{100*(q.mean()-1):+6.2f}±{100*q.std(ddof=1)/seeds**.5:.2f}')
        print(f'{k:28s}',' '.join(t),flush=True)
    return R
