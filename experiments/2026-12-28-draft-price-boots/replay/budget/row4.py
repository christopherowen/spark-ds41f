"""The whole replay on the pool of the stack: pairs by row and request, a victim rule (window, hold) and a prompt limit for each arm."""
import sys; sys.path.insert(0,'/tmp/draft-price-replay/two/budget')
src=open('/tmp/draft-price-replay/two/budget/budgetmodel.py').read()
def r_(a,b):
    global src
    assert src.count(a)==1,a; src=src.replace(a,b)
r_('ms=w[0]+w[1]*live+w[2]*miss','ms=(w[0]+w[1]*live+w[2]*miss) if live<=24 else 16.5+3.60*next(g_ for g_ in (28,32,40,48,56,64,72,80,96,112,128,144) if g_>=live)+1.386*miss')
r_('PROT=24 ','PROT=32 ')
r_('COP=copies()',"COP=[np.array(v.tolist(),np.int64) if v.dtype==object else v.astype(np.int64) for v in np.load(B+'real4.npy',allow_pickle=True)]")
r_("s.r=COP[k%3][:,(0 if k<3 else 500):][:,:700]","s.r=COP[k%4][:,(0 if k<4 else 100):][:,:700]")
r_("pool=new_pool(slots); jr=np.zeros((L,E,4)); act=[]","pool=new_pool(slots); past=new_past(); ev_=np.zeros(2,np.int64); FRAC,HOLD,LIM=P.victims; hold_=np.full(L,1<<60); stat_=np.zeros(5); SEQ=[] if CAP is not None else None; jr=np.zeros((L,E,4)); act=[]")
r_("if x.i is not None:","past[:,free[0]]=-1; (pool[8].fill(1) if not act else None)\n            if x.i is not None:")
r_('if f"prompt_{x.i}" in d: step(pool,d[f"prompt_{x.i}"].astype(np.int64),jr)','if f"prompt_{x.i}" in d: rp=np.ascontiguousarray(d[f"prompt_{x.i}"].astype(np.int64)); (step_a(pool,past,rp,np.array([rp.shape[1]]),np.array([free[0]]),FRAC,hold_,stat_) if HOLD>=3 else step_v(pool,past,rp,np.array([rp.shape[1]]),np.array([free[0]]),FRAC,HOLD,ev_)); (SEQ.append((0,rp,np.array([rp.shape[1]]),np.array([free[0]]))) if SEQ is not None else None)')
r_("r=np.ascontiguousarray(np.concatenate([ok,bad],1)); pre=","r=np.ascontiguousarray(np.concatenate([y for x in rows for y in x],1)); ends_=np.cumsum([x[0].shape[1]+x[1].shape[1] for x in rows]).astype(np.int64); seats_=np.array([q['z'] for q in act],np.int64); pre=")
r_("miss=int(step(pool,r,jr).sum()) if live<=PROT else as_prompt(pool,r); (rollback(pool,r,jr,ok.shape[1]) if ROLL and live<=PROT else None)","(SEQ.append((0,r,ends_,seats_)) if SEQ is not None else None); miss=int(PICK(HOLD,live)(pool,past,r,ends_,seats_,FRAC,hold_,stat_)) if HOLD>=3 else int(step_v(pool,past,r,ends_,seats_,FRAC,HOLD,ev_)) if live<=LIM else int(prompt_row(pool,past,r,ends_,seats_))")
r_("t_=n+right; c_=P.cost(n+k,price) if hasattr(P,'cost') else","t_=n+right; c_=P.cost3(n+k,k-right) if hasattr(P,'cost3') and not P.now else P.cost(n+k,price) if hasattr(P,'cost') else")
r_("cut=use*price/(1+use*price) if P.wrong else use*last","cut=use*(P.a+P.b)/(1+use*P.b) if hasattr(P,'cost3') and not P.now else use*price/(1+use*price) if P.wrong else use*last")
src=src.replace('ROLL=False ','CAP=None; ROLL=False ',1)
r_('for l,ids in PRE.get(x.i,[]): prefill_layer(pool,l,ids)','for l,ids in PRE.get(x.i,[]): prefill_layer(pool,l,ids); hold_[l]=1<<60; (SEQ.append((1,l,ids)) if SEQ is not None else None)')
r_('return dict(all=f(tot),','return dict(seq=SEQ,stat=stat_,all=f(tot),')
TXT=src
import types; BM=types.ModuleType('budgetmodel'); BM.__file__='x'; sys.modules['budgetmodel']=BM
import pauses, poolrow; BM.__dict__.update({k:getattr(poolrow,k) for k in ('new_past','step_v','prompt_row','step_a','step_w','PICK')}); exec(compile(src,'budgetmodel','exec'),BM.__dict__)
from budgetmodel import *
from bend import Bend
exec(open('/tmp/draft-price-replay/two/budget/limit32.py').read().split('if __name__')[0].split('from bend import Bend')[1])
def arm(p,frac,hold,lim,knee=32,share=.7):
    def f(): a=Full(p,knee,share,first=.45); a.victims=(frac,hold,lim); return a
    return f
class Two(Full):
    """a for every row, b more for a row that turns out wrong: a right row's experts are read in this step or the next."""
    def __init__(s,a,b,first=.45): super().__init__(a,999,1.,first=first); s.a,s.b=a,b
    def cost3(s,rows,wrong): return 1+s.a*rows+s.b*wrong
def two(a,b,frac=.5,hold=1,lim=999):
    def f(): x=Two(a,b); x.victims=(frac,hold,lim); return x
    return f
class Fit(Now): pass
def fit(frac=.5,hold=0,lim=32):
    def f(): x=Now(); x.victims=(frac,hold,lim); return x
    return f
KW=dict(slots=5380,w=(57.2,2.9,1.28))
