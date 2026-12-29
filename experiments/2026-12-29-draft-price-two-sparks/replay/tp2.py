"""The draft price on two Sparks: today's (config/cluster.json, tp2-direct) against a fixed price in one Spark's form. 10,240 slots less the drafter's, prompt's rule above 64 rows.
tp2.py PROCS SEEDS OUT GROUPS ARMS...   A step's time: A + G x experts used + M x experts missing (fitted on the boots of 2026-12-29-two-spark-window, see fit)."""
import sys,os
S_=open('/tmp/draft-price-replay/two/budget/measured.py').read(); a_="exec(compile(T_.replace(mark,EX+mark),'share_m.py','exec'))"; assert S_.count(a_)==1
S_=S_.replace(a_,'''EX+="""r_("b=99 if n==1 else int((v>=cut).sum())\\\\n","b,cut=(b if n==1 else P.budget(n,v),cut) if hasattr(P,'budget') else (99 if n==1 else int((v>=cut).sum()),cut)\\\\n")
r_("ms=STEP(w,live,miss) if STEP","ms=STEP(n,live,miss,r) if STEP")
"""
'''+a_).split("if __name__=='__main__'")
exec(compile(S_[0],'measured.py','exec'))
import numba as nb
SLOTS=int(os.environ.get('SLOTS',10240-240))   # the drafter's layers hold some
@nb.njit
def used(r):
    n=0
    for l in range(r.shape[0]):
        s=np.zeros(385,np.uint8)
        for a in range(r.shape[1]):
            for k in range(r.shape[2]): s[r[l,a,k]]=1
        n+=s[:384].sum()
    return n
PAR=[float(x) for x in os.environ.get('PAR','22,0.055,0.4,0.2').split(',')]; USED=[]
def step2(n,live,miss,r):
    D=used(r); USED.append((n,live,D,miss)); A,G,m1,m4=PAR; return A+G*D+(m1 if n==1 else m4 if n>=4 else (m1+m4)/2)*miss
BM.STEP=step2
def sloped(r,p,*b):
    r=np.asarray(r,float); out=np.zeros_like(r); last=0.
    for start,q in (*b,(1e9,0)): out=out+p*np.clip(r-last,0,start-last); last,p=start,q
    return out
class Today2(Rule):
    """_step_cost and _break_even_cutoff for two Sparks: 0.1 a row, 1.25 times that alone, more for two to seven requests, cheaper from 17 and from 33 rows, 0.3 of it in whole waves; the cutoff x 0.9, at most 0.25 with several."""
    def __init__(s,p=.1,one=1.25,cap=.25,save=.9,hold=False): super().__init__(p,hold); s.p,s.one,s.cap,s.save=p,one,cap,save; s.victims=(.5,1 if hold else 0,64); s.rate=None
    def step(s,rows,n,waves=True):
        if n==1: return 1+sloped(rows,s.p*s.one,(8,s.p))
        c=sloped(rows,1.,(16,.65),(32,.5)); pr=s.p*(1+.76/n) if n<8 else s.p
        if waves: w=np.ceil(np.asarray(rows)/n)*n; c=c+.3*(sloped(w,1.,(16,.65),(32,.5))-c)
        return 1+pr*c
    def util(s,n,v): k=np.arange(len(v)+1); u=(n+np.concatenate([[0],np.cumsum(v)]))/s.step(n+k,n); return u
    def budget(s,n,v): return int(np.argmax(s.util(n,v)))
    def direct(s,n,v):
        u=s.util(n,v); b=int(np.argmax(u)); use=u[b]
        if n==1: s.rate=use if s.rate is None else s.rate+.05*(use-s.rate); use=s.rate
        a,z=s.step(np.array([n+b-1,n+b]),n,False); c=use*(z-a)*s.save; return c if n==1 else min(c,s.cap)
class Flat2(Rule):
    """One Spark's form: p for every row, no discount below 65 rows."""
    def __init__(s,p,past=1.,hold=False): super().__init__(p,hold); s.victims=(.5,1 if hold else 0,64)
ARMS.clear(); ARMS['today']=Today2; ARMS['today, no cap']=lambda:Today2(cap=1.); ARMS['today+hold']=lambda:Today2(hold=True)
for c in (.05,.1,.15,.2,.3,.35,.4,.5): ARMS[f'today, cap {c}']=lambda c=c:Today2(cap=c)
for p in (.06,.08,.12,.15,.2): ARMS[f'today, {p}']=lambda p=p:Today2(p=p)
for p in (.03,.05,.06,.08,.1,.125,.15,.2,.25): ARMS[f'flat {p}']=lambda p=p:Flat2(p)
for c in (.1,.15,.2,.25,.3,.35,.4,.5,.6): ARMS[f'cut {c}']=lambda c=c:type('C',(Cut,),{})(c,0)
if __name__=='__main__' and len(sys.argv)>1 and sys.argv[1]=='fit':
    def go(j):
        kind,n,z=j; USED.clear(); BM.LOG=[]; BM.CH=.985; BM.GROUP=n; drive(Today2(),groups(kind,z,n),n,slots=SLOTS,w=W_,seed=z,free_from=n); lg=np.array([tuple(map(float,x)) for x in BM.LOG]); u=np.array(USED,float)[-len(lg):]; ok=lg[:,0]==n
        return np.c_[lg[ok][:,[0,1,3,6,7]],u[ok][:,2]]
    J=[('group',n,z) for n in (1,4,8) for z in range(3)]
    with get_context('fork').Pool(9) as p: R=dict(zip(J,p.map(go,J,chunksize=1)))
    np.save('/tmp/draft-price-replay/tp2-fit.npy',np.concatenate([np.c_[R[j],np.full(len(R[j]),j[2])] for j in J]))
    for n in (1,4,8):
        x=np.concatenate([R['group',n,z] for z in range(3)])
        for code in (0,n): y=x[x[:,1]==code]; print(n,'code' if code else 'prose',len(y),'steps: rows',y[:,2].mean().round(2),'misses',y[:,3].mean().round(1),'tokens a request',(y[:,4]/n).mean().round(2),'experts used',y[:,5].mean().round(0))
elif __name__=='__main__': exec(compile("if __name__=='__main__'"+S_[1],'main','exec'))
