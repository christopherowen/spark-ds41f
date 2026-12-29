"""Price of a draft measured while serving, against 0.2 and the former fit: one, two, four and eight requests of prose or code, and two copies.
measured.py PROCS SEEDS OUT GROUPS ARMS... ; a step's time is that of dgx3's boots on 29 December: 52.8 ms + 1.18 a missing expert, from about 117 on 20 ms + 1.46 (the drive sets the pace)."""
import sys,os
T_=open('/tmp/draft-price-replay/two/budget/share.py').read(); mark='import types\nBM='; assert T_.count(mark)==1
EX='''r_("cut=use*P.m(b)*(P.a+P.b)","cut=P.direct(n,v) if hasattr(P,'direct') and not P.now else use*P.m(b)*(P.a+P.b)")
r_("        cand=[]\\n        for j,q in enumerate(act):\\n            f,nd,acc,rt","        if hasattr(P,'direct') and not P.now: b=99 if n==1 else int((v>=cut).sum())\\n        cand=[]\\n        for j,q in enumerate(act):\\n            f,nd,acc,rt")
'''
EX+='''r_("while todo and free:","while todo and free and (GROUP is None or nth%GROUP or not act or new):")
r_("LOG.append((n,sum(q['x'].name=='copy' for q in act),","LOG.append((n,sum(q['x'].name=='code' for q in act),")
'''
exec(compile(T_.replace(mark,EX+mark),'share_m.py','exec'))
def pace(w,live,miss): return max(52.8+1.18*miss,20.+1.46*miss)
BM.STEP=pace; SLOTS=5609
def groups(kind,z,n):
    """Groups of n different answers, prose and code in turn, each group after the one before, as the boots ask them. The first group warms the slots."""
    if kind!='group': return texts(kind,z,n)
    o=BM.order(z); p=[x for x in o if x.name=='prose']; c=[x for x in o if x.name=='code']; m=max(1,len(p)//n) if n<8 else 2; out=p[-n:]
    for k in range(m):
        i=k*n if n<8 else k*(len(p)-n); out=out+c[i:i+n]+p[i:i+n]
    return out
class Rule(Share):
    """The former interface: victims = (share of the slots, held, rows from which a step is a prompt's)."""
    def __init__(s,a,hold): super().__init__(lambda _:(a,0.,.7)); s.victims=(.5,1 if hold else 0,32)
class Meas(Rule):
    """Pays if s x ms a token > phi x (experts an added row misses x ms an expert) and what a wrong row leaves behind. One estimate a number of requests."""
    def __init__(s,hold,phi=1.,keep=.98,lam='all',wait=30): super().__init__(.2,hold); s.phi,s.keep,s.wait=phi,keep,wait; s.st={}; s.cuts=[]; s.sl=[]
    def direct(s,n,v):
        z=s.st.get(n); k=np.arange(len(v)+1); use=np.max((n+np.concatenate([[0],np.cumsum(v)]))/(1+.2*(n+k))); old=min(1.,use*.2)
        if z is None or z['w']<s.wait: return old
        A_,b_=z['A'],z['b']; w=A_[0,0]; vr=A_[1,1]/w-(A_[0,1]/w)**2
        if vr>.25: z['slope']=float(np.clip((b_[1]/w-A_[0,1]/w*b_[0]/w)/vr,3.,40.))
        if z.get('slope') is None: return old
        B_,c_=z['B'],z['c']; vm=B_[1,1]/w-(B_[0,1]/w)**2; ms=float(np.clip((c_[1]/w-B_[0,1]/w*c_[0]/w)/vm,.8,2.)) if vm>1. else 1.3
        lam=z['ms']/z['tok']; mc=z['slope']*ms; cut=s.phi*mc/max(1.,lam-(1-s.phi)*mc); s.sl.append((n,z['slope'],ms,lam,cut,old)); return float(np.clip(cut,.05,.97))
    def ran(s,n,live,miss,dt,lost,tn):
        z=s.st.setdefault(n,dict(w=0.,A=np.zeros((2,2)),b=np.zeros(2),B=np.zeros((2,2)),c=np.zeros(2),ms=0.,tok=0.)); t=dt*1e3
        if z['tok'] and t>3*z['ms']/max(z['w'],1): return   # a pause, not a step
        x=np.array([1.,live]); y=np.array([1.,miss]); g=s.keep
        z['w']=g*z['w']+1; z['A']=g*z['A']+np.outer(x,x); z['b']=g*z['b']+x*miss; z['B']=g*z['B']+np.outer(y,y); z['c']=g*z['c']+y*t; z['ms']=g*z['ms']+t; z['tok']=g*z['tok']+tn
def fitted(hold):
    def f():
        x=row4.fit(.5,1 if hold else 0,32)(); x.rows=lambda *a:None; return x
    return f
class Cut(Rule):
    """A cutoff of the survival as it is, to see what any price could reach."""
    def __init__(s,c,hold): super().__init__(.2,hold); s.c=c
    def direct(s,n,v): return s.c
ARMS={}
for h in (0,1):
    t='+hold' if h else ''; ARMS['fit'+t]=fitted(h)
    for p in (.1,.15,.2,.25,.3,.4,.5): ARMS[f'{p}{t}']=lambda p=p,h=h:Rule(p,h)
    for c in (.1,.2,.3,.4,.5,.6,.7,.8,.9,.95): ARMS[f'cut {c}{t}']=lambda c=c,h=h:Cut(c,h)
    for f in (.6,.8,1.): ARMS[f'measured {f}{t}']=lambda f=f,h=h:Meas(h,f)
if __name__=='__main__':
    P,Z,O=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; G=[(g.rstrip('0123456789'),int(g[-1])) for g in sys.argv[4].split(',')]; K=sys.argv[5:] or list(ARMS); os.makedirs(O,exist_ok=True)
    def go(j):
        z,k,(kind,n)=j; f=f'{O}/{kind}{n}_{k}_{z}.npy'
        if os.path.exists(f): return
        BM.LOG=[]; BM.CH=.985; p=ARMS[k](); BM.GROUP=n if kind=='group' else None; o=drive(p,groups(kind,z,n),n,slots=SLOTS,w=W_,seed=z,free_from=n if kind=='group' else 0)
        np.save(f,np.array([(o['all'],o.get('prose',0),o.get('code',0))+(0,)*7]+[tuple(map(float,x)) for x in BM.LOG]))
        if getattr(p,'sl',None): np.save(f'{O}/slopes-{kind}{n}_{k}_{z}',np.array(p.sl))
    J=[(z,k,g) for z in range(Z) for k in K for g in G]
    with get_context('fork').Pool(P) as p:
        for i,_ in enumerate(p.imap_unordered(go,J,chunksize=1)):
            if i%10==9: print(i+1,'of',len(J),flush=True)
    print('done')
