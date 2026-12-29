"""Two Sparks simulated (10,240 slots, no pair counts): the last chunk of a planned prompt and prompts of one chunk, by the rule for the layers that have run."""
import sys, copy, multiprocessing as mp
exec(open("lastchunk.py").read().rsplit('if __name__=="__main__":',1)[0])
class TP(CP):
    cur=0; kp=None
    def pairs(s,*a): pass
    def floor_gain_(s,*a): pass
def rule(s,l,c,ow,prio,cur):
    l=s.cur
    if not s.first: return A1(s,l,c,ow,prio,cur)
    o=np.maximum(ow,0); e=np.maximum(s.oe[c],0); P=1-np.exp(-s.rate[o,e]*s.rowsof[o]); sc=s.score[c]; n=s.need[o,e]
    return np.where((ow==l)&(n>0),5e3,np.where(ow>l,1-(1-P)*np.exp(-.002*sc),1-(1-n)*np.exp(-s.kp*sc))*100+s.lc[c]*1e-9)
def job(j):
    n,attr,chunks,size0,G=j; p=copy.deepcopy(BASE); p.first=False; p.hold=0.; p.more=False; p.last=np.zeros((L,E)); p.pp2=None; p.lg={}; p.gain[:]=1
    size=size0//chunks; m=np.zeros((chunks,L),int)
    for c in range(chunks):
        last=c==chunks-1; p.more=not last; p.size=size; p.need=np.zeros((L,E)); p.rowsof=np.array([size]*20+[128 if last else 1]*20,float)
        for a,v in (attr if last else PLAN).items(): setattr(p,a,v)
        for l in range(40 if last else 20): p.cur=l; m[c,l]=seg(p,l,longp(l,c*size,(c+1)*size),size)
    b=D_[G]["steps"]; r=np.array([step(p,b[q],1,None,0,False) for q in range(1,len(b))])
    return m[-1].sum(),r[:10].mean(),r[:40].mean(),r.mean()
if __name__=="__main__":
    D_=mix.load(sys.argv[1]); after.DATA=D_; BASE=TP(10240,count="spans",chunk=1,norm=12)
    for k,v in {**NEW,**H,"prule":needl}.items(): setattr(BASE,k,v)
    run(BASE,D_[:14],True); print(sys.argv[1],flush=True)
    R=[(f"{a} rows, uses {k}",dict(prule=rule,mode="each",twenty=False,ahead=float(a),kp=k)) for a,k in ((60,.002),(60,.006),(15,.002),(8,.002),(4,.002),(4,.012))]
    J=[(n,at,c,z,G) for c,z in ((1,3000),(1,12000),(3,13500)) for n,at in R for G in (14,15,16,17,18,19)]
    with mp.get_context("fork").Pool(5) as w: X=np.array(w.map(job,J,chunksize=1)).reshape(-1,2,3,4).mean(2)
    for i,x in enumerate(X):
        n,_,c,z,_=J[i*6]; print(f"{z:6d} rows, {c} chunks, {n:22s} last chunk {x[0][0]:5.0f} | question about the text: steps 1-10 {x[0][1]:5.1f}, 1-40 {x[0][2]:5.1f}, all {x[0][3]:5.1f} | copy: {x[1][1]:5.1f} {x[1][2]:5.1f} {x[1][3]:5.1f}",flush=True)
