"""few_missing.py RUN: how many experts each layer of a prompt of one chunk misses, on one and on two Sparks, after the recorded answers, and what a layer would
gain that starts the experts it has before the missing ones are there. Simulation; the times are calculated from measured rates."""
import sys
argv=sys.argv[:]; exec(open("two2.py").read().split("def job(j):")[0].replace("import sys, copy","import sys, copy",1))
def longp2(l,rows): return longp(l,0,rows)
def times(n,rows,read,k,launch):
    "GPU time of a layer's experts: today (all wait for the first halves, then for the second) and in two parts. u: first kernels, d: second ones; ms"
    w=read*n; f=2/3*w; full=3+rows*k; u,d=.6*full,.4*full; share=n/330.
    today=max(max(f,.3)+u,w)+d
    early=(1-share)*full; t=max(early,f)+share*u; two=max(t,w)+share*d+launch
    return today,two
def job(j):
    S,rows,G,rounds=j; p=copy.deepcopy(BASES[S]); p.first=False; p.hold=0.; p.more=False; p.last=np.zeros((L,E)); p.pp2=None; p.lg={}; p.gain[:]=1; out=[]
    for r in range(rounds):  # the prompt after the answer to the one before
        p.size=rows; p.need=np.zeros((L,E)); p.rowsof=np.array([rows]*20+[128]*20,float); p.prule=needl; p.mode="each"; p.ahead=60.; m=np.zeros(L,int)
        for l in range(40): p.cur=l; m[l]=seg(p,l,longp(l,r*rows%6000,r*rows%6000+rows),rows)
        out.append(m); b=D_[G]["steps"]
        for q in range(1,min(len(b),100)): step(p,b[q],1,None,0,False)
    return np.array(out)
if __name__=="__main__":
    D_=mix.load(argv[1]); after.DATA=D_; BASES={}
    for S in (5306,5869,10240):
        b=(TP if S>9000 else CP)(S,count="spans",chunk=1,norm=12)
        for k,v in {**NEW,**H,"prule":needl}.items(): setattr(b,k,v)
        run(b,D_[:14],True); BASES[S]=b
    print(argv[1],flush=True)
    J=[(S,r,G,3) for S in (5869,10240) for r in (300,1000,2000,4000,8000,13000) for G in (15,17)]
    J=[(5306 if (S==5869 and r>=4096) else S,r,G,n) for S,r,G,n in J]
    with mp.get_context("fork").Pool(3) as w: X=dict(zip(J,w.imap(job,J)))
    for (S,r) in sorted({(j[0],j[1]) for j in J}):
        m=np.concatenate([X[j] for j in J if j[:2]==(S,r)])[:,:20]; two=S>9000; read=1.39*(.5 if two else 1)
        few=(m>=9)&(m<=96); g=[]
        for launch in (1.,3.):
            for lo in (4,9,24):
                t=np.array([[times(n,r,read,.00465*(.5 if two else 1),launch) if lo<=n<=96 else (0,0) for n in row] for row in m]); g.append((t[...,0]-t[...,1]).sum(1).mean())
        print(f"{'two Sparks' if two else 'one Spark '} {r:6d} rows | layers 0-19 that miss 1-8 {((m>0)&(m<9)).mean()*20:4.1f}, 9-96 {few.mean()*20:4.1f}, more {(m>96).mean()*20:4.1f}, mean {m.mean():4.0f} | ms saved a step, second launch 1 ms: from 4 {g[0]:5.0f}, 9 {g[1]:5.0f}, 24 {g[2]:5.0f}; 3 ms: {g[3]:5.0f} {g[4]:5.0f} {g[5]:5.0f}",flush=True)
