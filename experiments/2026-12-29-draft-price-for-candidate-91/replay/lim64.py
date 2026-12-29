"""four copies: today and with the hold, once with the prompt's rule from 33 rows on (as the engine), once only from 65 rows on"""
import sys; sys.argv=['measured3.py']
S3_=open('/tmp/draft-price-replay/two/budget/measured3.py').read(); a_='exec(compile("if __name__==\'__main__\':"+S_[1]'; exec(compile(S3_.split(a_)[0],'measured3.py','exec'))
def arm(h,lim):
    def f(): x=Rule(.2,h); x.victims=(.5,1 if h else 0,lim); return x
    return f
def go(j):
    h,lim,n,z=j; BM.LOG=[]; BM.CH=.985; BM.GROUP=None; p=arm(h,lim)(); o=drive(p,texts('pure',z,n),n,slots=SLOTS,w=W_,seed=z,free_from=0); x=np.array([tuple(map(float,v)) for v in BM.LOG]); return o['all'],x[:,6].sum(),x[:,3].mean(),(x[:,3]>32).mean()
if __name__=='__main__':
    J=[(h,lim,n,z) for n in (2,4) for lim in (32,64) for h in (0,1) for z in range(3)]
    with get_context('fork').Pool(12) as p: R=dict(zip(J,p.map(go,J,chunksize=1)))
    for n in (2,4):
        for lim in (32,64):
            a,b=[np.array([R[h,lim,n,z] for z in range(3)]).mean(0) for h in (0,1)]
            print(f"{n} copies, prompt's rule above {lim} rows: tok/s {a[0]:.2f} -> with hold {b[0]:.2f} ({100*(b[0]/a[0]-1):+.1f}%), experts read {a[1]:.0f} -> {b[1]:.0f} ({100*(b[1]/a[1]-1):+.1f}%), rows a step {a[2]:.1f}, steps above 32 rows {a[3]:.2f}")
