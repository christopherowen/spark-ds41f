"""As evictions_report.py counts in the engine: experts the next step reads, how many of them the step before evicted, how many of these had been used within the last pass over all layers,
how many this same step evicted before their layer ran (and how many of these had been used within the last pass). evict2.py KIND(1 code, 0 prose) ARM..."""
S3_=open('/tmp/draft-price-replay/two/budget/measured3.py').read(); a_='exec(compile("if __name__==\'__main__\':"+S_[1]'; exec(compile(S3_.split(a_)[0],'measured3.py','exec'))
import sys, numba as nb, poolrow
from poolrow import tick_step,weigh,count,victims2,install,MAXS
L,E,TOPK=poolrow.L,poolrow.E,poolrow.TOPK
SHORT=int(os.environ.get('SHORT',L))
@nb.njit
def step_rec(pool,past,routes,ends,seats,frac,hold,gone,recent,now,o):
    """step_v with notes. gone[l,e]=step in which it was evicted; recent[l,e]=used within the last SHORT ticks then."""
    e2s,esc,ol,oe,ss,lc,pr,cnt,gain,counts,uses,prev,misc=pool; out=0
    for l in range(L):
        tick=tick_step(pool,l); seen=np.zeros(E,np.uint8); prot=np.zeros(len(ol),np.uint8); miss=[np.int64(0) for _ in range(0)]
        for r in range(routes.shape[1]):
            for k in range(TOPK):
                e=routes[l,r,k]
                if e<0 or seen[e]: continue
                seen[e]=1; s=e2s[l,e]
                if s>=0: pr[s]=0; lc[s]=tick; esc[l,e]=min(MAXS,esc[l,e]+np.float32(1)); ss[s]=esc[l,e]; prot[s]=1
                else:
                    miss.append(np.int64(e))
                    if gone[l,e]==now-1: o[1]+=1; o[2]+=recent[l,e]
                    elif gone[l,e]==now: o[3]+=1; o[4]+=recent[l,e]
                    gone[l,e]=-9
        weigh(gain[l],counts[l],uses[l],misc[2+l],routes[l],ends); misc[2+l]=count(counts[l],uses[l],past[l],misc[2+l],routes[l],ends,seats)
        if len(miss):
            v=np.sort(victims2(pool,len(miss),l,prot,tick,frac,hold)); m=np.sort(np.array(miss))
            for k in range(len(v)):
                a,b=ol[v[k]],oe[v[k]]
                if a>=0: gone[a,b]=now; recent[a,b]=lc[v[k]]>0 and tick-lc[v[k]]<=SHORT; o[5]+=1; o[6]+=recent[a,b]
                install(pool,v[k],l,m[k],tick,False)
        out+=len(miss)
    o[0]=out; return out
def go(j):
    k,z=j; st=dict(now=10,gone=np.full((L,E),-9,np.int64),recent=np.zeros((L,E),np.int64)); rec=[]
    def sv(pool,past,routes,ends,seats,frac,hold,ev):
        st['now']+=1; o=np.zeros(7); m=step_rec(pool,past,routes,ends,seats,frac,hold,st['gone'],st['recent'],st['now'],o); rec.append((routes.shape[1],len(ends),*o)); return m
    BM.step_v=sv; BM.LOG=[]; BM.GROUP=8; drive(ARMS[k](),groups('group',z,8),8,slots=SLOTS,w=W_,seed=z,free_from=8)
    # the recorder sees decode steps and the first steps of new texts; LOG only the steps, so match by rows and misses
    lg=[(int(x[3]),int(x[6]),int(x[0]),int(x[1]),int(x[8])) for x in BM.LOG]; out=[]; i=0
    for x in rec:
        while i<len(lg) and lg[i][0]>32: i+=1
        if i<len(lg) and lg[i][0]==x[0] and lg[i][1]==int(x[2]): out.append((*x,*lg[i][2:])); i+=1
        else: out.append((*x,0,0,1))
    return np.array(out,float)
if __name__=='__main__':
    KIND=int(sys.argv[1]); K=sys.argv[2:]; J=[(k,z) for k in K for z in range(3)]
    with get_context('fork').Pool(6) as p: R=dict(zip(J,p.map(go,J,chunksize=1)))
    print(f"{L} layers, {SLOTS} slots, 'shortly' = {SHORT} ticks")
    for k in K:
        P=[]
        for z in range(3):
            x=R[k,z]; ok=(x[:,9]==8)&(x[:,10]==8*KIND)&(x[:,11]==0); i=np.where(ok[1:]&ok[:-1])[0]; P.append(np.c_[x[i,0],x[i+1]])
        x=np.concatenate(P); print(f"\n{k}: {len(x)} steps\nrows     steps | next step: rows reads | evicted by the step before, used shortly | evicted in the same step, used shortly | evicted a step, used shortly")
        for lo,hi in ((1,15),(16,19),(20,23),(24,27),(28,32),(1,64)):
            y=x[(x[:,0]>=lo)&(x[:,0]<=hi)]
            if len(y): m=y.mean(0); print(f"{lo:2d}-{hi:<4d} {len(y):5d} | {m[1]:5.1f} {m[3]:5.0f} | {m[4]:5.1f} ({100*m[4]/m[3]:.0f}%) {m[5]:5.1f} | {m[6]:5.1f} ({100*m[6]/m[3]:.1f}%) {m[7]:5.1f} | {m[8]:.0f} {m[9]:.1f}")
