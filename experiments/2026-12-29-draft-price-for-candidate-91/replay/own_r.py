"""the replay's same-step evictions by the step's own rows"""
import sys; sys.argv=['evict2.py','1','fit','0.2']
S_=open('/tmp/draft-price-replay/two/budget/evict2.py').read().split("if __name__=='__main__':")[0]; exec(compile(S_,'evict2.py','exec'))
if __name__=='__main__':
    J=[(k,z) for k in ('fit','0.2') for z in range(3)]
    with get_context('fork').Pool(6) as p: R=dict(zip(J,p.map(go,J,chunksize=1)))
    for k in ('fit','0.2'):
        x=np.concatenate([R[k,z] for z in range(3)]); x=x[(x[:,9]==8)&(x[:,10]==8)&(x[:,11]==0)]
        print(k,"rows steps | reads evicted-before short same short%")
        for lo,hi in ((1,15),(16,19),(20,23),(24,27),(28,32)):
            y=x[(x[:,0]>=lo)&(x[:,0]<=hi)]
            if len(y): m=y.mean(0); print(f"  {lo}-{hi} {len(y)} rows {m[0]:.1f} reads {m[2]:.0f} before {m[3]:.1f} short {m[4]:.1f} same {m[5]:.1f} ({100*m[5]/m[2]:.1f}%) short {m[6]:.1f}")
        y=x[x[:,0]>=24]; print("  single:",[(int(a),int(b),int(c)) for a,b,c in y[:40][:,[0,2,5]]])
    for k in ('fit','0.2'):
        x=np.concatenate([R[k,z] for z in range(3)]); x=x[(x[:,9]==8)&(x[:,11]==0)]; print("replay",k,"by the reads of the step")
        for lo,hi in ((0,200),(200,300),(300,400),(400,500),(500,600),(600,2000)):
            y=x[(x[:,2]>=lo)&(x[:,2]<hi)]
            if len(y): m=y.mean(0); print(f"  {lo}-{hi}: {len(y)} steps, rows {m[0]:.1f}, same step {m[5]:.1f} short {m[6]:.1f}")
    # which questions make steps of many reads
