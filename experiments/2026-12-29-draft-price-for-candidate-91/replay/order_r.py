import sys; sys.argv=['evict2.py','1','0.2']
S_=open('/tmp/draft-price-replay/two/budget/evict2.py').read().split("if __name__=='__main__':")[0]; exec(compile(S_,'evict2.py','exec'))
def run(k,z,h=None):
    r=go((k,z)); return r
if __name__=='__main__':
    J=[(k,z) for k in ('fit','0.2','0.2+hold') for z in range(3)]
    with get_context('fork').Pool(9) as p: R=dict(zip(J,p.map(go,J,chunksize=1)))
    np.save('/tmp/draft-price-replay/out-l/order.npy',np.array([R[j] for j in J],object),allow_pickle=True)
    for k,z in J[:6]:
        x=R[k,z]; ok=(x[:,9]==8)&(x[:,10]==8)&(x[:,11]==0); i=np.where(ok)[0]; cut=np.split(i,np.where(np.diff(i)>1)[0]+1)
        print(k,z,"groups",len(cut),"| reads by ten steps:",[[int(x[g[a:a+10],2].mean()) for a in range(0,len(g),10)] for g in cut if len(g)])
