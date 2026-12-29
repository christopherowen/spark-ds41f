"""Every arm alone, in every group, with a log of each step. Results go into one file a job, so a stopped run goes on."""
import sys,os
from share import *
P,Z,O=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
os.makedirs(O,exist_ok=True)
A={(a,b,.7):G for a,b in ((.2,0.),(.1,.1),(.06,.1),(.1,.3),(.15,.1))}
WIDE=(('text',8),('pure',4),('pure',8),('mix',4),('mix',8))
A.update({(a,b,1.):WIDE for a,b in ((.2,0.),(.1,.1),(.1,.3))})
J=[(z,k,g) for z in range(Z) for k in A for g in A[k]]
def go(j):
    z,k,(kind,n)=j; f=f'{O}/{kind}{n}_{k[0]}_{k[1]}_{k[2]}_{z}.npy'
    if os.path.exists(f): return
    BM.LOG=[]; o=drive(flat(*k)(),texts(kind,z,n),n,slots=5380,w=W_,seed=z)['all']
    np.save(f,np.array([(o,)+(0,)*9]+[tuple(map(float,x)) for x in BM.LOG]))
if __name__=='__main__':
    with get_context('fork').Pool(P) as p:
        for i,_ in enumerate(p.imap_unordered(go,J,chunksize=1)):
            if i%20==19: print(i+1,'of',len(J),flush=True)
    print('done')
