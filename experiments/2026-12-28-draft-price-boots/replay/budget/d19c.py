"""Second grid: a step's time without the jump between the two fits at 24 rows; the chance of a copied draft as today (0.985) or 0.998; the price from the misses."""
import sys,os
from share import *
P,Z,O=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
os.makedirs(O,exist_ok=True); BM.STEP=bridge
C=(('text',8),('pure',2),('pure',4),('pure',8),('mix',2),('mix',4),('mix',8)); T=(('text',1),('text',2),('text',4))
A={'0.2_0.0_0.7':(flat(.2,0.,.7),.985,C+T),'0.2_0.0_1.0':(flat(.2,0.,1.),.985,C),'0.1_0.3_0.7':(flat(.1,.3,.7),.985,C),
   'sure_0.2_1.0':(flat(.2,0.,1.),.998,C),'sure_0.35_1.0':(flat(.35,0.,1.),.998,C),
   'sure_miss0.4':(lambda:Miss(.4),.998,C+T),'sure_miss0.7':(lambda:Miss(.7),.998,C+T)}
J=[(z,k,g) for z in range(Z) for k in A for g in A[k][2]]
def go(j):
    z,k,(kind,n)=j; f=f'{O}/{kind}{n}_{k}_{z}.npy'
    if os.path.exists(f): return
    BM.LOG=[]; BM.CH=A[k][1]; o=drive(A[k][0](),texts(kind,z,n),n,slots=5380,w=W_,seed=z)['all']
    np.save(f,np.array([(o,)+(0,)*9]+[tuple(map(float,x)) for x in BM.LOG]))
if __name__=='__main__':
    with get_context('fork').Pool(P) as p:
        for i,_ in enumerate(p.imap_unordered(go,J,chunksize=1)):
            if i%20==19: print(i+1,'of',len(J),flush=True)
    print('done')
