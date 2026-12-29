import sys,time
from share import *
P,Z=int(sys.argv[1]),int(sys.argv[2])
if len(sys.argv)>3:
    t=time.time();
    for g in G: a=drive(ref(),texts(g[0],0,g[1]),g[1],slots=5380,w=W_,seed=0)['all']; b=drive(flat(.2,0,.7)(),texts(g[0],0,g[1]),g[1],slots=5380,w=W_,seed=0)['all']; print(g,round(a,4),round(b,4),round(time.time()-t,1),flush=True)
    sys.exit()
A={'ref':ref}
for d in (.7,1.):
    for a,b in ((.2,0),(.1,.1),(.06,.1),(.1,.3),(.15,.1),(.2,.1)): A[f'{a}+{b} wrong, x{d}']=flat(a,b,d)
table(A,G,Z,P)
