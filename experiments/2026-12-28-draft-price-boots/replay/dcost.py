import numpy as np
from data import *
n=load("natural.npz"); X=[];Y=[]
for i in range(len(n["names"])):
    ix=np.flatnonzero(n["ask"]==i)
    for a,b in zip(ix,ix[1:]):
        ms=1e3*(n["t"][b]-n["t"][a])
        if 10<ms<600 and n["n"][a] in (6,8) and n["n"][b] in (6,8): X.append([1,n["live"][a],n["missing"][a].sum(),(n["missing"][a]==0).sum(),n["n"][b]==8,n["n"][a]==8]); Y.append(ms)
X=np.array(X,float);Y=np.array(Y)
for _ in range(3):
    w=np.linalg.lstsq(X,Y,rcond=None)[0]; r=Y-X@w; k=abs(r)<4*r.std(); X,Y=X[k],Y[k]
w=np.linalg.lstsq(X,Y,rcond=None)[0]; r=Y-X@w; se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*r.var())
for nm,a,b in zip(("fixed","live row","missing","layer without","7 drafted at its end","8 rows laid out"),w,se): print(f"{nm:22s} {a:7.2f} +- {b:.2f} ms")
print(len(Y), X[:,4].sum())
