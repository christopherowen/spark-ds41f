import numpy as np
rng=np.random.default_rng(0); mags=np.array([0,.5,1,1.5,2,3,4,6])
H=lambda p:float(-(p[p>0]*np.log2(p[p>0])).sum())
for spread in (0,.4,.8):
    s=np.exp(rng.normal(0,spread,(60000,1)))*2**rng.uniform(0,1,(60000,1)); w=rng.normal(0,1,(60000,32))*s; m=np.abs(w).max(1,keepdims=True)
    for rule,e in (("largest fits 6",np.ceil(np.log2(m/7))),("nearest",np.round(np.log2(m/6)))):
        i=np.abs((np.abs(w)/2**e)[...,None]-mags).argmin(-1); p=np.bincount(i.ravel(),minlength=8)/i.size
        # known block total: entropy given the block's own mean magnitude in 8 classes (a side channel of 3 bits a block)
        c=np.digitize(i.mean(1),np.quantile(i.mean(1),np.arange(1,8)/8)); h=np.mean([H(np.bincount(i[c==k].ravel(),minlength=8)/i[c==k].size) for k in range(8)])
        print(spread,rule,"bits",round(1+H(p),3),"with a class for each block",round(1+h+3/32,3),np.round(p,3))
