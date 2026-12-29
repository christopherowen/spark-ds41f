import glob,sys,re,collections,numpy as np
R=collections.defaultdict(dict); L=collections.defaultdict(list)
for f in glob.glob(sys.argv[1]+'/*.npy'):
    m=re.match(r'([a-z]+\d)_(.*)_(\d+)\.npy',f.split('/')[-1]); x=np.load(f); R[m[2]][m[1],int(m[3])]=x[0,0]; L[m[1]].append((m[2],x[1:]))
G=['text1','text2','text4','text8','pure2','pure4','pure8','mix2','mix4','mix8']; ref=sys.argv[2] if len(sys.argv)>2 else '0.2_0.0_0.7'
print('%-14s'%'a_b_disc',*('%12s'%g for g in G))
for k in sorted(R):
    t=[]
    for g in G:
        q=[100*(R[k][g,z]/R[ref][g,z]-1) for z in range(9) if (g,z) in R[k] and (g,z) in R[ref]]
        t.append('%+6.2f±%.2f'%(np.mean(q),np.std(q,ddof=1)/len(q)**.5) if len(q)>1 else '-')
    print('%-14s'%k,*('%12s'%x for x in t))
