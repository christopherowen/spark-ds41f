import glob,sys,re,collections,numpy as np
L=collections.defaultdict(list)
for f in glob.glob(sys.argv[1]+'/*.npy'):
    m=re.match(r'([a-z]+\d)_(.*)_(\d+)\.npy',f.split('/')[-1]); L[m[1],m[2]].append(np.load(f)[1:])
# n, copies, copied rows, live, copied wrong, all wrong, missing, tokens?, new, ms
for g in sys.argv[2:]:
    print(g)
    for (a,k),v in sorted(L.items()):
        if a!=g: continue
        x=np.concatenate(v); x=x[x[:,8]==0]; full=x[x[:,0]==int(g[-1])]
        for name,y in (('all seats',full),('of these with copies',full[full[:,1]>0])):
            if name!='all seats' and (g[:4]!='mix4' and g[:3]!='mix'): continue
            tok=y[:,3]-y[:,5]; h=collections.Counter(y[:,3].astype(int)).most_common(4)
            print('  %-13s %-20s %6d steps, copies %.1f, rows %5.1f (copied %5.1f) wrong %4.2f missing %5.0f = %4.1f a row; ms %5.0f; tokens %5.1f; tok/s %5.2f; rows seen %s'%(k,name,len(y),y[:,1].mean(),y[:,3].mean(),y[:,2].mean(),y[:,5].mean(),y[:,6].mean(),y[:,6].sum()/y[:,3].sum(),y[:,9].mean(),tok.mean(),1e3*tok.sum()/y[:,9].sum(),h))
