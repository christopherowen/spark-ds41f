import gzip,json,sys,statistics as st
from collections import defaultdict
sys.argv=['x']; exec(open('list_report.py').read().split('args = sys.argv')[0])
def run(paths,skip,A,B,names,f):
    c=defaultdict(list)
    for b,p in enumerate(paths):
        for r in json.load(gzip.open(p,'rt')):
            if r['measured'] and not(skip and r['position']==0) and r['name'] in names: c[b,r['name'],r['key'],r['arm']].append(f(r))
    d=defaultdict(list); bb=defaultdict(list)
    for (b,n,k,a),v in c.items():
        if a==A and (b,n,k,B) in c:
            x=st.mean(v)-st.mean(c[b,n,k,B]); d[n,k].append(x); bb[b].append(x)
    return spread([st.mean(v) for v in d.values()])+' | boots '+', '.join(f'{st.mean(v):+.3f}' for v in bb.values())
sp=lambda i,a,b:(lambda r:r['requests'][i][b]-r['requests'][i][a])
one=('short','medium','tools','think','long'); two=('turns','turns-later')
P=['runs/ab-3.json.gz','runs/ab-4.json.gz']
for skip in (False,True):
    print('skip-first' if skip else 'all passes')
    print(' 3-1 single ended ',run(P,skip,3,1,one,sp(0,'sent','ended')))
    print(' 3-1 single GB    ',run(P,skip,3,1,one,lambda r:r['disk_gb']))
    print(' 3-1 next first   ',run(P,skip,3,1,two,sp(1,'sent','first')))
    print(' 3-1 both answers ',run(P,skip,3,1,two,lambda r:sp(0,'sent','ended')(r)+sp(1,'sent','ended')(r)))
