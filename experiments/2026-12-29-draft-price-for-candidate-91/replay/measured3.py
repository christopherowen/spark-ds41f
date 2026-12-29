"""A row's price by the rows already in the step: 0.2 up to row K, P beyond, and 0.7 of that past the 32nd as today. Step time bent, as the builds of 29 December show it. Same calls as measured.py."""
S3_=open('/tmp/draft-price-replay/two/budget/measured2.py').read(); a_='exec(compile("if __name__==\'__main__\':"+S_[1]'; assert S3_.count(a_)==1
exec(compile(S3_.split(a_)[0],'measured2.py','exec'))
import os
def bent(w,live,miss): return 52.8+1.09*miss+.00078*miss*miss
def line(w,live,miss): return max(52.8+1.18*miss,7.5+1.444*miss)   # single steps recorded in the engine: 58.4 + 1.44 an expert asked on demand + 0.77 one read ahead, 75 of those a step
BM.STEP={'bent':bent,'line':line}[os.environ.get('PACE','line')]
class Wide(Rule):
    def __init__(s,K,p,hold,past=.7): super().__init__(.2,hold); s.K,s.p,s.past=K,p/.2,past
    def f(s,r): return np.where(r>s.K,s.p,1.)*np.where(r>32,s.past,1.)
    def cost5(s,n,v): k=np.arange(1,len(v)+1); return 1+s.a*n+np.concatenate([[0],np.cumsum(s.a*s.f(n+k))])
    def last(s,rows,price): s.mm=float(s.f(np.array(rows))); return price
for h in (0,1):
    t='+hold' if h else ''
    for K in (12,16,20,24):
        for p in (.25,.3,.35,.4,.5): ARMS[f'wide {K} {p}{t}']=lambda K=K,p=p,h=h:Wide(K,p,h)
exec(compile("if __name__=='__main__':"+S_[1],'main','exec'))
