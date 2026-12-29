"""The price from the missing experts that only one row of a step uses: what the step would not have read without that row. Same calls as measured.py."""
import sys
S_=open('/tmp/draft-price-replay/two/budget/measured.py').read().split("if __name__=='__main__':"); H_=S_[0]
a_="exec(compile(T_.replace(mark,EX+mark)"; assert H_.count(a_)==1
H_=H_.replace(a_,"""EX+='''r_("P.ran(n,live,miss,","(P.alone(n,r,pre,ends_,ka) if hasattr(P,'alone') else None); P.ran(n,live,miss,")
'''
"""+a_)
exec(compile(H_,'measured.py','exec'))
import numba as nb
@nb.njit(cache=False)
def lone(r,pre):
    """By row: missing experts of the step that no other row uses."""
    L,R,K=r.shape; o=np.zeros(R); c=np.zeros(pre.shape[1],np.int64)
    for l in range(L):
        for i in range(R):
            for k in range(K): c[r[l,i,k]]+=1
        for i in range(R):
            for k in range(K):
                if c[r[l,i,k]]==1 and not pre[l,r[l,i,k]]: o[i]+=1
        for i in range(R):
            for k in range(K): c[r[l,i,k]]=0
    return o
class Lone(Rule):
    """Pays if s x ms a token > phi x (missing experts that only this row uses x ms an expert). which: all rows of a step, or the last of each request."""
    def __init__(s,hold,phi=1.,keep=.95,which='all',wait=8,back=0.):
        super().__init__(.2,hold); s.phi,s.keep,s.wait,s.which,s.back=phi,keep,wait,which,back; s.st={}; s.sl=[]
        s.B,s.c=np.zeros((2,2)),np.zeros(2)   # ms over missing experts: the machine's, whatever the number of requests
    def direct(s,n,v):
        z=s.st.get(n); k=np.arange(len(v)+1); use=np.max((n+np.concatenate([[0],np.cumsum(v)]))/(1+.2*(n+k))); old=min(1.,use*.2)
        if z is None or z['w']<s.wait: return old
        w=s.B[0,0]; vm=s.B[1,1]/w-(s.B[0,1]/w)**2; ms=float(np.clip((s.c[1]/w-s.B[0,1]/w*s.c[0]/w)/vm,.8,2.)) if vm>1. else 1.3
        lam=z['ms']/z['tok']; mc=s.phi*z['m']/z['w']*ms; cut=mc*(1+s.back)/(lam+s.back*mc); s.sl.append((n,z['m']/z['w'],ms,lam,cut,old)); return float(np.clip(cut,.05,.97))
    def alone(s,n,r,pre,ends,ka):
        u=lone(r,pre); z=s.st.setdefault(n,dict(w=0.,m=0.,ms=0.,tok=0.))
        s.u=u.mean() if s.which=='all' else u[ends-1].mean()
    def ran(s,n,live,miss,dt,lost,tn):
        z=s.st[n]; t=dt*1e3
        if z['tok'] and t>3*z['ms']/max(z['w'],1): return
        g=s.keep; y=np.array([1.,miss]); s.B=.98*s.B+np.outer(y,y); s.c=.98*s.c+y*t
        z['w']=g*z['w']+1; z['m']=g*z['m']+s.u; z['ms']=g*z['ms']+t; z['tok']=g*z['tok']+tn
for h in (0,1):
    t='+hold' if h else ''
    for f in (.8,1.,1.2): ARMS[f'lone {f}{t}']=lambda f=f,h=h:Lone(h,f)
    ARMS['lone last'+t]=lambda h=h:Lone(h,which='last')
    for b in (.3,.6): ARMS[f'lone back {b}{t}']=lambda b=b,h=h:Lone(h,back=b)
exec(compile("if __name__=='__main__':"+S_[1],'main','exec'))
