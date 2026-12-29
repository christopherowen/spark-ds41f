"""A prompt of N rows in one step without a plan, put together from recorded prompts, then the recorded answer of one of them: what the prompt and the answer's steps miss, by rule."""
exec(open("lastchunk.py").read().rsplit('if __name__=="__main__":',1)[0])
def smooth(s,l,ids,rows): return (BP.share(s,ids,rows)*rows+s.k*s.rate[l])/(rows+s.k)
import types
_pl=EP.prompt_layer
def pl(s,l,ex,ids=None):
    s.cur=l; return _pl(s,l,ex,ids)
CP.prompt_layer=pl; CP.k=0.
CP.share=lambda s,ids,rows: smooth(s,s.cur,ids,rows)
def job(j):
    n,attr,size,G=j; p=copy.deepcopy(BASE); p.first=False; p.hold=0.; p.more=False; p.last=np.zeros((L,E)); p.pp2=None; p.lg={}; p.gain[:]=1
    m=np.zeros(L,int); p.need=np.zeros((L,E)); p.rowsof=np.array([size]*20+[128]*20,float)
    for k,v in attr.items(): setattr(p,k,v)
    for l in range(40): m[l]=seg(p,l,rowsfor(l,size,G),size)
    held=np.array([(p.ol==l).sum() for l in range(L)])
    res=np.zeros((L,E),bool); q=p.ol>=0; q&=p.ol<L; res[p.ol[q],p.oe[q]]=True
    b=D_[G]["steps"]; miss=np.zeros((L,E),int)
    for k in range(1,21):
        for l in range(L):
            x=parts(b[k],l,1)
            if x is not None: miss[l,np.unique(x[0])]+=1
    own=np.zeros((L,E))
    for l in range(L):
        x=rowsfor(l,size,G); own[l]=np.bincount(x[x>=0],minlength=E)/max(1,len(x))
    want=(miss>0)&~res; k=[(want[a:c]&(own[a:c]>=lo)&(own[a:c]<hi)).sum() for a,c in ((0,20),(20,40)) for lo,hi in ((.02,9),(1e-9,.02),(0,1e-9))]
    r=[step(p,b[k],1,None,0,False) for k in range(1,min(61,len(b)))]
    return m,held,[sum(r[:10])/10,sum(r[10:20])/10,sum(r[20:40])/20,sum(r[:20])]+k
def rowsfor(l,size,G):
    if l>=20: return parts(D_[G]['steps'][0],l,1)[0]
    own=parts(D_[G]["steps"][0],l,1)[0]; x=np.concatenate([own]+[parts(D_[g]["steps"][0],l,1)[0] for g in PR if g!=G and D_[g]["steps"][0]["ids"].get(l) is not None and D_[g]["steps"][0]["ids"][l].ndim>1])
    return x[:size][::-1].copy()
if __name__=="__main__":
    D_=mix.load(sys.argv[1]); after.DATA=D_; BASE=CP(5600,count="spans",chunk=1,norm=12)
    for k,v in {**NEW,**H,"prule":needl}.items(): setattr(BASE,k,v)
    run(BASE,D_[:14],True); print(sys.argv[1])
    new=dict(prule=keepl,mode="each",keep=.002,twenty=False)
    print([(i,g["name"],g["n"],len(g["steps"]),{l:parts(g["steps"][0],l,1)[0].shape[0] for l in (0,25) if parts(g["steps"][0],l,1)}) for i,g in enumerate(D_)][14:22])
    R=[("before",dict(prule=None,twenty=False))]+[(f"ahead {x}, {k}",dict(new,ahead=float(x),k=float(k))) for x,k in ((60,0),(30,0),(15,0),(8,0),(4,0),(8,128),(15,128),(30,128),(60,128),(15,512))]
    GS=[int(x) for x in sys.argv[2].split(",")]
    J=[(n,a,c,G) for c in (1500,4000,12000) for n,a in R for G in GS]
    with mp.get_context("fork").Pool(5) as w:
        X=list(w.imap(job,J))
    for i in range(0,len(J),len(GS)):
        n,_,c,_=J[i]; m=np.mean([x[0] for x in X[i:i+len(GS)]],0); h=np.mean([x[1] for x in X[i:i+len(GS)]],0); r=np.mean([x[2] for x in X[i:i+len(GS)]],0)
        print(f"{c:6d} rows {n:14s} prompt {m.sum():5.0f} (0-19 {m[:20].sum():5.0f}) | slots of 0-19 {h[:20].mean():4.0f}, 20-39 {h[20:].mean():4.0f} | steps 1-10 {r[0]:5.1f}, 11-20 {r[1]:5.1f}, 21-40 {r[2]:5.1f}, first 20 {r[3]:5.0f} | not held, used in the first 20: 0-19 "+"/".join(f"{x:.0f}" for x in r[4:7])+", 20-39 "+"/".join(f"{x:.0f}" for x in r[7:10])+f" | sum {m.sum()+r[3]:.0f}",flush=True)
