"""beside_chunks.py RUN ROWS: a prompt of ROWS tokens beside one and four running answers, put together from recorded rows: the experts missing in the prompt and in
the answers' steps, by the size of its chunks and by how many layers run between two pauses. One step of the answers in each pause. Simulation."""
import sys
argv=sys.argv[:]; src=open("beside4.py").read().split("def job(j):")[0]; exec(src)
SLOTS=5306  # 5,869, of which 563 have lent their memory while a long prompt runs
def allrows(l):
    x=[]
    for g in D_:
        for st in g["steps"]:
            y=st["ids"].get(l)
            if y is None or y.ndim==1: continue
            y=y.astype(np.int32); x.append(y[y[:,0]>=0])
    return np.concatenate(x)
def prompt_layer(p,l,ids,rows):
    p.first=True; p.need=p.kept_need; p.rowsof=rows; p.sp=[(0,len(ids))]
    m=p.prompt_layer(l,np.unique(ids),ids); g0=p.gain[l].copy(); p.spans=[(max(0,len(ids)-256),len(ids))]; p.pairs(l,ids); p.gain[l]=g0; p.spans=None; p.first=False
    return m
def job(j):
    size,every,ga=j; p=copy.deepcopy(BASE); p.first=False; A_=D_[ga]; q=A_["n"]; a=A_["steps"]; p.pp2=None; p.lg={}; p.gain[:]=1
    p.mode="each"; p.keep=.8; p.prule=keepl; p.ahead=8.
    step(p,a[0],q,None,0,len(parts(a[0],2,q)[0])>32); k=1
    for _ in range(20): step(p,a[k],q,None,0,False); k+=1
    alone=0
    for _ in range(10): alone+=step(p,a[k],q,None,0,False); k+=1
    pm=[]; dm=[]; at=0; last=0; tail=128
    def answer():
        nonlocal k
        if k>=len(a)-1: k=21
        dm.append(step(p,a[k],q,None,0,False)); k+=1
    while at<TOTAL:
        rows=min(size,TOTAL-at); end=at+rows==TOTAL; p.kept_need=np.zeros((L,E)); ro=np.array([rows]*20+[tail]*20,float); m=0
        for l in range(40 if end else 20):
            x=np.take(ALL[l],np.arange(at,at+(rows if l<20 else tail))+7919*ga,axis=0,mode="wrap"); y=prompt_layer(p,l,x,ro)
            if l<20: m+=y
            else: last+=y
            if (l+1)%every==0 and l<19 or l==19: answer()
        pm.append(m); at+=rows
    after=[step(p,a[k+i] if k+i<len(a) else a[21+i],q,None,0,False) for i in range(10)]
    return pm,last,dm,alone/10,sum(after)/10
if __name__=="__main__":
    D_=mix.load(argv[1]); after.DATA=D_; TOTAL=int(argv[2]); ALL=[allrows(l) for l in range(L)]; print(argv[1],"rows recorded a layer",len(ALL[3]),"experts used by 8,192 / 32,768 rows", [len(np.unique(ALL[3][:n])) for n in (8192,32768)],flush=True)
    BASE=BP(SLOTS,count="spans",chunk=1,norm=12)
    for k_,v in {**NEW,**H,"prule":needl}.items(): setattr(BASE,k_,v)
    run(BASE,D_[:14],True); BASE.kept_need=np.zeros((L,E))
    C=[(8192,3),(16384,3),(16384,2),(32768,3),(32768,2),(32768,1)]; G=[("one prose answer",(23,24)),("one code answer",(21,22)),("four prose",(14,15)),("four code",(16,17))]
    G=[(n,[i for i,g in enumerate(D_) if f(g)][-2:]) for n,f in (("one prose answer",lambda g:g["name"]=="one-prose"),("one code answer",lambda g:g["name"]=="one-code"),("four prose",lambda g:g["name"]=="four-prose"),("four code",lambda g:g["name"]=="four-code"))]
    G=[(n,x) for n,x in G if x]; print(G, sorted({(g["name"],g["n"]) for g in D_}),flush=True)
    J=[(s,e,g) for s,e in C for _,x in G for g in x]
    with mp.get_context("fork").Pool(3) as w: X=dict(zip(J,w.imap(job,J)))
    for s,e in C:
        for n,x in G:
            r=[X[(s,e,g)] for g in x]; f=lambda h: np.mean([h(y) for y in r])
            print(f"{s:6d} rows, pause every {e} | {n:17s} | prompt: {len(r[0][0]):2d} chunks, first {f(lambda y:y[0][0]):5.0f}, each later {f(lambda y:np.mean(y[0][1:])):5.0f}, layers 20-39 {f(lambda y:y[1]):5.0f}, all {f(lambda y:sum(y[0])+y[1]):6.0f}"
                  f" | answers: {len(r[0][2]):3d} steps beside it miss {f(lambda y:np.mean(y[2])):4.0f} each, before {f(lambda y:y[3]):4.0f}, the ten after {f(lambda y:y[4]):4.0f}",flush=True)
