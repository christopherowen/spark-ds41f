import pickle,numpy as np,subprocess,sys
g=np.random.default_rng(0); L,R=40,6; S='/tmp/know-steps.pkl'
with open(S,'wb') as f:
    for k in range(40):
        kind=("plain","short","whole","short")[k%4]; t=float(k)
        routes=[g.integers(0,384,(R,6)).astype(np.int16) for _ in range(L)]
        tok=np.arange(R)*3; true=np.append(tok[1:],7); true[3]=99  # drafts 1..3 right, 4 wrong, 5 after a wrong one
        nxt=np.where(true==np.append(tok[1:],0),-.1,-4).astype(np.float32)
        fin=dict(token=true.astype(np.int32),first=np.zeros(R,np.float32)-.1,second=np.zeros(R,np.float32)-3,next=nxt)
        def run(first,layers,final): return dict(first=first,names=np.stack([routes[first+1+d] for d in range(layers)]),weights=np.full((layers,R,6),1/6,np.float16),guess=None,score=None,held=np.packbits(g.random((L,384))<.6,axis=1),coming=[],ms_experts=np.full(layers+(final is not None),.3),ms_next=np.full(layers,.4),ms_extra=1.,final=final)
        s=dict(t=t,kind=kind,rows=R,seats=np.array([0]),ends=np.array([R]),requests={"a":0},prompt=False,live=1,layers=[[i,t+i*.002,0.,0.,3,1] for i in range(L)],routes=routes,missing=[np.array([1,2,3],np.int16)]*L,drive=[dict(total_bytes_read=k*2**30)]*2,today=(np.zeros((L,R,8),np.int16),np.zeros((L,R,8),np.float16)),runs=[])
        if kind=="whole": s["runs"]=[run(k//4%4*8,39-k//4%4*8,fin)]; s["final"]=fin; s["tokens"]=tok
        if kind=="short": s["runs"]=[run(0,8,None)]
        pickle.dump(s,f)
r=subprocess.run([sys.executable,sys.argv[1],S],capture_output=True,text=True); print(r.stderr[-1500:]); print("\n".join(l[:330] for l in r.stdout.splitlines() if "to the end" in l or "==" in l))
