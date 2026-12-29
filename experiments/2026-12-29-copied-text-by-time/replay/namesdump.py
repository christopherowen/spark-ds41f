"""namesdump.py RUN SLOTS OUT: what `names_time.py` needs, one entry a copying step. As names.py:   Which names of copied text are wrong: the recorded boot replayed, and in the groups with one copying request the engine's CopiedText
beside it. At each layer, by how often its kind of name was right so far: names whose expert is not in a slot, of those the ones that the step used, and
all missing experts of the layer. Nothing is read ahead in the replay, so a name counts as missing whenever the step would have had to wait or read for nothing."""
import sys, types, collections
from pathlib import Path
sys.modules["torch"]=types.ModuleType("torch"); exec(open("short3.py").read().rsplit('\nif __name__=="__main__":',1)[0])
from copied_text import CopiedText
from steps import records
import json
RUN=Path(sys.argv[1]); D_=mix.load(sys.argv[1]); after.DATA=D_
gs=json.load(open(RUN/"client.json"))["groups"]; spans=[(min(q["t0"] for q in g["requests"]),max(q["last"] for q in g["requests"])+.05) for g in gs]
plans=[[] for _ in gs]; at=0; v0=None  # for each step of each group: the note that came before it
note=None
for r in records(RUN/"steps.pkl"):
    while at<len(spans) and r[1]>spans[at][1]: at+=1; v0=None; note=None
    if at==len(spans): break
    if r[1]<spans[at][0]: continue
    if r[0]=="layer":
        v=r[2]
        if v0 is None or v<=v0: plans[at].append(note); note=None
        v0=v
    elif r[0]=="source" and len(r[2])==1: note=(int(r[3][0][0]),int(r[3][0][1]),len(r[5][0]),len(r[4][0]))
T=(.5,.6,.7,.8,.9,.95)
import pickle; dump=[]
src=open("short3.py").read(); i=src.index("def group("); g_=src[i:src.index("def job(")]; o="p.first=i==0\n"; assert g_.count(o)==1
hook=None; exec(g_.replace(o,o+"        if hook: hook(i,st)\n").replace("if r>64:","if r>32:"))
p=TP(int(sys.argv[2]),count="spans",chunk=1,norm=12)
new_=dict(prule=rule,mode="each",ahead=60.) if "rule" in globals() else {}
for k,v in {**NEW,**H,**new_,"pairs_on":True}.items(): setattr(p,k,v)
p.start(); p.begin(D_[0]); p.pp2=None; long(p,110000)
print("kind group: steps, missing a step | right/wrong names a step that were missing, by the limit "+" ".join(map(str,T)))
for gi,g in enumerate(D_):
    if g["name"]!="copy1": group(p,g,False); continue
    text=CopiedText(L); ps=plans[gi]; steps=g["steps"]; assert len(ps)==len(steps),(len(ps),len(steps)); tab=np.zeros((2,4,len(T),2)); mi=np.zeros(4); n=[0]
    def hook(i,st):
        nt=ps[i]; rows=max((len(x[x[:,0]>=0]) for x in st["ids"].values() if x.ndim==2),default=0)
        text._requests=[("r",rows,0 if i==0 else nt[2]-1 if nt else None,i==0)]; text._copies=[]; text._named={}; t=text._texts.get("r")
        if nt and t is not None and nt[1]>0 and nt[0]>0 and rows>8: text._copies=[(t,nt[0]-1,rows)]
        live={l:st["ids"][l][st["ids"][l][:,0]>=0].astype(int) for l in range(L) if l in st["ids"] and st["ids"][l].ndim==2}
        if text._copies:
            n[0]+=1; after_=i+1<len(ps) and ps[i+1] and ps[i+1][2]==nt[2]+rows  # all drafts were right: the step after it copies what the names say
            entry=dict(group=gi,i=i,rows=rows,went_on=bool(after_),layers={}); dump.append(entry)
            for l,x in live.items():
                u_=np.unique(x); e_=dict(used=u_.astype(np.int16),gone=p.e2s[l,u_]<0)
                for s in (0,1): nm,c=text._names(l,s); e_["names",s]=(nm.astype(np.int16),c.astype(np.int8),p.e2s[l,nm]<0)
                entry["layers"][l]=e_
                used=np.unique(x); b=l//10; mi[b]+=(p.e2s[l,used]<0).sum()
                for s in (0,1) if after_ else (0,):
                    y=used if s==0 else steps[i+1]["ids"].get(l); names,c=text._names(l,s); chance=(text._right[l]/text._asked[l])[c]
                    if y is None or y.ndim!=(1 if s==0 else 2): continue
                    gone=p.e2s[l,names]<0; hit=np.isin(names,y)
                    for k,lim in enumerate(T): w=gone&(chance>=lim); tab[s,b,k]+=(w&hit).sum(),(w&~hit).sum()
                text.learn(l,x)
        for l,x in live.items(): text.keep(l,x)
    group(p,g,False); hook=None; n=n[0]
    print(f"group {gi}: {n} copying steps, missing {mi.sum()/n:.0f} a step, by ten layers {' '.join(f'{x/n:.0f}' for x in mi)}")
    for s,w in ((0,"this step"),(1,"the next step")):
        for b in range(4): print(f"  {w:14s} layers {b*10:2d}-{b*10+9:2d}: "+"  ".join(f"{a/n:5.1f}/{c/n:4.1f}" for a,c in tab[s,b]))
        print(f"  {w:14s} all           : "+"  ".join(f"{a/n:5.1f}/{c/n:4.1f}" for a,c in tab[s].sum(0)),flush=True)
pickle.dump(dump,open(sys.argv[3],"wb"))
