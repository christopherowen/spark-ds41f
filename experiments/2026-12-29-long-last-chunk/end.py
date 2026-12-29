"""What reading the experts of layers 20 to 39 ahead, while the last whole chunk of a prompt runs, can save in the short chunk after it.

Recorded: rows of prompts and answers with the experts of each layer. Layers 0 to 19 of a long prompt are put together from the recorded prompts (none has more than 3,622 rows), layers 20 to 39 are the recorded last
128 rows of each prompt. A layer holds HELD experts after the last whole chunk, the most used first. For a last chunk of r rows an expert of layers 0 to 19 is used again with 1 - exp(-rate r), rate from the rows of all
prompts; one of layers 20 to 39 in the last 128 rows by its rate in the answers. The best swaps by these estimates are made, and what they save is counted with the recorded rows of the prompt itself."""
import pickle, sys, numpy as np
E=384; R="/home/swank/replay-prompt-victims/runs/"; HELD=231; GB=17.5e6/12.6e9
D=pickle.load(open(R+sys.argv[1]+"/mix.pkl","rb"))
two=lambda s,l: s["ids"].get(l) is not None and s["ids"][l].ndim==2
rows=lambda s,l: (lambda x: x[x[:,0]>=0].astype(int))(s["ids"][l])
prompts=[i for i,g in enumerate(D) if all(two(g["steps"][0],l) for l in range(40)) and len(g["steps"][0]["ids"][0])>1000 and g["n"]==1]
counts=lambda x: np.bincount(x.ravel(),minlength=E)
answers=np.zeros((40,E)); arows=np.zeros(40)
for g in D:
    for s in g["steps"][1:]:
        for l in range(20,40):
            if two(s,l): x=rows(s,l); answers[l]+=counts(x); arows[l]+=len(x)
print(sys.argv[1],"prompts",[(i,D[i]["name"],len(D[i]["steps"][0]["ids"][0])) for i in prompts])
used=np.array([[len(np.unique(rows(D[i]["steps"][0],l))) for l in range(20,40)] for i in prompts])
print("layers 20-39, last 128 rows: experts used a layer",used.mean().round(1),"in all",used.sum(1))
rate_dec=answers/np.maximum(arows,1)[:,None]
hit={}
for G in prompts:
    top=np.argsort(-(1-np.exp(-128*rate_dec[20:40])).ravel(),kind="stable")
    real=np.zeros((20,E),bool)
    for l in range(20,40): real[l-20,np.unique(rows(D[G]["steps"][0],l))]=True
    r=real.ravel()[top]
    for k in (200,500,1000,1500,2000,3000): hit.setdefault(k,[]).append(r[:k].mean())
print("hit rate of the k experts of layers 20-39 most likely by the answers:",{k:round(float(np.mean(v)),3) for k,v in hit.items()})
print("  rows   used held+used not used | swaps  fewer reads (counted)  s of the drive | read ahead GB")
for r in (128,256,512,1000,2000,4000,8000,16000):
    out=[]
    for G in prompts:
        others=[i for i in prompts if i!=G]; pe=np.zeros((20,E)); he=np.zeros((20,E),bool); re=np.zeros((20,E),bool)
        for l in range(20):
            o=np.concatenate([rows(D[i]["steps"][0],l) for i in others]); own=rows(D[G]["steps"][0],l)
            rate=(counts(o)+counts(own))/(len(o)+len(own))      # the prompt so far is known
            pe[l]=1-np.exp(-rate*r); he[l,np.argsort(-rate,kind="stable")[:HELD]]=True
            rng=np.random.default_rng(l); src=np.concatenate([own,o])
            take=own[-r:] if r<=len(own) else src[rng.integers(0,len(src),r)]   # more rows than recorded: drawn from all
            re[l,np.unique(take)]=True
        rd=np.zeros((20,E),bool)
        for l in range(20,40): rd[l-20,np.unique(rows(D[G]["steps"][0],l))]=True
        pd=1-np.exp(-128*rate_dec[20:40]); a=np.argsort(np.where(he,pe,9).ravel(),kind="stable"); b=np.argsort(-pd.ravel(),kind="stable")
        n=int((pd.ravel()[b[:HELD*20]]-pe.ravel()[a[:HELD*20]]>0.05).sum())
        out.append((re.sum(),(he&re).sum(),(he&~re).sum(),n,rd.ravel()[b[:n]].sum()-re.ravel()[a[:n]].sum()))
    m=np.mean(out,0)
    print(f"{r:6d} {m[0]:6.0f} {m[1]:9.0f} {m[2]:9.0f} | {m[3]:5.0f} {m[4]:12.0f} {m[4]*GB:20.2f} {m[3]*17.5e-3:18.1f}")
