"""names_time.py DUMP [FREE] [WRONG]   Copied text: which missing experts to read ahead, and when. A simulation on the copying steps that namesdump.py wrote.

Time: a layer takes (47.4 + 7.6 rows) / 40 + 1.12 ms for each expert it still misses (the fit of 28 December). The drive needs READ ms an expert. While a layer runs the drive
reads what it misses and guesses for the next layer; what is left for named experts is FREE ms a step (measured: 32 ms with code, 25 with prose, without names), spread over the layers
by how much time each has beside its own misses. A named expert that is there when its layer comes saves its 1.12 ms, one that is half there the half. One that is not used costs
WRONG ms: the drive has it in hand when the next layer asks. With 1.34 today's rule gives what the engine measured (4.6 ms a step with code, `exp/2026-12-29-gap-to-the-candidate`).
Rules: what a name's chance is learned from (all names, or those without a slot), which name goes first (the nearest layer, or the likeliest), how many may wait, and the least chance
(a + b n: with n waiting already)."""
import pickle,sys
import numpy as np
L=40; READ=1.417; HIT=1.12; RIGHT=np.array([.6,.75,.85,.9,.95,.97]); FREE=float(sys.argv[2]) if len(sys.argv)>2 else 32.; WRONG=float(sys.argv[3]) if len(sys.argv)>3 else 1.34
D=pickle.load(open(sys.argv[1],"rb"))
def sim(rule):
    learn_,order,room,(a0,b0)=rule; near=order=="nearest"; used=wasted=asked_=missing=0.; last=None
    for st in D:
        if last is None or st["group"]!=last["group"]:
            asked=np.full((L,6),4.); right=RIGHT*asked*(1 if learn_=="all" else .5); ahead={}; queue={}
        elif st["i"]!=last["i"]+1: ahead={}; queue={}
        i=st["i"]; lay=st["layers"]; T0=(47.4+7.6*st["rows"])/L
        beside={l:max(0.,T0-.3*g["gone"].sum()) for l,g in lay.items()}; scale=FREE/max(1e-9,sum(beside.values()))
        pool=[]
        for s in (0,1):
            for l,g in lay.items():
                nm,cl,gone=g["names",s]; p=(right[l]/asked[l])[cl]
                pool+=[(s*L+l,q,e) for e,q in zip(nm[gone].tolist(),p[gone].tolist()) if q>=a0]
        pool.sort(key=(lambda c:(c[0],-c[1])) if near else (lambda c:(-c[1],c[0])))
        for l in range(L):
            g=lay.get(l)
            if g is not None:
                gone=set(g["used"][g["gone"]].tolist()); need=set(g["used"].tolist())
                for k in [k for k in queue if k[0]==l and queue[k][1]<=i]:  # its time has come: the rest is read in the ordinary way, or not at all
                    left,_,_=queue.pop(k); got=1-left/READ
                    if k[1] in gone: used+=got; missing+=left/READ; gone.discard(k[1])
                    else: wasted+=got
                for k in [k for k in ahead if k[0]==l]:
                    if k[1] in gone: used+=1; gone.discard(k[1]); ahead.pop(k)
                    elif ahead[k]<=i: wasted+=k[1] not in need; ahead.pop(k)
                missing+=len(gone)
                nm,cl,away=g["names",0]; h=np.isin(nm,g["used"])
                if learn_!="all": nm,cl,h=nm[away],cl[away],h[away]
                if len(nm): asked[l]*=.98; right[l]*=.98; np.add.at(asked[l],cl,1.); np.add.at(right[l],cl,h)
            keep=[]; j=0
            for j,(where,q,e) in enumerate(pool):  # ask for more
                if len(queue)>=room or not near and q<a0+b0*len(queue): keep.append((where,q,e)); keep+=pool[j+1:]; break
                s,m=divmod(where,L)
                if where<=l+(0 if near else 1) or (m,e) in ahead or (m,e) in queue: continue
                if where>=l+L or q<a0+b0*len(queue): keep.append((where,q,e)); continue
                queue[m,e]=[READ,i+s,q]; asked_+=1
            pool=keep; free=scale*beside.get(l,0.)
            while free>0 and queue:
                k=min(queue,key=lambda k:(queue[k][1],k[0],-queue[k][2]) if near else (queue[k][0]==READ,-queue[k][2]))
                t=min(free,queue[k][0]); queue[k][0]-=t; free-=t
                if queue[k][0]<=1e-9: ahead[k]=queue.pop(k)[1]
        last=st
    n=len(D); return used/n,wasted/n,asked_/n,missing/n,(WRONG*wasted-HIT*used)/n
R=[("all","nearest",16,(.5,0)),("missing","nearest",16,(.5,0)),("all","nearest",4,(.5,0)),("missing","nearest",4,(.5,0)),("all","likeliest",16,(.5,0)),("missing","likeliest",16,(.5,0)),("all","likeliest",4,(.5,0)),("missing","likeliest",4,(.5,0)),
   ("missing","likeliest",4,(.35,0)),("missing","likeliest",4,(.65,0)),("missing","likeliest",8,(.2,.1)),("missing","likeliest",8,(.35,.1)),("all","likeliest",8,(.35,.1)),("missing","likeliest",8,(.5,.1)),("missing","likeliest",8,(.35,.2)),("missing","nearest",8,(.35,.1))]
print(sys.argv[1],len(D),"copying steps, free",FREE,"ms a step, a wrong read costs",WRONG,"ms")
print(f"{'learned from':13s}{'first':11s}{'wait':>5s} {'least':>11s}   used  unused  asked  still missing   ms a step")
for r in R:
    u,w,a,m,t=sim(r); print(f"{r[0]:13s}{r[1]:11s}{r[2]:5d} {r[3][0]:5.2f}+{r[3][1]:.2f}n {u:6.1f} {w:7.1f} {a:6.1f} {m:14.1f} {t:+11.1f}",flush=True)
