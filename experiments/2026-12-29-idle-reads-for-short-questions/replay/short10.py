"""With pair counts (the target on two Sparks): the bonus is added to the count times its pair weight, and the hold (three quarters of the prompts, at least 1/6) stays.
One rule for the first step of a short question and for the steps after it: what is added to an expert's count when a victim is chosen.
Two Sparks simulated (argument 5: the slots; 10,240 are two Sparks', 5,640 one Spark's), the experts of rejected drafts kept. Missing experts of the first steps and of the later ones by number of
requests, with the groups as recorded, shuffled, and all prose before all code (then the first code questions are a kind of text that no count has seen).
even: after so many later steps they have used up what the first step won ("never" if they win too, "loses" if nothing is won).

rules: share t c r    at least c uses for an expert that a share t of the recent prompt steps used
       prompt w r     plus w times the chance that a prompt of 20 rows uses it, by its rate in the rows of the recent prompts
       pmax w r       the larger of the count and that
       past w r h     plus w times its share of all steps so far (each step weighs one in h)
       both w v r h   prompt and past
       in-...         the same bonus added to the count before the pair weight
       coming k       plus 32 k times the share of the recent prompt steps that used it, over the mean steps between the last eight prompts, or since the last one if more
       comingP k      the same with the chance of `prompt` in place of the share
r: times r/rows in steps of more than r rows, 0: always whole
A rule "pause a b n" reads before every group, as an idle engine does after a second: experts whose chance (as above) is at least a, the likeliest first and at
most n a layer, never in place of one whose chance is at least b. "pause a b n m c": at most c reads in all, the likeliest first (0: all). "... f": a prompt of fewer than f rows weighs less in the rate, by its rows.
Two Sparks read nothing in idle times today ("none"); one Spark does before the groups of four, which came after a pause of more than a second. m 1: the mean of that chance and
the share of the recent prompt steps; m 2: that share alone. m 3: the root of their product; m 4: the smaller one. "pause" alone: today's idle reads (half of the prompt steps, a quarter, 16) before every group."""
exec(open("short3.py").read().rsplit('\nif __name__=="__main__":',1)[0])
import random
import first as first_; Q_floor=first_.Q.floor_gain_
class RP(TP):
    gaps=(); since=0; full=1
    def end(s,g):
        for l,x in g["steps"][0]["ids"].items():
            if l<40 and x.ndim>1: s.rate[l]+=(np.bincount(x[x>=0].astype(int),minlength=E)/len(x)-s.rate[l])/8*min(1,len(x)/s.full)
    form=("none",)
    def start(s): super().start(); s.past=np.zeros((L,E)); s.np_=np.zeros(L)
    def floor_gain_(s,l):
        f=s.form; n=s.spans[-1][1]; e=np.maximum(s.es[l],0).astype(float); k=f[0]; s.pre=k.startswith('in-'); k=k.removeprefix('in-')
        if s.pairs_on: Q_floor(s,l)
        if k=="none": return
        pw=s.gain[l].astype(float) if s.pairs_on else 1.
        rate=1/max(1,np.mean(s.gaps[-8:]),s.since) if len(s.gaps)>1 else 0.
        sh=lambda r: min(1.,r/max(1,n)) if r else 1.
        P=lambda: 1-np.exp(-20*s.rate[l]); Q=lambda h: s.past[l]/max(1e-9,1-(1-1/h)**s.np_[l])
        if k=="share": v=np.where(s.shares(l)>=f[1],np.maximum(e,f[2]*sh(f[3])),e)
        elif k=="prompt": v=e+f[1]*sh(f[2])*P()
        elif k=="pmax": v=np.maximum(e,f[1]*sh(f[2])*P())
        elif k=="past": v=e+f[1]*sh(f[2])*Q(f[3])
        elif k=="both": v=e+sh(f[3])*(f[1]*P()+f[2]*Q(f[4]))
        elif k=="coming": v=e+32*f[1]*rate*s.shares(l)
        elif k=="comingP": v=e+32*f[1]*rate*P()
        s.gain[l]=(pw*(1+(v-e)/(e+.05)) if s.pre else pw+(v-e)/(e+.05)).astype(f32)
        if k in("past","both"): h=f[-1]; used=np.zeros(E); used[s.cur_u]=1; s.past[l]+=(used-s.past[l])/h; s.np_[l]+=1
src=open("short3.py").read(); a=src.index("def group("); b=src.index("def job("); g=src[a:b]
o="            p.pairs(l,ids); p.floor_gain_(l)"; assert g.count(o)==1
g=g.replace(o,"            p.cur_u=u; p.pairs(l,ids); p.floor_gain_(l)"); c="        for l in sorted(st[\"ids\"]):\n"; assert g.count(c)==1
TH=32 if int(sys.argv[5])<7000 else 64; assert g.count('if r>64:')==1; g=g.replace('if r>64:','if r>TH:')
exec(g.replace(c,"        if i==0: p.gaps=list(p.gaps)+[p.since]; p.since=0\n        else: p.since+=1\n"+c))
def reads(p,a,b,n,mean=0,cap=0):
    P=1-np.exp(-20*p.rate)
    if mean: Q=np.stack([p.shares(l) for l in range(L)]); P=np.sqrt(P*Q) if mean==3 else np.minimum(P,Q) if mean==4 else P*(1-mean/2)+Q*mean/2
    kept=np.zeros(p.S,bool); want=[]; t=0
    for l in range(L):
        sl=p.e2s[l]; k=(sl>=0)&(P[l]>=b); kept[sl[k]]=True
        c=np.flatnonzero((sl<0)&(P[l]>=a)); c=c[np.argsort(-P[l][c],kind="stable")][:n]
        if len(c): want.append((l,c))
    if cap:  # a short pause: only the likeliest, over all layers, as many as the drive reads until the question comes
        x=sorted(((-P[l][e],l,e) for l,c in want for e in c))[:cap]; want=[(l,np.array([e for _,k,e in x if k==l],int)) for l in range(L)]
    for l,c in want:
        c=c[:max(0,p.S-int(kept.sum()))]
        if not len(c):
            if cap: continue
            break
        p.gain[:]=1; p.place(l,np.sort(c),np.flatnonzero(kept),prefill=False,init=True); ch=p.e2s[l,c]; p.lc[ch]=p.tick; kept[ch]=True; t+=len(c)
    return t
def job(j):
    rule_,order=j; pause=rule_[rule_.index("pause"):] if "pause" in rule_ else None; rule_=rule_[:rule_.index("pause")] if pause else rule_; rule_=rule_ or ("none",); nr=[]; p=RP(int(sys.argv[5]),count="spans",chunk=1,norm=12)
    for k,v in {**NEW,**H,**new_,"form":rule_,"pairs_on":True,"full":pause[6] if pause and len(pause)>6 else 1}.items(): setattr(p,k,v)
    p.start(); p.begin(D_[0]); p.pp2=None; long(p,110000); out=[]
    for i in order:
        g=D_[i]
        if pause and len(pause)>1: nr.append(reads(p,*pause[1:6]))
        elif pause or p.S<7000 and g["n"]==4 and not g["name"].startswith("copy"): nr.append(p.idle())
        out.append((g["name"],g["n"])+tuple(group(p,g,False)))
    return out,np.mean(nr)
new_=dict(prule=rule,mode="each",ahead=60.)
K=("one","four","eight","text","copy")
def kind(n,c): return "copy" if n.startswith("copy") else "text" if n.startswith("ask") else "one" if c==1 else "four" if c==4 else "eight"
if __name__=="__main__":
    D_=mix.load(sys.argv[1]); after.DATA=D_; R=eval(open(sys.argv[2]).read()); n=len(D_); some=[i for i in range(4,n) if D_[i]["name"]!="ask4"]
    def mixed(seed): x=some[:]; random.Random(seed).shuffle(x); return [0,1,2,3]+x
    pro=[i for i in some if "prose" in D_[i]["name"]]; cod=[i for i in some if "code" in D_[i]["name"]]
    O={"recorded":list(range(n)),"shuffled 1":mixed(1),"shuffled 2":mixed(2),"prose, then code":[0,1,2,3]+pro+cod}
    J=[(r,O[o]) for o in O if o in sys.argv[4].split(",") for r in R]; O={o:O[o] for o in sys.argv[4].split(",")}; print(sys.argv[1],{k:sum(kind(g["name"],g["n"])==k for g in D_[4:]) for k in K},flush=True)
    with mp.get_context("fork").Pool(int(sys.argv[3])) as w:
        for (r,_),o,x in zip(J,[o for o in O for _ in R],w.imap(job,J)):
            x,nr=x; x=x[4:]; S={k:[y for y in x if kind(y[0],y[1])==k] for k in K}
            if o=="prose, then code": S["first 3 code"]=[y for y in x if y[0]=="one-code"][:3]
            v={k:(np.mean([y[2] for y in q]),sum(y[3] for y in q)/sum(y[4] for y in q)) for k,q in S.items() if q}; tot=sum(y[2]+y[3] for y in x)
            if r==R[0]: ref=(v,tot)
            def cell(k,a,b):
                A,B=ref[0][k]; e="" if r==R[0] else " even loses" if a>=A and b>=B else " even never" if a<=A and b<=B else f" even {(A-a)/(b-B):.0f}"
                return f"{k} {a:.0f}/{b:.1f} ({100*(a/A-1):+.1f}/{100*(b/B-1):+.1f}%{e})"
            print(f"{o:17s} {' '.join(map(str,r)):34s} "+"  ".join(cell(k,a,b) for k,(a,b) in v.items())+f" | both {100*(tot/ref[1]-1):+.1f}% | {nr:.0f} idle reads a pause",flush=True)
