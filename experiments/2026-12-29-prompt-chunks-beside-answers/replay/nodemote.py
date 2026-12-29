"""nodemote.py RUN SIZES: as lastpart.py, with and without the rule that puts what a layer reads beyond its share on probation (`_demote_excess_wave_slots`). Simulation."""
import sys
exec(open("lastpart.py").read().split('if __name__=="__main__":')[0])
old=LP.demote
def demote(s,l,w,prior,final,tk,keepmax,wave,t):
    if not (s.first and getattr(s,"nodem",False)): return old(s,l,w,prior,final,tk,keepmax,wave,t)
    if final and tk.any() and s.nodem!="bare":
        w=w[s.ol[w]==l]; c=w[tk[s.oe[w]]]; s.lc[c]=t; e=s.oe[c]; s.es[l,e]=np.maximum(s.es[l,e],f32(1)); s.score[c]=np.maximum(f32(1),s.es[l,e])
LP.demote=demote
if __name__=="__main__":
    D_=mix.load(sys.argv[1]); after.DATA=D_; BASE=LP(5600,count="spans",chunk=1,norm=12)
    for k,v in {**NEW,**H,"prule":needl}.items(): setattr(BASE,k,v)
    run(BASE,D_[:14],True); print(sys.argv[1],flush=True)
    new=dict(prule=rule,mode="each",twenty=False)
    R=[("before",dict(new,ahead=60.)),("8 rows",dict(new,ahead=8.)),("60 rows, no probation",dict(new,ahead=60.,nodem=True)),("8 rows, no probation",dict(new,ahead=8.,nodem=True)),("8 rows, none, no tail",dict(new,ahead=8.,nodem="bare"))]
    SZ=[int(x) for x in sys.argv[2].split(",")]; GS=(14,15,16)
    J=[(n,a,c,G) for c in SZ for n,a in R for G in GS]; ref={}
    with mp.get_context("fork").Pool(3) as w:
        X=[]
        for r in w.imap(job,J):
            X.append(r)
            if len(X)%len(GS): continue
            i=len(X)-len(GS); n,_,c,_=J[i]; x=X[i:]; f=lambda k: np.mean([y[k] for y in x]); pr=f(1)+f(2); v=(pr,f(4),f(5))
            if n=="before": ref=v
            print(f"{x[0][0]:6d} rows {n if n!='before' else '60 rows (now)':24s} prompt {pr:5.0f} ({f(1):4.0f}+{f(2):4.0f}) held 0-19 {f(3):3.0f} | 100 tokens {v[1]:5.0f}, answer {v[2]:5.0f}, a step "+" ".join(f"{np.mean([y[7][k] for y in x]):4.1f}" for k in range(4))+
              " | prompt %+5.1f%%, 100 tokens %+5.1f%%, answer %+5.1f%%, both %+5.1f%%"%(100*(pr/ref[0]-1),100*(v[1]/ref[1]-1),100*(v[2]/ref[2]-1),100*((pr+v[2])/(ref[0]+ref[2])-1)),flush=True)
