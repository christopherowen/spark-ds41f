"""All groups of a recording in their order: from which rows of a prompt the share of its experts comes that its answer keeps. All rows (the code), the last N of each request, or both halved.
First step / each later step. Simulation."""
import sys, multiprocessing as mp
exec(open("ahead.py").read().split("import why_core")[0]); import why_core
src=open("why_core.py").read().replace("dm+=p.prompt_layer(l,u)","dm+=p.prompt_layer(l,u,ids)"); exec(compile(src,"why_core","exec"),why_core.__dict__); after.one=why_core.one
def A1(s,l,c,ow,prio,cur): return np.where(cur, prio + 2e3, np.where(s.score[c] >= 1.0, prio + 1e3, prio))
def rule(s,l,c,ow,prio,cur):
    if not s.first: return A1(s,l,c,ow,prio,cur)
    o=np.maximum(ow,0); e=np.maximum(s.oe[c],0); P=1-np.exp(-s.rate[o,e]*s.rowsof[o]); n=s.need[o,e]; sc=s.score[c]
    return np.where((ow==l)&(n>0),5e3,np.where(ow>l,1-(1-P)*np.exp(-.002*sc),1-(1-n)*np.exp(-(s.kp if s.rowsof[0]>=s.long else .002)*sc))*100+s.lc[c]*1e-9)
def part(ids,a,b): return np.bincount(ids[a:b][ids[a:b]>=0],minlength=E)/(b-a)
def mean(s,ids,rows):
    spans=mix.even(rows,min(rows,s.q)); whole=np.mean([part(ids,a,b) for a,b in spans],0)
    if not s.last or rows<=s.last*len(spans): return whole
    end=np.mean([part(ids,max(a,b-s.last),b) for a,b in spans],0); return np.maximum(s.w*end+(1-s.w)*whole,1e-9*whole)  # above 0: its own layer still holds it
EP.share=mean; EP.kp=.002; EP.long=0; EP.last=0; EP.w=1.
H=dict(t=.75,lo=1/6,least=2,reset=True,halve=8192,cap=4096)
def job(j):
    n,attr=j; p=EP(5600,count="spans",chunk=1,norm=12)
    for k,v in {**NEW,**H,"prule":rule,**attr}.items(): setattr(p,k,v)
    return n,run(p,after.DATA,True)
if __name__=="__main__":
    after.DATA=mix.load(sys.argv[1]); print(sys.argv[1]); print(" "*27+"".join(f"{k:>13s}" for k,_ in G))
    J=[("60 rows",dict(ahead=60.)),("8 rows",dict(ahead=8.))]+[(f"8 rows, the last {n}"+(", half" if w<1 else ""),dict(ahead=8.,last=n,w=w)) for n,w in ((128,1.),(256,1.),(512,1.),(128,.5),(512,.5))]
    with mp.get_context("fork").Pool(4) as w:
        for n,res in w.imap(job,J):
            out="".join(f"{sum(x[3] for x in q)/len(q):7.0f}/{sum(x[4] for x in q)/sum(x[5] for x in q):5.1f}" for k,g in G for q in [[x for i,x in enumerate(res) if g(i,x)]])
            print(f"{n:27s}{out} | first {sum(x[3] for x in res)} steps {sum(x[4] for x in res)} sum {sum(x[3]+x[4] for x in res)}",flush=True)
