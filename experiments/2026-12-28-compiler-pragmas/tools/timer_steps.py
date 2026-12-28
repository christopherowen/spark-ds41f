"""How finely CUDA events read one launch (or eight) of a small kernel, after nothing and after a 64 MiB write."""
import torch, collections
flush=torch.empty(64<<20,dtype=torch.uint8,device="cuda")
def t(f,cold):
    if cold: flush.zero_()
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    a.record(); f(); b.record(); b.synchronize(); return a.elapsed_time(b)*1e3
for n in (1<<8,1<<12,1<<14,1<<16,1<<17,1<<18,3<<17,1<<19,1<<20):
    x=torch.ones(n,device="cuda")
    for cold in (False,True):
        for reps in (1,8):
            s=[t(lambda:[x.add_(1) for _ in range(reps)],cold) for _ in range(200)][20:]
            c=collections.Counter(round(v,1) for v in s)
            print(n,"cold" if cold else "warm",reps,"mean %.2f"%(sum(s)/len(s)),c.most_common(7))
