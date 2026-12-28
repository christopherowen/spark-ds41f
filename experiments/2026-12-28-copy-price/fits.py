"""The fits of a row's price in a closed loop with four copying requests: which number of drafts do they settle at?
A step takes A + B*rows + C*reads seconds; each draft is right with chance P; the budget has the best tokens per second at the fit's price."""
import re, subprocess
import numpy as np
COMMITS=dict(today="46ee1b2cb28",b="4933f5d14d6",bp="5bf38fdb312",dp="8d3fd236415",dpl="8d3fd236415")
FILE="packages/spark_ds41/spark_ds41/spec_decode/adaptive_verification.py"
def load(kind):
    t=subprocess.run(["git","show",f"{COMMITS[kind]}:{FILE}"],capture_output=True,text=True,check=True).stdout; ns={"np":np}
    if kind=="dpl": t=t.replace("if 0.005 <= dt <= 1.5:","if 0.005 <= dt <= max(1.5, 0.1 * self._last_rows):")
    exec("from __future__ import annotations\n"+"\n".join(re.findall(r"^_ONLINE_COST\w* = .*$",t,re.M)),ns)
    c=re.search(r"^class OnlineStepCostModel:.*?(?=^\S)",t,re.M|re.S).group(0); exec("from __future__ import annotations\n"+c,ns); return ns["OnlineStepCostModel"]
def budget(price,n,P,most):
    k=np.arange(most+1); tok=n*(1+np.cumsum(np.r_[0,P**np.arange(1,most+1)])); return int(k[np.argmax(tok/(1+price*n*(1+k)))])
def loop(kind,limit=None,warm=0,steps=100,start=None):
    M=load(kind); m=M(prior_row_cost=0.38); t=0; reads=0; rng=np.random.default_rng(1); out=[]
    def step(rows,rd,dt,copying):
        nonlocal t,reads
        kw=dict(now_s=t,num_reqs=4,rows=rows,pure_decode=True)
        if kind[:2]=="dp": kw|=dict(reads=reads,lost=0.6)
        if kind[0]=="b": m.copying=copying
        m.observe(**kw); t+=dt; reads+=rd
    for i in range(warm):  # ordinary steps of four requests
        rows=int(rng.integers(5,16)); rd=int(OTHER(rows)+rng.normal(0,25)); step(rows,rd,A+B*rows+C*rd,False)
    for i in range(steps):
        if kind[0]=="b": m.copying=True
        pr=m.row_cost(4); k=budget(pr,4,.991,15); rows=4*(1+k); rd=int(READS(rows)+rng.normal(0,25)); dt=A+B*rows+C*rd
        out.append((pr,k,dt)); step(rows,rd,dt,True)
    return out
READS=lambda r: 235+15*r  # experts a copying step reads: from the group means of without-1 and with-1 of 2026-12-28-pair-counts-by-row
OTHER=lambda r: 30+24*r   # and another step of four requests: its mean of 290 at 11 rows, and the price of 0.38 that recorded steps gave
A,B,C=.06,.0076,.00114
print("time of a step at 41 and 64 rows:",[round(A+B*r+C*READS(r),2) for r in (41,64)])
for kind in ("today","b","bp","dp","dpl"):
    for warm in (0,60):
        o=loop(kind,warm=warm); print(f"{kind:6s} ordinary steps before {warm:3d}: price and drafts at step 1,5,10,20,40,99:",[(round(o[i][0],3),o[i][1]) for i in (0,4,9,19,39,99)])

print("then 40 ordinary steps after 60 ordinary and 60 copying ones: the price at step 1,5,10,20,39")
for kind in ("today","b","bp","dp","dpl"):
    M=load(kind); m=M(prior_row_cost=0.38); t=0; reads=0; rng=np.random.default_rng(1); pr=[]
    for i in range(160):
        cp=60<=i<120; rows=60+int(rng.integers(0,5)) if cp else int(rng.integers(5,16)); rd=int(READS(rows)+rng.normal(0,25)) if cp else int(OTHER(rows)+rng.normal(0,25))
        kw=dict(now_s=t,num_reqs=4,rows=rows,pure_decode=True)
        if kind[:2]=="dp": kw|=dict(reads=reads,lost=.6)
        if kind[0]=="b": m.copying=cp
        pr.append(m.row_cost(4)); m.observe(**kw); t+=A+B*rows+C*rd; reads+=rd
    print(f"{kind:6s} before {pr[59]:.3f}  copying {pr[119]:.3f}  after",[round(pr[120+i],3) for i in (0,4,9,19,39)])
