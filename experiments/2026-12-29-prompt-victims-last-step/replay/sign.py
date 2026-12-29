"""How long is the match of a request's last tokens earlier in its text, at the end of the prompt and some tokens into the answer? And how much of the answer
stands in the prompt: the share of answer tokens that end a run of 16 tokens found there."""
import sys, json
from steps import records
import numpy as np
run=sys.argv[1]; gs=json.load(open(run+"/client.json"))["groups"]
spans=[(min(q["t0"] for q in g["requests"]),max(q["last"] for q in g["requests"])+.05) for g in gs]
print(run, "keys of a request:", sorted(gs[0]["requests"][0]))
def match(x,n):
    "longest run of tokens before position n that also ends at an earlier place"
    x=x[:n]; best=0; ends=np.flatnonzero(x[:-1]==x[-1])
    for e in ends[::-1]:
        k=1
        while k<=e and x[e-k]==x[n-1-k]: k+=1
        best=max(best,k)
    return best
at=0; done={}
for r in records(run+"/steps.pkl"):
    if r[0]!="source": continue
    while at<len(spans) and r[1]>spans[at][1]: at+=1
    if at==len(spans): break
    if r[1]<spans[at][0]: continue
    for s,x in zip(r[2],r[5]):
        x=np.asarray(x); key=(at,int(s),tuple(x[:40].tolist()),len(x) and int(x[min(len(x)-1,60)]))
        d=done.setdefault(key,dict(first=len(x),x=x))
        if len(x)>=len(d["x"]): d["x"]=x
rows={}
for (a,s,*_),d in done.items():
    x,p=d["x"],d["first"]; g=gs[a]["name"]; 
    t=[match(x,min(len(x),p+k)) for k in (0,1,2,4,8,16,32)]
    pr=x[:p]; w=16; have={tuple(pr[i:i+w].tolist()) for i in range(len(pr)-w+1)}
    ans=x[p:]; cop=sum(tuple(x[i-w+1:i+1].tolist()) in have for i in range(p+w-1,len(x)))/max(1,len(ans)-w+1)
    rows.setdefault(g,[]).append((p,len(ans),t,cop,x[max(0,p-4):p].tolist()))
print(f"{'group':12s} prompt+first answer | match of the last tokens after 0,1,2,4,8,16,32 more | share copied | the prompt's last tokens")
for g,v in rows.items():
    for p,n,t,c,tail in v[:12]: print(f"{g:12s} {p:6d} {n:5d} | {t} | {100*c:4.0f}% | {tail}")
