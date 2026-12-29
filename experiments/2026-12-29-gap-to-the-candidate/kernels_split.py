"""usage: kernels_split.py FOLDER   From kernels.tsv.gz (compact.py), kernels-layers.jsonl and kernels-probe.json: the GPU's time in a long prompt by part of the model, pass by pass.
Two parts share the kernel gemm_mxfp8, so its place decides: between the first expert kernel of a layer and moe_combine it belongs to the shared experts, right after gemm_mxfp8_grouped_cast
to the output projection (wo_b after wo_a), else to the attention's other projections. gemm_bf16 is counted with the router. Every moment counts once, for the kernel that started first."""
import gzip, json, collections, sys
d=sys.argv[1]
rows=[l.rstrip("\n").split("\t") for l in gzip.open(d+"/kernels.tsv.gz","rt")]
p=json.load(open(d+"/kernels-probe.json"))[0]; w=p["wall"]; end=w+p["seconds"]
K=sorted((float(r[1]),float(r[2])/1e6,r[-1]) for r in rows if r[0]=="kernel"); K=[k for k in K if w<=k[0]<end]
L=[json.loads(l) for l in open(d+"/kernels-layers.jsonl")]; starts=[];b=None
for t,l in L:
    if w<=t<=end and l<40:
        if b is None or (l<5 and b>14): starts.append(t)
        b=l
cuts=[(a,c) for a,c in zip(starts,starts[1:]+[end]) if c-a>1]
part=[None]*len(K); moe=False; after=0
for i,(s,d,n) in enumerate(K):
    if n.startswith("ws_gate_up") or n.startswith("moe_w"): moe=True
    if n.startswith("moe_combine"): part[i]=("experts","joining the results"); moe=False; continue
    if n.startswith(("ws_gate_up","moe_w")): part[i]=("experts","gate and up of the experts")
    elif n.startswith("moe_grouped"): part[i]=("experts","down of the experts")
    elif n.startswith("copy_valid"): part[i]=("experts","copy of result rows")
    elif n.startswith("moe_"): part[i]=("experts","router and dispatch")
    elif n.startswith("gemm_bf16"): part[i]=("experts","router and dispatch") if n.startswith("gemm_bf16_kernel") else ("rest","other")
    elif n.startswith("sparse_mla"): part[i]=("attention","attention itself"); after=1; continue
    elif n.startswith("gemm_mxfp8_grouped"): part[i]=("output projection","first half, by groups"); after=2; continue
    elif n.startswith(("gemm_mxfp8_kernel","activation")):
        if moe: part[i]=("experts","shared experts")
        elif after==2: part[i]=("output projection","second half"); after=0
        else: part[i]=("attention","query, key and value projections")
    elif n.startswith(("indexer","rope","cache_writer","compress","norm_forward","per_token","metadata")): part[i]=("attention","index, rotation, norms, cache")
    elif n.startswith("mhc"): part[i]=("residual streams (mHC)","mHC")
    elif n.startswith("engram"): part[i]=("Engram","Engram")
    else: part[i]=("rest","other")
T=collections.defaultdict(lambda:[0]*(len(cuts)+1)); S=collections.defaultdict(lambda:[0]*(len(cuts)+1)); C=collections.Counter(); reach=0; Tot=[0]*(len(cuts)+1)
for (s,d,n),q in zip(K,part):
    own=max(0,s+d-max(s,reach)); reach=max(reach,s+d); j=next((j for j,(a,c) in enumerate(cuts) if a<=s<c),len(cuts))
    T[q[0]][j]+=own; S[q][j]+=own; C[q]+=1; Tot[j]+=own
f=lambda v:" | ".join(f"{x:.2f}" for x in v)+f" | {sum(v):.2f} | {100*sum(v)/sum(Tot):.1f}%"
print("| part | "+" | ".join(f"pass {i+1}" for i in range(len(cuts)))+" | short | all, s | share |\n|---|"+"---:|"*(len(cuts)+3))
for k,v in sorted(T.items(),key=lambda x:-sum(x[1])):
    print("|",k,"|",f(v),"|")
    for q,u in sorted(S.items(),key=lambda x:-sum(x[1])):
        if q[0]==k and len([1 for z in S if z[0]==k])>1: print("|  -",q[1],f"({C[q]})","|",f(u),"|")
print("| all |",f(Tot),"|"); print("| length of the pass |"," | ".join(f"{c-a:.2f}" for a,c in cuts),"| | | |")
