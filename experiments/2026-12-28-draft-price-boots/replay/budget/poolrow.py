"""The slot pool with the pair counts of the stack (f929ebe81e6): by row and request. State as in sim.new_pool, plus rows' past."""
import sys; sys.path.insert(0,'/tmp/draft-price-replay/two/budget')
import os, numpy as np, numba as nb
WP=float(os.environ.get('WP','1')); WV=int(os.environ.get('WV','0'))  # how requests combine: 0 mean, 1 mean of the logs, 2 mean by rows, 3 mean of weights held to a factor of 8, 4 the largest
from sim import L,E,J,new_pool,tick_step,victims,install,prefill_layer,MAXS
BACK,TOPK,SEATS=12,6,8
def new_past(): return np.full((L,SEATS,BACK,TOPK),-1,np.int64)
@J
def bits(x):
    a=np.empty(1,np.float32); a[0]=x; return a.view(np.int32)[0]
@J
def weigh(gain,counts,uses,steps,ids,ends):
    total=np.zeros(E,np.float32); weighed=0; start=0; lift=np.empty(E,np.float32); sc=np.float32(16.)*np.float32(steps+1)
    for e in range(E): lift[e]=sc/np.float32(uses[e]+1)
    seen=np.empty(E,np.float32); sb=seen.view(np.int32)
    logs=np.zeros(E); big=np.zeros(E,np.float32); wsum=0.
    for end in ends:
        rows_=end-start; cur=np.zeros(E,np.uint8); sm=np.zeros(E,np.int64); n=0
        for r in range(start,end):
            for k in range(TOPK):
                f=ids[r,k]
                if f<0 or cur[f]: continue
                cur[f]=1; n+=1; ex=bits(np.float32(16.*(BACK+1))*np.float32(uses[f])+np.float32(128.)); row=counts[f]
                for e in range(E): seen[e]=np.float32(row[e])*lift[e]+np.float32(128.)
                for e in range(E): sm[e]+=(sb[e]-ex)>>10
        start=end
        if n==0: continue
        weighed+=1; share=12*1024//max(n,12); o=np.empty(E,np.int32)
        lim=3*8192 if WV==3 else 20*8192; w=float(rows_)**WP if WV==2 else 1.; wsum+=w
        for e in range(E): x=min(max((sm[e]*share)>>12,-lim),lim); logs[e]+=x; o[e]=0x3F800000+x*1024
        total+=o.view(np.float32)*np.float32(w); big=np.maximum(big,o.view(np.float32))
    if weighed:
        if WV==1:
            for e in range(E): gain[e]=2.**(logs[e]/weighed/8192.)
        elif WV==4: gain[:]=big
        else: gain[:]=total*(np.float32(1)/np.float32(wsum))
@J
def count(counts,uses,past,steps,ids,ends,seats):
    start=0
    for q in range(len(ends)):
        for r in range(max(start,ends[q]-256),ends[q]):
            cur=[np.int64(0) for _ in range(0)]
            for k in range(TOPK):
                e=ids[r,k]
                if e>=0 and e not in cur: cur.append(np.int64(e))
            if not len(cur): continue
            p=past[seats[q]]
            for f in cur:
                for x in cur: counts[f,x]+=1
            for b in range(BACK):
                for k in range(TOPK):
                    f=p[b,k]
                    if f>=0:
                        for x in cur: counts[f,x]+=1
            for f in cur: uses[f]+=1
            p[:-1]=p[1:].copy(); p[-1]=-1
            for k in range(len(cur)): p[-1,k]=cur[k]
            steps+=1
            if steps>=4096:
                steps//=2
                for f in range(E):
                    uses[f]//=2
                    for e in range(E): counts[f,e]//=2
        start=ends[q]
    return steps
@J
def layer_row(pool,past,l,routes,ends,seats,use_gain,plain):
    e2s,esc,ol,oe,ss,lc,pr,cnt,gain,counts,uses,prev,misc=pool
    tick=tick_step(pool,l); seen=np.zeros(E,np.uint8); prot=np.zeros(len(ol),np.uint8); miss=[np.int64(0) for _ in range(0)]
    for r in range(routes.shape[0]):
        for k in range(TOPK):
            e=routes[r,k]
            if e<0 or seen[e]: continue
            seen[e]=1; s=e2s[l,e]
            if s>=0: pr[s]=0; lc[s]=tick; esc[l,e]=min(MAXS,esc[l,e]+np.float32(1)); ss[s]=esc[l,e]; prot[s]=1
            else: miss.append(np.int64(e))
    if use_gain:
        weigh(gain[l],counts[l],uses[l],misc[2+l],routes,ends); misc[2+l]=count(counts[l],uses[l],past[l],misc[2+l],routes,ends,seats)
    if len(miss):
        v=np.sort(victims(pool,len(miss),l,prot,plain,tick)); m=np.sort(np.array(miss))
        for k in range(len(v)): install(pool,v[k],l,m[k],tick,False)
    return len(miss)
@J
def step_row(pool,past,routes,ends,seats,use_gain=True,plain=False):
    out=np.zeros(L,np.int64)
    for l in range(L): out[l]=layer_row(pool,past,l,routes[l],ends,seats,use_gain,plain)
    return out
@J
def prompt_row(pool,past,routes,ends,seats,use_gain=True):
    m=0; misc=pool[12]
    for l in range(L):
        ids=np.unique(routes[l]); ids=ids[ids>=0]
        for e in ids: m+=pool[0][l,e]<0
        if use_gain: misc[2+l]=count(pool[9][l],pool[10][l],past[l],misc[2+l],routes[l],ends,seats)
        prefill_layer(pool,l,ids)
        for e in np.unique(routes[l,-64:]):
            if e>=0 and pool[0][l,e]>=0:
                x=pool[0][l,e]; pool[1][l,e]=max(pool[1][l,e],np.float32(1)); pool[4][x]=max(pool[4][x],pool[1][l,e])
    return m
@J
def new_seat(pool,past,seat,fresh_batch):
    past[:,seat]=-1
    if fresh_batch: pool[8][:]=np.float32(1)

@J
def victims2(pool,take,view,prot,tick,frac,hold):
    """The decode rule with a window of ``frac`` of the slots; hold: what the last 40 layers used goes last (hold=2: after the window too)."""
    e2s,esc,ol,oe,ss,lc,pr,cnt,gain,counts,uses,prev,misc=pool
    S=len(ol); fl=misc[1]; best=np.full(take,1e30); arg=np.full(take,-1,np.int64); pl=np.empty(S,np.int64); n=0; nc=0
    for s in range(S):
        if prot[s]: continue
        nc+=1
        if pr[s]==0 and not (ol[s]>=0 and cnt[ol[s]]<=fl): pl[n]=lc[s]; n+=1
    use=False; cut=0
    if frac>10:  # 10 + a share: the half window only while the step before used less than this share of the slots
        nh=0
        for s in range(S): nh+=(not prot[s]) and pr[s]==0 and lc[s]>0 and tick-lc[s]<L
        for s in range(S): nh+=prot[s]
        frac=0.5 if nh<(frac-10)*S else 1.
    if frac<1 and nc>max(16,2*take) and n>take:
        w=max(take,int(n*frac))
        if w<n: cut=np.partition(pl[:n],w-1)[w-1]; use=True
    worst=0
    for s in range(S):
        if prot[s]: continue
        o=ol[s]
        if o<0: p=-2e6+s*1e-9
        elif pr[s]: p=-1e6+lc[s]*1e-9
        else:
            v=max(0.0,float(ss[s])); v=(v+0.05)*float(gain[o,oe[s]])-0.05
            q=min(1.0,(v+0.05)/32.05); d=o-view
            if d<=0: d+=L
            p=100.0/(d/L+1.0/q)+lc[s]*1e-12
            if use and lc[s]>cut: p+=1e3
            if hold and lc[s]>0 and tick-lc[s]<L: p+=2e3
            if cnt[o]<=fl: p+=1e4
        if p<best[worst]:
            best[worst]=p; arg[worst]=s; worst=int(np.argmax(best))
    return arg[arg>=0]
@J
def step_v(pool,past,routes,ends,seats,frac,hold,evicted):
    e2s,esc,ol,oe,ss,lc,pr,cnt,gain,counts,uses,prev,misc=pool; out=0
    for l in range(L):
        tick=tick_step(pool,l); seen=np.zeros(E,np.uint8); prot=np.zeros(len(ol),np.uint8); miss=[np.int64(0) for _ in range(0)]
        for r in range(routes.shape[1]):
            for k in range(TOPK):
                e=routes[l,r,k]
                if e<0 or seen[e]: continue
                seen[e]=1; s=e2s[l,e]
                if s>=0: pr[s]=0; lc[s]=tick; esc[l,e]=min(MAXS,esc[l,e]+np.float32(1)); ss[s]=esc[l,e]; prot[s]=1
                else: miss.append(np.int64(e))
        weigh(gain[l],counts[l],uses[l],misc[2+l],routes[l],ends); misc[2+l]=count(counts[l],uses[l],past[l],misc[2+l],routes[l],ends,seats)
        if len(miss):
            v=np.sort(victims2(pool,len(miss),l,prot,tick,frac,hold)); m=np.sort(np.array(miss))
            for k in range(len(v)):
                evicted[0]+=1; evicted[1]+=lc[v[k]]>0 and tick-lc[v[k]]<L
                install(pool,v[k],l,m[k],tick,False)
        out+=len(miss)
    return out

@J
def step_a(pool,past,routes,ends,seats,share,hold,stat):
    """The rule to build: an expert that its layer's latest answer step used goes last; the newer half stays too while a step uses less than ``share``.
    hold[l]: the tick of the layer's latest answer step, far in the future after a prompt. stat: evicted, evicted although held, layers where all were held, used slots (sum)"""
    e2s,esc,ol,oe,ss,lc,pr,cnt,gain,counts,uses,prev,misc=pool; out=0; S=len(ol); fl=misc[1]
    for l in range(L):
        tick=tick_step(pool,l); hold[l]=tick; seen=np.zeros(E,np.uint8); prot=np.zeros(S,np.uint8); miss=[np.int64(0) for _ in range(0)]
        for r in range(routes.shape[1]):
            for k in range(TOPK):
                e=routes[l,r,k]
                if e<0 or seen[e]: continue
                seen[e]=1; s=e2s[l,e]
                if s>=0: pr[s]=0; lc[s]=tick; esc[l,e]=min(MAXS,esc[l,e]+np.float32(1)); ss[s]=esc[l,e]; prot[s]=1
                else: miss.append(np.int64(e))
        weigh(gain[l],counts[l],uses[l],misc[2+l],routes[l],ends); misc[2+l]=count(counts[l],uses[l],past[l],misc[2+l],routes[l],ends,seats)
        take=len(miss)
        if take==0: continue
        held=np.zeros(S,np.uint8); pl=np.empty(S,np.int64); n=0; nc=0; nu=0
        for s in range(S):
            if prot[s]: nu+=1; continue
            nc+=1; a=ol[s]
            if a<0 or pr[s]: continue
            held[s]=lc[s]>0 and a!=l and lc[s]>=hold[a]; nu+=held[s]
            if cnt[a]>fl: pl[n]=lc[s]; n+=1
        use=False; cut=0
        if nc>max(16,2*take) and n>take and nu<share*S:
            w=max(take,n//2)
            if w<n: cut=np.partition(pl[:n],w-1)[w-1]; use=True
        o=np.empty(S)
        for s in range(S):
            if prot[s]: o[s]=1e9; continue
            a=ol[s]
            if a<0: o[s]=-2e6+s*1e-9; continue
            if pr[s]: o[s]=-1e6+lc[s]*1e-9; continue
            v=(max(0.,float(ss[s]))+.05)*float(gain[a,oe[s]])-.05; q=min(1.,(v+.05)/32.05); d=a-l
            if d<=0: d+=L
            p=100./(d/L+1./q)+lc[s]*1e-12
            if use and lc[s]>cut: p+=1e3
            if held[s]: p+=2e3
            if cnt[a]<=fl: p+=1e4
            o[s]=p
        v=np.argsort(o)[:take]; stat[0]+=take; stat[3]+=nu; stat[4]+=1
        for k in range(take): stat[1]+=held[v[k]]
        stat[2]+=held[v].sum()==take
        v=np.sort(v); m=np.sort(np.array(miss))
        for k in range(take): install(pool,v[k],l,m[k],tick,False)
        out+=take
    return out

@J
def step_k(pool,past,routes,ends,seats,share,hold,stat,fut,t,k_,nxt_):
    """The rule to build: an expert that its layer's latest answer step used goes last; the newer half stays too while a step uses less than ``share``.
    hold[l]: the tick of the layer's latest answer step, far in the future after a prompt. stat: evicted, evicted although held, layers where all were held, used slots (sum)"""
    e2s,esc,ol,oe,ss,lc,pr,cnt,gain,counts,uses,prev,misc=pool; out=0; S=len(ol); fl=misc[1]
    for l in range(L):
        tick=tick_step(pool,l); hold[l]=tick; seen=np.zeros(E,np.uint8); prot=np.zeros(S,np.uint8); miss=[np.int64(0) for _ in range(0)]
        for r in range(routes.shape[1]):
            for k in range(TOPK):
                e=routes[l,r,k]
                if e<0 or seen[e]: continue
                seen[e]=1; s=e2s[l,e]
                if s>=0: pr[s]=0; lc[s]=tick; esc[l,e]=min(MAXS,esc[l,e]+np.float32(1)); ss[s]=esc[l,e]; prot[s]=1
                else: miss.append(np.int64(e))
        for e in range(E):
            if seen[e]: fut[l,e]=nxt_[l,e]
        weigh(gain[l],counts[l],uses[l],misc[2+l],routes[l],ends); misc[2+l]=count(counts[l],uses[l],past[l],misc[2+l],routes[l],ends,seats)
        take=len(miss)
        if take==0: continue
        held=np.zeros(S,np.uint8); pl=np.empty(S,np.int64); n=0; nc=0; nu=0
        for s in range(S):
            if prot[s]: nu+=1; continue
            nc+=1; a=ol[s]
            if a<0 or pr[s]: continue
            held[s]=lc[s]>0 and a!=l and lc[s]>=hold[a]; nu+=held[s]
            if cnt[a]>fl: pl[n]=lc[s]; n+=1
        use=False; cut=0
        if nc>max(16,2*take) and n>take and nu<share*S:
            w=max(take,n//2)
            if w<n: cut=np.partition(pl[:n],w-1)[w-1]; use=True
        o=np.empty(S)
        for s in range(S):
            if prot[s]: o[s]=1e9; continue
            a=ol[s]
            if a<0: o[s]=-2e6+s*1e-9; continue
            if pr[s]: o[s]=-1e6+lc[s]*1e-9; continue
            v=(max(0.,float(ss[s]))+.05)*float(gain[a,oe[s]])-.05; q=min(1.,(v+.05)/32.05); d=a-l
            if d<=0: d+=L
            p=100./(d/L+1./q)+lc[s]*1e-12
            if use and lc[s]>cut: p+=1e3
            if held[s]: p+=2e3
            D=(fut[a,oe[s]]-t)*L+a-l
            if D<=k_*L: p=5e3-D*1e-3
            if cnt[a]<=fl: p+=1e4
            o[s]=p
        v=np.argsort(o)[:take]; stat[0]+=take; stat[3]+=nu; stat[4]+=1
        for k in range(take): stat[1]+=held[v[k]]
        stat[2]+=held[v].sum()==take
        v=np.sort(v); m=np.sort(np.array(miss))
        for k in range(take): install(pool,v[k],l,m[k],tick,False)
        out+=take
    return out

@J
def step_w(pool,past,routes,ends,seats,share,hold,stat):
    """The rule to build: an expert that its layer's latest answer step used goes last; the newer half stays too while a step uses less than ``share``.
    hold[l]: the tick of the layer's latest answer step, far in the future after a prompt. stat: evicted, evicted although held, layers where all were held, used slots (sum)"""
    e2s,esc,ol,oe,ss,lc,pr,cnt,gain,counts,uses,prev,misc=pool; out=0; S=len(ol); fl=misc[1]
    for l in range(L):
        misc[0]+=1; tick=misc[0]; hold[l]=tick; seen=np.zeros(E,np.uint8); prot=np.zeros(S,np.uint8); miss=[np.int64(0) for _ in range(0)]
        for r in range(routes.shape[1]):
            for k in range(TOPK):
                e=routes[l,r,k]
                if e<0 or seen[e]: continue
                seen[e]=1; s=e2s[l,e]
                if s>=0: pr[s]=0; lc[s]=tick; esc[l,e]=max(np.float32(1),esc[l,e]+np.float32(.05)); ss[s]=max(ss[s],esc[l,e]); prot[s]=1
                else: miss.append(np.int64(e))
        weigh(gain[l],counts[l],uses[l],misc[2+l],routes[l],ends); misc[2+l]=count(counts[l],uses[l],past[l],misc[2+l],routes[l],ends,seats)
        take=len(miss)
        if take==0: continue
        held=np.zeros(S,np.uint8); pl=np.empty(S,np.int64); n=0; nc=0; nu=0
        for s in range(S):
            if prot[s]: nu+=1; continue
            nc+=1; a=ol[s]
            if a<0 or pr[s]: continue
            held[s]=lc[s]>0 and a!=l and lc[s]>=hold[a]; nu+=held[s]
            if cnt[a]>fl: pl[n]=lc[s]; n+=1
        use=False; cut=0
        if nc>max(16,2*take) and n>take and nu<share*S:
            w=max(take,n//2)
            if w<n: cut=np.partition(pl[:n],w-1)[w-1]; use=True
        o=np.empty(S)
        for s in range(S):
            if prot[s]: o[s]=1e9; continue
            a=ol[s]
            if a<0: o[s]=-2e6+s*1e-9; continue
            if pr[s]: o[s]=-1e6+lc[s]*1e-9; continue
            v=(max(0.,float(ss[s]))+.05)*float(gain[a,oe[s]])-.05; q=min(1.,(v+.05)/32.05); d=a-l
            if d<=0: d+=L
            p=100./(d/L+1./q)+lc[s]*1e-12
            if use and lc[s]>cut: p+=1e3
            if held[s]: p+=2e3
            if cnt[a]<=fl: p+=1e4
            o[s]=p
        v=np.argsort(o)[:take]; stat[0]+=take; stat[3]+=nu; stat[4]+=1
        for k in range(take): stat[1]+=held[v[k]]
        stat[2]+=held[v].sum()==take
        v=np.sort(v); m=np.sort(np.array(miss))
        for k in range(take): install(pool,v[k],l,m[k],tick,True); esc[l,m[k]]=max(np.float32(1),esc[l,m[k]]); ss[v[k]]=esc[l,m[k]]
        out+=take
    return out

@J
def step_wn(pool,past,routes,ends,seats,share,hold,stat):
    """The rule to build: an expert that its layer's latest answer step used goes last; the newer half stays too while a step uses less than ``share``.
    hold[l]: the tick of the layer's latest answer step, far in the future after a prompt. stat: evicted, evicted although held, layers where all were held, used slots (sum)"""
    e2s,esc,ol,oe,ss,lc,pr,cnt,gain,counts,uses,prev,misc=pool; out=0; S=len(ol); fl=misc[1]
    for l in range(L):
        misc[0]+=1; tick=misc[0]; hold[l]=tick; seen=np.zeros(E,np.uint8); prot=np.zeros(S,np.uint8); miss=[np.int64(0) for _ in range(0)]
        for r in range(routes.shape[1]):
            for k in range(TOPK):
                e=routes[l,r,k]
                if e<0 or seen[e]: continue
                seen[e]=1; s=e2s[l,e]
                if s>=0: pr[s]=0; lc[s]=tick; esc[l,e]=max(np.float32(1),esc[l,e]+np.float32(.05)); ss[s]=max(ss[s],esc[l,e]); prot[s]=1
                else: miss.append(np.int64(e))
        weigh(gain[l],counts[l],uses[l],misc[2+l],routes[l],ends); misc[2+l]=count(counts[l],uses[l],past[l],misc[2+l],routes[l],ends,seats)
        take=len(miss)
        if take==0: continue
        held=np.zeros(S,np.uint8); pl=np.empty(S,np.int64); n=0; nc=0; nu=0
        for s in range(S):
            if prot[s]: nu+=1; continue
            nc+=1; a=ol[s]
            if a<0 or pr[s]: continue
            held[s]=lc[s]>0 and a!=l and lc[s]>=hold[a]; nu+=held[s]
            if cnt[a]>fl: pl[n]=lc[s]; n+=1
        use=False; cut=0
        if nc>max(16,2*take) and n>take and nu<share*S:
            w=max(take,n//2)
            if w<n: cut=np.partition(pl[:n],w-1)[w-1]; use=True
        o=np.empty(S)
        for s in range(S):
            if prot[s]: o[s]=1e9; continue
            a=ol[s]
            if a<0: o[s]=-2e6+s*1e-9; continue
            if pr[s]: o[s]=-1e6+lc[s]*1e-9; continue
            v=max(0.,float(ss[s])); q=min(1.,(v+.05)/32.05); d=a-l
            if d<=0: d+=L
            p=100./(d/L+1./q)+lc[s]*1e-12
            if use and lc[s]>cut: p+=1e3
            if held[s]: p+=2e3
            if cnt[a]<=fl: p+=1e4
            o[s]=p
        v=np.argsort(o)[:take]; stat[0]+=take; stat[3]+=nu; stat[4]+=1
        for k in range(take): stat[1]+=held[v[k]]
        stat[2]+=held[v].sum()==take
        v=np.sort(v); m=np.sort(np.array(miss))
        for k in range(take): install(pool,v[k],l,m[k],tick,True); esc[l,m[k]]=max(np.float32(1),esc[l,m[k]]); ss[v[k]]=esc[l,m[k]]
        out+=take
    return out

@J
def step_wb(pool,past,routes,ends,seats,share,hold,stat):
    """The rule to build: an expert that its layer's latest answer step used goes last; the newer half stays too while a step uses less than ``share``.
    hold[l]: the tick of the layer's latest answer step, far in the future after a prompt. stat: evicted, evicted although held, layers where all were held, used slots (sum)"""
    e2s,esc,ol,oe,ss,lc,pr,cnt,gain,counts,uses,prev,misc=pool; out=0; S=len(ol); fl=misc[1]
    for l in range(L):
        misc[0]+=1; tick=misc[0]; hold[l]=tick; seen=np.zeros(E,np.uint8); prot=np.zeros(S,np.uint8); miss=[np.int64(0) for _ in range(0)]
        for r in range(routes.shape[1]):
            for k in range(TOPK):
                e=routes[l,r,k]
                if e<0 or seen[e]: continue
                seen[e]=1; s=e2s[l,e]
                if s>=0: pr[s]=0; lc[s]=tick; esc[l,e]=max(np.float32(1),esc[l,e]+np.float32(.05)); ss[s]=max(ss[s],esc[l,e]); prot[s]=1
                else: miss.append(np.int64(e))
        weigh(gain[l],counts[l],uses[l],misc[2+l],routes[l],ends); misc[2+l]=count(counts[l],uses[l],past[l],misc[2+l],routes[l],ends,seats)
        take=len(miss)
        if take==0: continue
        held=np.zeros(S,np.uint8); pl=np.empty(S,np.int64); n=0; nc=0; nu=0
        for s in range(S):
            if prot[s]: nu+=1; continue
            nc+=1; a=ol[s]
            if a<0 or pr[s]: continue
            held[s]=lc[s]>0 and a!=l and lc[s]>=hold[a]; nu+=held[s]
            if cnt[a]>fl: pl[n]=lc[s]; n+=1
        use=False; cut=0
        if nc>max(16,2*take) and n>take and nu<share*S:
            w=max(take,n//2)
            if w<n: cut=np.partition(pl[:n],w-1)[w-1]; use=True
        o=np.empty(S)
        for s in range(S):
            if prot[s]: o[s]=1e9; continue
            a=ol[s]
            if a<0: o[s]=-2e6+s*1e-9; continue
            if pr[s]: o[s]=-1e6+lc[s]*1e-9; continue
            v=(max(0.,float(ss[s]))+.05)*float(gain[a,oe[s]])-.05; q=min(1.,(v+.05)/32.05); d=a-l
            if d<=0: d+=L
            p=100./(d/L+1./q)+lc[s]*1e-12
            if use and lc[s]>cut: p+=1e3
            if held[s]: p+=2e3
            elif ss[s]>=1.: p+=1e3
            if cnt[a]<=fl: p+=1e4
            o[s]=p
        v=np.argsort(o)[:take]; stat[0]+=take; stat[3]+=nu; stat[4]+=1
        for k in range(take): stat[1]+=held[v[k]]
        stat[2]+=held[v].sum()==take
        v=np.sort(v); m=np.sort(np.array(miss))
        for k in range(take): install(pool,v[k],l,m[k],tick,True); esc[l,m[k]]=max(np.float32(1),esc[l,m[k]]); ss[v[k]]=esc[l,m[k]]
        out+=take
    return out

@J
def step_wnb(pool,past,routes,ends,seats,share,hold,stat):
    """The rule to build: an expert that its layer's latest answer step used goes last; the newer half stays too while a step uses less than ``share``.
    hold[l]: the tick of the layer's latest answer step, far in the future after a prompt. stat: evicted, evicted although held, layers where all were held, used slots (sum)"""
    e2s,esc,ol,oe,ss,lc,pr,cnt,gain,counts,uses,prev,misc=pool; out=0; S=len(ol); fl=misc[1]
    for l in range(L):
        misc[0]+=1; tick=misc[0]; hold[l]=tick; seen=np.zeros(E,np.uint8); prot=np.zeros(S,np.uint8); miss=[np.int64(0) for _ in range(0)]
        for r in range(routes.shape[1]):
            for k in range(TOPK):
                e=routes[l,r,k]
                if e<0 or seen[e]: continue
                seen[e]=1; s=e2s[l,e]
                if s>=0: pr[s]=0; lc[s]=tick; esc[l,e]=max(np.float32(1),esc[l,e]+np.float32(.05)); ss[s]=max(ss[s],esc[l,e]); prot[s]=1
                else: miss.append(np.int64(e))
        weigh(gain[l],counts[l],uses[l],misc[2+l],routes[l],ends); misc[2+l]=count(counts[l],uses[l],past[l],misc[2+l],routes[l],ends,seats)
        take=len(miss)
        if take==0: continue
        held=np.zeros(S,np.uint8); pl=np.empty(S,np.int64); n=0; nc=0; nu=0
        for s in range(S):
            if prot[s]: nu+=1; continue
            nc+=1; a=ol[s]
            if a<0 or pr[s]: continue
            held[s]=lc[s]>0 and a!=l and lc[s]>=hold[a]; nu+=held[s]
            if cnt[a]>fl: pl[n]=lc[s]; n+=1
        use=False; cut=0
        if nc>max(16,2*take) and n>take and nu<share*S:
            w=max(take,n//2)
            if w<n: cut=np.partition(pl[:n],w-1)[w-1]; use=True
        o=np.empty(S)
        for s in range(S):
            if prot[s]: o[s]=1e9; continue
            a=ol[s]
            if a<0: o[s]=-2e6+s*1e-9; continue
            if pr[s]: o[s]=-1e6+lc[s]*1e-9; continue
            v=max(0.,float(ss[s])); q=min(1.,(v+.05)/32.05); d=a-l
            if d<=0: d+=L
            p=100./(d/L+1./q)+lc[s]*1e-12
            if use and lc[s]>cut: p+=1e3
            if held[s]: p+=2e3
            elif ss[s]>=1.: p+=1e3
            if cnt[a]<=fl: p+=1e4
            o[s]=p
        v=np.argsort(o)[:take]; stat[0]+=take; stat[3]+=nu; stat[4]+=1
        for k in range(take): stat[1]+=held[v[k]]
        stat[2]+=held[v].sum()==take
        v=np.sort(v); m=np.sort(np.array(miss))
        for k in range(take): install(pool,v[k],l,m[k],tick,True); esc[l,m[k]]=max(np.float32(1),esc[l,m[k]]); ss[v[k]]=esc[l,m[k]]
        out+=take
    return out

@J
def step_an(pool,past,routes,ends,seats,share,hold,stat):
    """The rule to build: an expert that its layer's latest answer step used goes last; the newer half stays too while a step uses less than ``share``.
    hold[l]: the tick of the layer's latest answer step, far in the future after a prompt. stat: evicted, evicted although held, layers where all were held, used slots (sum)"""
    e2s,esc,ol,oe,ss,lc,pr,cnt,gain,counts,uses,prev,misc=pool; out=0; S=len(ol); fl=misc[1]
    for l in range(L):
        tick=tick_step(pool,l); hold[l]=tick; seen=np.zeros(E,np.uint8); prot=np.zeros(S,np.uint8); miss=[np.int64(0) for _ in range(0)]
        for r in range(routes.shape[1]):
            for k in range(TOPK):
                e=routes[l,r,k]
                if e<0 or seen[e]: continue
                seen[e]=1; s=e2s[l,e]
                if s>=0: pr[s]=0; lc[s]=tick; esc[l,e]=min(MAXS,esc[l,e]+np.float32(1)); ss[s]=esc[l,e]; prot[s]=1
                else: miss.append(np.int64(e))
        weigh(gain[l],counts[l],uses[l],misc[2+l],routes[l],ends); misc[2+l]=count(counts[l],uses[l],past[l],misc[2+l],routes[l],ends,seats)
        take=len(miss)
        if take==0: continue
        held=np.zeros(S,np.uint8); pl=np.empty(S,np.int64); n=0; nc=0; nu=0
        for s in range(S):
            if prot[s]: nu+=1; continue
            nc+=1; a=ol[s]
            if a<0 or pr[s]: continue
            held[s]=lc[s]>0 and a!=l and lc[s]>=hold[a]; nu+=held[s]
            if cnt[a]>fl: pl[n]=lc[s]; n+=1
        use=False; cut=0
        if nc>max(16,2*take) and n>take and nu<share*S:
            w=max(take,n//2)
            if w<n: cut=np.partition(pl[:n],w-1)[w-1]; use=True
        o=np.empty(S)
        for s in range(S):
            if prot[s]: o[s]=1e9; continue
            a=ol[s]
            if a<0: o[s]=-2e6+s*1e-9; continue
            if pr[s]: o[s]=-1e6+lc[s]*1e-9; continue
            v=max(0.,float(ss[s])); q=min(1.,(v+.05)/32.05); d=a-l
            if d<=0: d+=L
            p=100./(d/L+1./q)+lc[s]*1e-12
            if use and lc[s]>cut: p+=1e3
            if held[s]: p+=2e3
            if cnt[a]<=fl: p+=1e4
            o[s]=p
        v=np.argsort(o)[:take]; stat[0]+=take; stat[3]+=nu; stat[4]+=1
        for k in range(take): stat[1]+=held[v[k]]
        stat[2]+=held[v].sum()==take
        v=np.sort(v); m=np.sort(np.array(miss))
        for k in range(take): install(pool,v[k],l,m[k],tick,False)
        out+=take
    return out

def PICK(hold,live):
    """4: the choice of the decode rule in wide steps; 5: without pair weights; 6: with the prompt rule's band; 7: both; 8: pair weights nowhere, band in wide steps; 9: weights only up to 16 rows"""
    if live>32: return {4:step_w,5:step_wn,6:step_wb,7:step_wnb,8:step_wnb,9:step_wnb}.get(hold,step_a)
    return step_an if hold==8 or (hold==9 and live>16) else step_a
