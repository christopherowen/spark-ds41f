"""How unevenly text routes to the experts: `text_routes.py all.pkl` prints experts and tiles a layer, against drawn spreads, and writes text-routes.npz.

all.pkl is the recording of 2026-12-28-draft-price-by-experts: every position of 26 answers of 255 tokens, all 40 layers. A prompt of N rows is made of
neighbouring answers, so it is more even than one text of that length. text-routes.npz holds one int16 array [layers, rows, 6] an answer and no text."""
import pickle, sys, numpy as np
E=384
def load(path):
    """The experts of every row of each answer: [layers, rows, 6]. Each step's first row is the next token of the text."""
    out, last = [], None
    with open(path,'rb') as f:
        while True:
            try: kind,t,*rest=pickle.load(f)
            except EOFError: break
            if kind=='prefill' or not rest[0]['staged']: continue
            s=rest[0]; seq=int(s['misc'][0])
            if last is None or seq<last: out.append([])
            last=seq; out[-1].append(np.stack([r[0] for r in s['routes']]))
    return [np.stack(a,1) for a in out if len(a)>=250]
texts=load(sys.argv[1])
print(len(texts),'texts, layers and rows',[t.shape[:2] for t in texts][:30])
def tiles(c,h): return int(np.ceil(c/h).sum())
def count(ids): return np.bincount(ids[ids>=0].ravel(),minlength=E)
rng=np.random.default_rng(0)
def assumed(rows,u):
    pop=rng.normal(size=E)*u
    g=pop+rng.gumbel(size=(rows,E)); return np.bincount(np.argpartition(-g,6,1)[:,:6].ravel(),minlength=E)
def line(name,cs):
    d=np.mean([(c>0).sum() for c in cs]); t={h:np.mean([tiles(c,h) for c in cs]) for h in (16,32,64)}
    top=np.mean([np.sort(c)[::-1][:38].sum()/c.sum() for c in cs])
    print(f"{name:34} experts {d:6.1f}  tiles16 {t[16]:6.1f}  32 {t[32]:6.1f}  64 {t[64]:6.1f}  again read 16/32: {t[16]/d-1:5.2f} {t[32]/d-1:5.2f}  busiest tenth {top:.2f}")
L=texts[0].shape[0]
for rows in (256,384,512,768,1023):
    for how,step in (('neighbouring texts',1),('texts far apart',7)):
        cs=[]
        for a in range(len(texts)):
            whole=np.concatenate([texts[(a+i*step)%len(texts)] for i in range(6)],1)[:,:rows]
            cs+=[count(whole[l]) for l in range(L)]
        line(f'{rows} rows, {how}',cs)
    for u in (0,1,1.5,2): line(f'{rows} rows, assumed {u}',[assumed(rows,u) for _ in range(40)])
np.savez_compressed('text-routes.npz',*[t.astype(np.int16) for t in texts])
