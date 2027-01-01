"""Compare exact answer token IDs and their scores on repeated questions."""
from collections import Counter,defaultdict
import json
from pathlib import Path
from statistics import median,mean
import sys

def load(d):
    assert (d/"stopped.time").is_file() and (d/"cache-end.time").is_file(),d
    data={}
    speed=defaultdict(list)
    identity=None
    for line in (d/"questions.jsonl").read_text().splitlines():
        rec=json.loads(line)
        if identity is None:identity=rec['model']
        assert identity==rec['model']
        if rec['tag']=="warm":continue
        label,mode,index=rec['tag'].split("/")
        for i,row in enumerate(rec['rows'],int(index)):
            assert row["ok"]
            if rec['details']:
                assert len(row['pieces'])==len(row['lp'])==32
                assert (label,mode,i) not in data
                data[label,mode,i]=row
            else:
                assert row['completion_tokens']==2
                if i:
                    speed[label.split('-')[1],i].append(row['ttft_s']*1e3)
    assert len(speed)==4 and all(len(v)==8 for v in speed.values())
    return data,speed

def gap(a,b):
    assert a['prompt_sha256']==b['prompt_sha256'] and a['prompt_tokens']==b['prompt_tokens']
    n=next((i for i,(l,r) in enumerate(zip(a['pieces'],b['pieces'],strict=True)) if l!=r),32)
    delta=[abs(l-r) for l,r in zip(a['lp'][:n],b['lp'][:n])]
    return dict(tokens_equal=n==32,text_equal=a['output_sha256']==b['output_sha256'],
                first_id_difference=(n+1 if n<32 else None),
                prefix_score_mae=mean(delta) if n else None,
                sum_abs=sum(delta),prefix_tokens=n,max_abs=max(delta,default=None),
                score_changes=sum(x!=0 for x in delta),cached=a.get('cached'),cold=b.get('cached'))

def stats(pairs):
    return dict(n=len(pairs),different_ids=sum(not r['tokens_equal'] for r in pairs),
        different_text=sum(not r['text_equal'] for r in pairs),
        score_changes=sum(r['score_changes'] for r in pairs),
        total_compared=sum(r['prefix_tokens'] for r in pairs),
        max_abs=max((r['max_abs'] for r in pairs if r['max_abs'] is not None),default=None),
        mean_abs=sum(r['sum_abs'] for r in pairs)/max(sum(r['prefix_tokens'] for r in pairs),1))

def report(d):
    data,speed=load(d)
    cases={}
    for (label,mode,i),x in data.items():
        if mode not in ('seq','batch'):continue
        y=data[label,'cold',i]
        cases[f"{mode}/{label}/{i+1}"]=gap(x,y)
    groups={k:stats([x for id,x in cases.items() if id.startswith(k+'/')]) for k in ('seq','batch')}
    return dict(name=d.name,timing_gate=(d/"done.time").exists(),metrics=groups,discrepancies={k:x for k,x in cases.items() if not x['tokens_equal'] or x['score_changes'] or not x['text_equal']},
      median_ms={f"{kind}/{i+1}":median(values) for (kind,i),values in speed.items()} if (d/"done.time").exists() else None,
      tokens=sorted(set(t[:8] for x in data.values() for t in x['pieces']))[:4],
      observed_cache=sorted(set(x.get("cached",-1) or -1 for x in data.values())))
if __name__=="__main__":
    dirs=[Path(x) for x in sys.argv[1:]]
    allres=[report(d) for d in dirs]
    comparisons={}
    for first,later in zip(dirs,dirs[1:]):
        x,y=load(first)[0],load(later)[0]
        assert set(x)==set(y)
        comparisons[first.name+' to '+later.name]={k:stats([gap(x[id],y[id]) for id in x if id[1]==k]) for k in ('cold','seq','batch')}
    print(json.dumps(dict(runs=allres,comparisons=comparisons),indent=2,allow_nan=False))
