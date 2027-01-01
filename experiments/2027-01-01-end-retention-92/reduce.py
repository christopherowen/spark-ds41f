"""Cross-check identities and count changed answers and scores by age and request type."""
import json, sys, statistics, hashlib, math
from pathlib import Path

def read(run):
    rows = (Path("startup") / run / "observations.jsonl").read_text().splitlines()
    data = {x["label"]: x for x in map(json.loads,rows)}
    assert len(rows)==len(data)==10
    sets={k:v["batch"]["requests"] for k,v in data.items()}
    for k,v in sets.items():
        assert len(v)==(288 if "between" in k else 1 if k=="warm" else 32)
        assert all(r["ok"] and not r["error"] and r.get("cached",0) is not None for r in v)
    def digest(obj):
        return hashlib.sha256(json.dumps(obj,separators=(',',':'),sort_keys=True).encode()).hexdigest()
    def same(a,b):
        for p,q in zip(sets[a],sets[b],strict=True):
            assert p["prompt_digest"]==q["prompt_digest"] and p["prompt_tokens"]==q["prompt_tokens"]
    for k in ("immediate","aged","timing"):same("fresh",k)
    for k in ("immediate-seed","timing-seed"):same("keep",k)
    for k in ("immediate-seed","timing-seed"):
        assert all(a["pieces"]==b["pieces"] and a["lp"]==b["lp"] for a,b in zip(sets["keep"],sets[k],strict=True))
    assert all(not x.get("cached") for x in sets["fresh"])
    def compare(p,q):
        assert len(p["lp"])==len(q["lp"])==len(p['pieces'])==len(q['pieces'])==32
        seq=list(zip(p["pieces"],q["pieces"],p["lp"],q["lp"],strict=True))
        first_id=next((i for i,(a,b,_,_) in enumerate(seq) if a!=b),None)
        lp=[(i,abs(x-y)) for i,(_,_,x,y) in enumerate(seq[:first_id]) if x!=y]
        return dict(first_token_change=first_id,first_score_change=lp[0][0] if lp else None,
                    max_score_delta=max((d for _,d in lp),default=0),matched_prefix=32 if first_id is None else first_id,
                    score_deltas=len(lp),first_reported_scores=[p["lp"][0],q["lp"][0]],first_token_pair=[p["pieces"][0],q["pieces"][0]])
    def identity(r):return [r["prompt_digest"],r["pieces"],r["lp"],r["output_sha256"]]
    report=dict(run=run,source=hashlib.sha256((Path('startup')/run/'observations.jsonl').read_bytes()).hexdigest(),
                prompt_digest=digest([[r["prompt_digest"] for r in v] for v in sets.values()]),
                identity={k:digest([identity(r) for r in v]) for k,v in sets.items()},
                workload=[data["keep"]["start"],data["timing"]["end"]],
                rows=[])
    for i,seed in enumerate(sets["keep"]):
        def row(k):return sets[k][i]
        rec=dict(name=seed['key'],donor=seed["prompt_tokens"],target=row('aged')['prompt_tokens'],
                 prompt=row("aged")["prompt_digest"],
                 cached={k:row(k).get("cached",0) for k in ["fresh","immediate","aged","timing"]},
                 responses={k:digest(identity(row(k))) for k in ["fresh","immediate","aged"]},
                 ttft=row("timing")["ttft_s"],
                 early=compare(row("fresh"),row("immediate")),
                 cold=compare(row("fresh"),row("aged")),
                 near=compare(row("immediate"),row("aged")))
        report["rows"].append(rec)
    return report

def describe(report):
    print(report["run"],report["prompt_digest"][:12])
    for key in ["turn","last","other","repeat"]:
        selected=[x for x in report['rows'] if x['name'].split('-')[0]==key]
        assert len(selected)==8
        print(key, "mean / median ms",round(1000*statistics.mean(x['ttft'] for x in selected),2),
            round(1000*statistics.median(x['ttft'] for x in selected),2),
            "cached", [x["cached"]["aged"] for x in selected])
        for kind in ["early","cold","near"]:
            errors=[x[kind] for x in selected]
            print(kind, "answers",sum(x['first_token_change'] is not None for x in errors),
                  "scores",sum(x["score_deltas"]>0 for x in errors),
                  "max",round(max(x["max_score_delta"] for x in errors),6),
                  "first",sum(x["first_score_change"]==0 or x['first_token_change']==0 for x in errors))
reports=[read(name) for name in sys.argv[1:]]
for result in reports:
    describe(result)
    Path("startup",result["run"],"report.json").write_text(json.dumps(result,indent=2)+"\n")
    for k in ["keep","fresh","immediate","immediate-seed","between","timing-seed"]:
        assert result["identity"][k]==reports[0]["identity"][k],(result["run"],k)
    assert result["prompt_digest"]==reports[0]["prompt_digest"]
for a,b in zip(reports,reports[1:]):
    for key in ["turn","last","other","repeat"]:
        def changed(i):
            return sum(x!=y for x,y in zip(i[0],i[1],strict=True))
        def items(r):
            return [x for x in r["rows"] if x['name'].startswith(key+'-')]
        print(a["run"],b["run"],key,"changed aged scores/IDs",sum(x["responses"]["aged"]!=y["responses"]["aged"] for x,y in zip(items(a),items(b),strict=True)))
