"""Collect cached and cold answer identities and request timings through Sonar."""
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import threading
import types
import urllib.request
import uuid

sys.path.insert(0,str(Path.cwd()))
from spark_ds41f import sonar

base = "http://127.0.0.1:8000"
matrix = sonar.module('matrix')
request = urllib.request
state = threading.local()

@contextmanager
def record(req, *args, **kwargs):
    """Keep the original SSE records for token identity alongside the normal sampler."""
    with request.urlopen(req, *args, **kwargs) as reply:
        if not isinstance(req,request.Request) or req.full_url != base+'/v1/completions':
            yield reply
            return
        class Lines:
            status = reply.status
            def __iter__(self):
                for line in reply:
                    state.raw.append(line)
                    yield line
        yield Lines()

original = matrix.stream_request
def measured(*args, **kwargs):
    state.raw = []
    row = original(*args, **kwargs)
    pieces,lp = [],[]
    for raw in state.raw:
        if not raw.startswith(b"data: ") or raw.strip()==b"data: [DONE]":
            continue
        event=json.loads(raw[6:])
        usage=event.get("usage") or {}
        if usage:
            row["cached"]=(usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        for choice in event.get("choices",()):
            tokens=choice.get("logprobs") or {}
            pieces.extend(tokens.get("tokens",()))
            lp.extend(tokens.get("token_logprobs",()))
    row["pieces"]=pieces
    row["lp"]=lp
    return row

def run(name, out, lengths):
    pin=sonar.revision()
    assert pin['pinned'] and not pin['dirty'] and pin["revision"]=="d430736ed3af6821bf131b711add441b155a8d68"
    model=sonar.module("streams").model_id(base)
    sampler=matrix.Sampler(base)
    token=uuid.uuid4().hex
    matrix.urllib=types.SimpleNamespace(request=types.SimpleNamespace(Request=request.Request,urlopen=record))
    matrix.stream_request=measured
    def ask(tag,prompts,salt,n,details):
        bodies=[]
        for prompt in prompts:
            body=dict(model=model,prompt=prompt,temperature=0,ignore_eos=True,cache_salt=token+salt,max_tokens=n)
            if details:
                body.update(logprobs=1,return_tokens_as_token_ids=True)
            bodies.append(("/v1/completions",body))
        sample=sampler.run(tag,bodies,keep_content=False,retries=0)
        rows=sample["requests"]
        for p,row in zip(prompts,rows,strict=True):
            row["prompt_sha256"]=hashlib.sha256(json.dumps(p).encode()).hexdigest()
        print(json.dumps(dict(name=name,tag=tag,rows=rows,details=details,model=model)),file=out,flush=True)
        for p,r in zip(prompts,rows,strict=True):
            assert r["ok"] and r["prompt_tokens"]==len(p) and r["completion_tokens"]==n, (tag,r.get("error"),r["prompt_tokens"],len(p))
            if details:
                assert len(r["pieces"])==len(r["lp"])==n and all(math.isfinite(x) for x in r["lp"]), tag
        assert not sampler.foreign and not sampler.discarded
    ask("warm",[[2001]*531],"warm",4,True)
    cases = []
    for length in lengths:
        for kind,sizes in (("longer",[20,60,100,100]),("same 40",[40]*3),("any 10-120",None)):
            number=int(length==2125)
            about=length-(77 if number else 1)
            rng=random.Random(f"1 {about} {kind} {number}")
            text=[rng.randrange(1000,50000) for _ in range(length)]
            if sizes is None:sizes=[rng.randint(10,120) for _ in range(6)]
            prompts=[text+[rng.randrange(1000,50000) for _ in range(m)] for m in sizes]
            cases.append((f"{length}-{kind}",prompts))
    for label,qs in cases:
        for i,q in enumerate(qs):
            ask(f"{label}/seq/{i}",[q],label,32,True)
        ask(f"{label}/seed/0",qs[:1],label+"batch",32,True)
        ask(f"{label}/batch/1",qs[1:],label+"batch",32,True)
        for i,q in enumerate(qs):
            ask(f"{label}/cold/{i}",[q],label+f"cold-{i}",32,True)
        print(label,"done",flush=True)
    for j in range(8):
        rng=random.Random(13751+j)
        text=[rng.randrange(1000,50000) for _ in range(2048+(1,2,76,77,129,130,202,203)[j])]
        for kind,sizes in [('equal',[40]*3),('mixed',[20,60,100])]:
            prefix=f"ttft-{kind}-{j}"
            for i,size in enumerate(sizes):
                q=text+[rng.randrange(1000,50000) for _ in range(size)]
                ask(f"{prefix}/warm/{i}",[q],prefix,2,False)
        print("ttft",j,flush=True)
if __name__=="__main__":
    with Path(sys.argv[2]).open("x") as out:
        run(sys.argv[1],out,[int(n) for n in sys.argv[3:]])
