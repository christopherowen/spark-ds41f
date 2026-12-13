"""Test changed replay floors, local cache isolation, mixed serving and released pages."""
import hashlib,sys,secrets,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
root=Path.cwd()
src=Path(sys.argv[1])
sys.path[:0]=[str(src/"score-src"/"experiments"/"2026-12-12-c82-r14")]
import study
sonar=study.client()
out=src/sys.argv[2]
out.mkdir(mode=0o700,exist_ok=False)
model=study.MODEL
tokens=[100+int.from_bytes(hashlib.sha256(f"parallel-{i}".encode()).digest()[:2],"big")%14000 for i in range(8300)]
def call(label,n,last,salt,alias=model,steps=6):
    ids=tokens[:n-1]+[last]
    resp=sonar._post(study.URL+"/v1/completions",dict(prompt=ids, model=alias, max_tokens=steps, cache_salt=salt, return_token_ids=True, add_special_tokens=False, seed=0, temperature=0, logprobs=5, return_tokens_as_token_ids=True, ignore_eos=True),180)
    (out/(label+'.json')).write_text(json.dumps(resp))
    c,=resp['choices']
    assert c['prompt_token_ids']==ids and len(c['token_ids'])==steps and resp['model']==alias
    return (c["token_ids"],c["logprobs"]["token_logprobs"],c["logprobs"]["top_logprobs"]),resp['usage']['prompt_tokens_details']['cached_tokens']
def salt():
    return secrets.token_hex(16)
def main():
    key=salt()
    a,miss=call('create',8201,103,key)
    assert miss==0
    z,h=call('control',8201,103,key)
    print("repeat",h,z==a)
    assert z==a and h==8192
    for i,n in enumerate([8199,8233,8193,8201,8220,8201]):
        ref,m=call('new'+str(i),n,116,salt())
        matched,h=call('hit'+str(i),n,116,key)
        print("length",n,h,matched==ref,flush=True)
        assert matched==ref and m==0
        if n!=8201:
            assert h<=n-128
        else:
            assert h==8192
    jobs=[(8201,103+j,model) for j in range(4)]
    jobs.extend([(8201,107,model+"-weightless"),(8201,108,model+"-looping")])
    refs=[call('reference'+str(i),n,last,salt(),alias)[0] for i,(n,last,alias) in enumerate(jobs)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures=[pool.submit(call,'parallel'+str(i),n,last,key,alias) for i,(n,last,alias) in enumerate(jobs)]
        values=[f.result() for f in futures]
    for i,((r,h),ref) in enumerate(zip(values,refs)):
        print("mixed",i,h,r==ref,r[0]==ref[0],flush=True)
    assert all(r==ref for ((r,h),ref) in zip(values,refs))
    assert values[-1][1]<=8201-128
    assert all(h==8192 for r,h in values[:4])
    longkey=salt()
    longout,m=call('generate',8201,111,longkey,steps=320)
    repeated,h=call('retired',8201,111,longkey,steps=320)
    print("retired",h,longout==repeated,flush=True)
    assert m==0 and longout==repeated
main()
