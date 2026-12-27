#!/usr/bin/env python3
"""short.py OUT.jsonl: does the fix keep very short exact-copy replies right? Chat requests to a served 1214."""
import json, urllib.request, concurrent.futures as cf
def post(b):
    r=urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"})
    return json.load(urllib.request.urlopen(r,timeout=300))
asks=[('Output {"ok":true}','{"ok":true}'),('Return exactly {"ok":true}.','{"ok":true}'),('Reply with only this JSON: {"ok":true}','{"ok":true}'),
('Output {"status":"done"}','{"status":"done"}'),('Output {"count":3}','{"count":3}'),('Output [1,2,3]','[1,2,3]'),
('Output {"name":"Ann","age":30}','{"name":"Ann","age":30}'),('Repeat exactly: a = b + 1','a = b + 1')]
jobs=[(sysm,a,want,seed) for sysm in (None,"You are a helpful assistant.") for a,want in asks for seed in (0,1,2)]
def run(j):
    s,a,want,seed=j
    m=([{"role":"system","content":s}] if s else [])+[{"role":"user","content":a}]
    c=post({"model":"deepseek-v4.1-flash","messages":m,"max_tokens":24,"temperature":0 if seed==0 else 1.0,"seed":seed,"chat_template_kwargs":{"thinking":False}})
    t=c["choices"][0]["message"]["content"]; k=c["usage"].get("sink_rejection") or {}
    return {"kind":"short","system":bool(s),"ask":a,"seed":seed,"prompt_tokens":c["usage"]["prompt_tokens"],"text":t,"want":want,"sink":k}
import sys
with cf.ThreadPoolExecutor(4) as ex, open(sys.argv[1],"w") as f:
    rows=list(ex.map(run,jobs))
    for r in rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")
ev=[r for r in rows if any(r["sink"].values())]
norm=lambda t:t.replace(" ","").replace("\n","").replace("```json","").replace("```","")
print(len(rows),"replies; stepped in on",len(ev),"; of those wrong",sum(norm(r["want"]) not in norm(r["text"]) for r in ev),"; wrong without it",sum(norm(r["want"]) not in norm(r["text"]) for r in rows if r not in ev))
for r in ev[:14]: print(r["system"],r["prompt_tokens"],r["seed"],repr(r["ask"]),"->",repr(r["text"]),{k:v for k,v in r["sink"].items() if v})
