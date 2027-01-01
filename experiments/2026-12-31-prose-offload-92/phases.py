"""Extract cold/warm phases only, with one digest per engine log."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

def phases(d):
    p=next((d/q for q in ["sample/engine.txt","cache-engine.txt","failed-engine.txt","engine.log"] if (d/q).is_file()),None)
    if not p:return {"name":d.name}
    text=p.read_text(errors="replace")
    matches=lambda pat: re.findall(pat,text)
    rows=matches(r"TileLang warm index: (\d+) fast-loaded, (\d+) compiled/missed \((\w+)\) in ([\d.]+) s")
    shares=matches(r"(\d+) of (\d+) kernels came from other ranks, (\d+) differed here, ([\d.]+) MiB")
    workers=matches(r"(\d+) of (\d+) kernels left, (\d+) worker")
    warn=["fell back to threads","Traceback"," ERROR ","EngineDeadError","CUDA error:","remain unmapped","stay without memory","slots unavailable","io_uring_submit failed","after freeze"]
    log=dict(buffer_warnings=dict(Counter(matches(r"`([A-Za-z0-9_]+)` is read before anything writes it"))),
        late_compiles=[line[:245] for line in text.split("TileLang calls and the registry's other kernels in ")[1:] for line in line.splitlines() if any(pattern in line for pattern in ["JIT compilation detected","compiled/missed","jit_monitor.py","process compile:"])],
        sha=hashlib.sha256(p.read_bytes()).hexdigest(),name=d.name,
        weights_s=list(map(float,matches(r"Loading weights took ([\d.]+) seconds"))),
        loading_s=list(map(float,matches(r"Model loading took .*? memory and ([\d.]+) seconds"))),
        kernels_s=list(map(float,matches(r"Prepared \d+ TileLang calls and the registry.s other kernels in ([\d.]+) s"))),
        phases=[[int(h),int(m),backend,float(s)] for h,m,backend,s in rows],
        shared=[[int(h),int(m),int(f),float(mb)] for h,m,f,mb in shares],
        pools=[list(map(int,w)) for w in workers],
        flags={w:text.count(w) for w in warn if w in text})
    if (d/'ready.time').is_file():
        log['ready_s']=float((d/'ready.time').read_text())-float((d/'start.time').read_text())
    if (d/'board.csv').is_file():
        import csv
        with (d/'board.csv').open() as f: samples=list(csv.DictReader(f))
        ready=(d/'ready').stat().st_mtime if (d/'ready').exists() else 0
        import datetime
        stamped=matches(r"(?m)^(\d{4}-\d\d-\d\dT[0-9:.]+Z) ")
        if stamped: first=datetime.datetime.fromisoformat(stamped[0]).timestamp()
        else:first=None
        log['first_log']=first
        log['ready']=ready
        for key,sel in [('engine',lambda t:first and first<=t<ready),('startup',lambda t:t<ready),('serve',lambda t:t>=ready)]:
            group=[s for s in samples if sel(float(s['time']))]
            if not group:continue
            val=lambda k:[int(s[k]) for s in group]
            mj=val('board_mj')
            assert all(x<=y for x,y in zip(mj,mj[1:]))
            log[key]=dict(start=float(group[0]['time']),elapsed=float(group[-1]['time'])-float(group[0]['time']),
                         low_gib=min(val('available_kib'))/2**20,swap_mib=max(val('swap_used_kib'))/1024,
                         board_j=(mj[-1]-mj[0])/1000,peak_c=max(val("max_millic"))/1000,n=len(mj))
    return log
if __name__=="__main__":
    for d in sys.argv[1:]:print(json.dumps(phases(Path(d))))
