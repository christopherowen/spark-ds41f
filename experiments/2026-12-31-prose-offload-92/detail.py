"""Preserve ready and failed TP1 captures from a local experimental run directory."""
import csv
import hashlib
import re
import json
from pathlib import Path
import statistics as stats
import sys

def describe(xs):
    if not xs: return None
    return dict(n=len(xs),lo=min(xs),mean=stats.mean(xs),hi=max(xs))

def digest(p):
    with p.open('rb') as f:
        return {'size':p.stat().st_size, 'sha256':hashlib.file_digest(f,'sha256').hexdigest()}

def group(rows,label):
    span=sum(r['last']-r['first'] for r in rows)
    first=[r['first'] for r in rows]
    n=len(rows)
    drafts,verified,accept=map(sum,zip(*(r['draft'] for r in rows)))
    return dict(intervals=n*255,decode_s=span,tok_s=255*n/span,active_s=span+sum(first),
        full_tps=256*n/(span+sum(first)),mean_first_ms=stats.mean(first)*1000,
        median_first_ms=stats.median(first)*1000,max_first_ms=max(first)*1000,
        draft_steps=drafts,verified=verified,accepted=accept,
        acceptance=accept/verified if verified else None,ms_per_interval=span*1000/(n*255))

def summary(d):
    def when(name):
        p=d/(name+'.time')
        return float(p.read_text()) if p.is_file() else None
    def load(f):
        p=d/f
        return json.loads(p.read_text()) if p.is_file() else None
    info=dict(run=d.name,conditions=load('conditions.json'),finished=bool(when('done')),
        times={p.stem:float(p.read_text()) for p in d.glob('*.time')},
        logs={str(p.relative_to(d)):digest(p) for pattern in [
            '*.txt','*.csv','*.jsonl','sample/engine.txt','sample/client*.json','post/client*.json',
            'post/engine.txt','prefill/bench.json'] for p in sorted(d.glob(pattern))})
    if (d/'start.txt').is_file():info['startup_warnings']=[x[:260] for x in (d/'start.txt').read_text(errors='replace').splitlines() if x.startswith('WARN:')]
    if not info["finished"]:
        info["flags"]=[]
        for filename in ('failed-engine.txt','sample/engine.txt','post/engine.txt','cache-engine.txt'):
            path=d/filename
            if not path.is_file():continue
            for line in path.open(errors="replace"):
                if any(k in line for k in ("Traceback"," ERROR ","EngineDeadError","io_uring_submit failed","CUDA error:","remain unmapped","stay without memory","slots unavailable")):
                    info['flags'].append([filename,line.strip()[:360]])
        if (d/"prefill/bench.json").is_file() and info["flags"]:
            info["flag_count"]=len(info["flags"])
            info["flags"]=[x for x in info["flags"] if "CUDA error:" in x[1] or "EngineCore encountered a fatal error" in x[1] or "slots stay without memory" in x[1]][:4]
        info["partial"]={}
        for stage in ("sample","post"):
            client=load(stage+'/client.json')
            if not client: continue
            info['partial'][stage]=[dict(sha=x.get('text_sha256'),first=x.get('first_s'),last=x.get('last_s'),ok=x.get('ok'),group=x.get('group'),tokens=x.get('completion_tokens')) for x in client['records']]
    if not (d/'health.csv').exists():return info
    with (d/'health.csv').open() as f: samples=list(csv.DictReader(f))
    if not samples:return info
    info['peak_temp_c']=max(int(s['max_millic']) for s in samples)/1000
    info['swap_delta_kib']=max(int(s['swap_used_kib']) for s in samples)-int(samples[0]['swap_used_kib'])
    info['min_available_gib']=min(int(s['available_kib']) for s in samples)/2**20
    if when('ready'):
        info['startup_s']=when('ready')-when('start')
        info['startup_low_gib']=min(int(s['available_kib']) for s in samples if float(s['time'])<=when('ready'))/2**20
    if (d/"energy.jsonl").exists():
        readings={k:(utc,mj) for k,utc,mj in map(json.loads,(d/"energy.jsonl").read_text().splitlines())}
        info['board_energy']={}
        for prefix in ('cache','prefill','sample','post'):
            if prefix+'-end' not in readings:continue
            t0,e0=readings[prefix+'-begin']
            t1,e1=readings[prefix+'-end']
            assert t1>t0 and e1>e0
            info['board_energy'][prefix]=dict(seconds=t1-t0,joules=(e1-e0)/1e3,watts=(e1-e0)/1e3/(t1-t0))
    for dest in ['sample','post']:
        result=load(dest+'.json')
        if not result:continue
        info[dest]=result
        assert info['conditions']['revision']==result['revision']
        assert result['image']==info['conditions']['digest']
        if dest in info.get('board_energy',{}):
            result["board_j_per_generated_token"]=info["board_energy"][dest]["joules"]/(22*256)
        result['metrics']={g:group([r for r in result['rows'] if r['group']=='one-'+g],g) for g in ['prose','code']}
        during=[s for s in samples if when(dest+'-begin')<=float(s['time'])<=when(dest+'-end')]
        gpu=d.parent.parent/'gpu-power.csv'
        if gpu.exists():
            with gpu.open() as f:
                readings=[r for r in csv.DictReader(f) if when(dest+'-begin')<=float(r['utc_seconds'])<=when(dest+'-end')]
            if len(readings)>=5:
                watts=[float(r['gpu_w']) for r in readings]
                result['gpu_watts']=describe(watts)
                result['gpu_temp_c']=describe([int(r['gpu_c']) for r in readings])
                result['gpu_j_per_generated_token']=stats.mean(watts)*(when(dest+'-end')-when(dest+'-begin'))/(22*256)
        power=[int(s['system_microwatts'])/1e6 for s in during if s['system_microwatts']]
        if len(power)>=5 and len(power)==len(during):
            result['capture_watts']=describe(power)
            result['capture_j_per_generated_token']=stats.mean(power)*(when(dest+'-end')-when(dest+'-begin'))/(22*256)
    if (bench:=load("prefill/bench.json")) is not None:
        assert bench['identity']['client_commit']==info['conditions']['revision']
        output=(d/'prefill.txt').read_text()
        info['prefill']=dict(aborted=bench.get('aborted'),memory=bench['memory'],
            thermal=bench['thermal'],discarded=len(bench.get('discarded_samples',[])),
            started=bench['started_utc'],finished=bench['finished_utc'],
            workload={k:bench['workload'][k] for k in ('seed','prefill_sizes','prefill_text','prefill_repeats')},
            rates=[list(map(int,p)) for p in re.findall(r'prefill (\d+): (\d+) tok/s',output)])
        if not bench.get('aborted'):
            info['prefill']['suites']=bench['suites']
        failed=d/'failed-engine.txt'
        path=failed if failed.is_file() else d/'post/engine.txt'
        if path.is_file():
            trace=path.read_text(errors='replace')
            info['prefill']['steps']=re.findall(r'\[step_memory\] ([^\r\n]+)',trace)
            info['prefill']['lengths']=re.findall(r'prompt_token_ids_len=(\d+)',trace)
    for k in ['tiles','progress']:
        if (d/(k+'.txt')).is_file() and (d/(k+'.txt')).stat().st_size:
            try:info[k]=load(k+'.txt')
            except ValueError:info[k]='review log'
    return info
if __name__=='__main__':
    for name in sys.argv[1:]:
        d=Path(name)
        print(json.dumps(summary(d),allow_nan=False))
