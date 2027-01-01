"""Report device-paired decode changes with controls kept by machine."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

def interval(values):
    n=len(values)
    result={'changes_pct':values,'mean_pct':mean(values)}
    if 2 <= n <= 6:
        t=[0,0,12.7062,4.3027,3.1824,2.7764,2.5706][n]
        half=t*stdev(values)/math.sqrt(n)
        result['ci95_pct']=[mean(values)-half,mean(values)+half]
    return result

def relative(a,b):
    return (b/a-1)*100

def metric(rows):
    return 255*len(rows)/sum(r['last']-r['first'] for r in rows) if rows else None

def matched(a,b,group):
    pairs=[(x,y) for x,y in zip(a['rows'],b['rows'],strict=True)
           if x['group']=='one-'+group and x['draft']==y['draft']
           and x['tokens']==y['tokens'] and x['sha']==y['sha']]
    if not pairs:return dict(n=0)
    x,y=zip(*pairs)
    return dict(n=len(x),a=metric(x),b=metric(y),pct=relative(metric(x),metric(y)))

def compare(a,b,group):
    rates=lambda r:r['metrics'][group]
    changes=[]
    for x in a:
        for y in b:
            changes.append(dict(first=x['run'],second=y['run'],
              pct=relative(rates(x)['tok_s'],rates(y)['tok_s']),matched=matched(x,y,group)))
    return dict(a=[rates(x)['tok_s'] for x in a],b=[rates(y)['tok_s'] for y in b],
                decode_pct=relative(mean(rates(x)['tok_s'] for x in a),mean(rates(y)['tok_s'] for y in b)),
                first_pct=relative(mean(rates(x)['mean_first_ms'] for x in a),mean(rates(y)['mean_first_ms'] for y in b)),
                active_pct=relative(mean(rates(x)['active_s'] for x in a),mean(rates(y)['active_s'] for y in b)),
                all_pairings=changes)

def summarize(data,stage='sample'):
    arms=defaultdict(lambda:defaultdict(list))
    reference=None
    changes={}
    launches=set()
    incomplete=[]
    for r in data:
        if not r['finished'] or stage not in r:
            incomplete.append(r['run'])
            continue
        x=r[stage]
        assert x['container'] not in launches
        launches.add(x['container'])
        name=x['host']+'-'+r['run']
        assert len(x['rows'])==22
        if reference is None:reference=x
        assert all(x[k]==reference[k] for k in ['pin','model','profile','image'])
        diff={k:[i for i,(l,m) in enumerate(zip(reference['rows'],x['rows'],strict=True),1)
                 if l[k]!=m[k]] for k in ['group','tokens','sha','draft']}
        if any(diff.values()):changes[name]=diff
        arms[r['conditions']['arm']][x['host']].append(dict(**x,run=r['run']))
    metrics={}
    for arm,machines in arms.items():
        metrics[arm]={}
        for group in ['prose','code']:
            rate={h:[r['metrics'][group]['tok_s'] for r in v] for h,v in machines.items()}
            ranges={h:100*(max(xs)-min(xs))/mean(xs) for h,xs in rate.items() if len(xs)>1}
            metrics[arm][group]=dict(by_host=rate,host_mean=mean(mean(v) for v in rate.values()),
                                     repeat_ranges_pct=ranges)
    contrasts={}
    for left,right in [('base','ids'),('base','off'),('base','both'),('ids','both'),('ids','draft'),
                       ('base','trim'),('r8fast','trim'),('base','r8fast'),('r8fast','mappedfast'),('mappedfast','drainfast'),('r8fast','drainfast'),('base','mappedfast'),('base','drainfast'),('base','r8'),('r8','mapped'),('mapped','drain'),('r8','drain'),('base','mapped'),('base','drain'),('safe','r8'),('base','safe'),('safe','owner'),('owner','worker'),('safe','worker'),
                       ('safe','w2'),('w2','direct'),('safe','direct')]:
        hosts=sorted(arms[left].keys() & arms[right].keys())
        if not hosts:continue
        output=contrasts[left+'-'+right]={}
        for g in ['prose','code']:
            by_host={h:compare(arms[left][h],arms[right][h],g) for h in hosts}
            output[g]=dict(hosts=by_host,**interval([x['decode_pct'] for x in by_host.values()]))
    after={}
    for r in data:
        if not (r['finished'] and 'post' in r and 'sample' in r):continue
        x,y=r['sample'],r['post']
        assert all(x[k]==y[k] for k in ['pin','model','profile','image','container','revision'])
        assert len(y['rows'])==len(x['rows'])==22
        after[x['host']+'-'+r['run']]={
          'diff':{k:[i for i,(l,m) in enumerate(zip(x['rows'],y['rows'],strict=True),1)
                    if l[k]!=m[k]] for k in ['group','tokens','sha','draft']},
          'before_after':{k:compare([dict(x,run=r['run']+'/sample')],[dict(y,run=r['run']+'/post')],k) for k in ('prose','code')}}
    return dict(stage=stage,boots=len(launches),after_prefill=after,unavailable=incomplete,
                compared_to=reference['container'] if reference else None,
                differences=changes,rates=metrics,paired=contrasts)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('receipts',nargs='+',type=Path)
    p.add_argument('--stage',choices=['sample','post'],default='sample')
    args=p.parse_args()
    data=[json.loads(line) for path in args.receipts for line in path.read_text().splitlines()]
    print(json.dumps(summarize(data,args.stage),indent=2,allow_nan=False))
