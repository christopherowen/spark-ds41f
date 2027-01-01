"""Compare old/new searches with the same retained records. Run in the review checkout."""
from pathlib import Path
import statistics, sys, random, json, time, gc, platform
sys.path.insert(0,"experiments/2026-12-31-more-saved-ends")
import table
table.install_stand_ins()
new=table.load()
old=table.load(sys.argv[1])
assert new.MAX_ENDS==1024
print(platform.python_version(),platform.machine(),flush=True)
rng=random.Random(1553)
def summary(f, n=100):
    for _ in range(8): f()
    times=[]
    for _ in range(n):
        start=time.perf_counter_ns()
        f()
        times.append((time.perf_counter_ns()-start)/1000)
    return round(statistics.median(times),2)
for n in [120,231]:
    for limit in [256,1024]:
        new.MAX_ENDS=limit
        e=table.Engine(new)
        opening=[0]+[2001]*(n-31)
        def chat(i):
            return opening+[i+10001]+[3001]*29
        for i in range(limit//2):
            e.serve(e.request(table.Text(chat(i))), [14,15,16,17,18])
        assert len(e.ends._ends)==limit, (limit,len(e.ends._ends))
        cases={"shared":chat(10000), "unrelated":[0]+[5001]*(n-1),
               "short":[0]+[5001]*15,"retained":chat(12)}
        for name,ids in cases.items():
            request=e.request(table.Text(ids))
            a,b=(m.SavedEnds.find(e.ends,request) for m in (old,new))
            assert a==b
            gc.collect()
            clocks=[]
            for m in (old,new,new,old):
                clocks.append(summary(lambda:m.SavedEnds.find(e.ends,request),60))
            print(json.dumps(dict(length=n,limit=limit,name=name,low=next(iter(e.ends._by_key.values()))[0].low,
              abba_us=clocks,start=b[1] if b else 0)),flush=True)
