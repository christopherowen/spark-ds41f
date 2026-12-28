"""pairs.py REFERENCE[,REFERENCE] BOOT...: decode time per request against the mean of the references, in percent, with its standard error."""
import json, os, statistics as st, sys
R=os.path.dirname(os.path.abspath(__file__))+'/runs/dgx2/'
load=lambda a: json.load(open(R+a+'/client.json'))['groups']
refs=[load(a) for a in sys.argv[1].split(',')]
def took(g): return g['last']-min(r['first'] for r in g['requests'])
for a in sys.argv[2:]:
    b=load(a); print(a)
    for kind in ('straight','four','mid','long'):
        d=[100*(took(y)/st.mean(took(x[i]) for x in refs)-1) for i,y in enumerate(b) if y['name'].startswith(kind)]
        t=[100*(y['ttft']/st.mean(x[i]['ttft'] for x in refs)-1) for i,y in enumerate(b) if y['name'].startswith(kind)]
        se=lambda v: st.stdev(v)/len(v)**.5
        print(f'  {kind:9s} decode time {st.mean(d):+.2f}% +- {se(d):.2f}   first token {st.mean(t):+.2f}% +- {se(t):.2f}   n={len(d)}')
