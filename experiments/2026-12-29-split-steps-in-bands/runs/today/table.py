import re,sys,collections
t=collections.defaultdict(dict)
for run,f in enumerate(sys.argv[1:]):
    for l in open(f):
        m=re.match(r"sparks=(\d) layer=\d+ rows=(\d+) turn=(\d) height=(\d+) experts=(\d+)\s+(\w+)\s+(\S+)\s+cold\s+([\d.]+) >\s+([\d.]+) us\s+([+-][\d.]+)%",l)
        if m:
            s,r,turn,h,e,arm,same,a,b,p=m.groups(); t[(int(s),int(r),int(h))].setdefault((run,arm),[]).append((float(p),same,float(a)))
for k,v in sorted(t.items()):
    print(k, " | ".join(f"{arm}{run+1}: "+" ".join(f"{x[0]:+.1f}" for x in v[(run,arm)])+f" ({sum(x[2] for x in v[(run,arm)])/len(v[(run,arm)]):.0f}us)" for run,arm in sorted(v)), {x[1] for vv in v.values() for x in vv})
