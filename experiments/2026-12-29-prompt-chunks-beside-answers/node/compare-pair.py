import json,sys
a,b=[json.load(open(p))["groups"] for p in sys.argv[1:3]]
for x,y in zip(a,b):
    f=lambda k: f"{x[k]:7.2f} {y[k]:7.2f} {100*(x[k]/y[k]-1) if y[k] else 0:+6.1f}%"
    print(f"{x['name']:7} ttft {f('ttft')}   tps {f('tps')}   gb_first {f('gb_first')}   gb_decode {f('gb_decode')}")
