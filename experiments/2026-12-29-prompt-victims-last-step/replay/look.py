import sys, mix
d=mix.load(sys.argv[1])
for i,g in enumerate(d):
    a=[s.get("acc") for s in g["steps"]]; print(i,g["name"],g["n"],len(g["steps"]),sum(x for x in a if x),a[:6],g["steps"][0]["ids"][0].shape,g["steps"][min(1,len(a)-1)]["ids"][0].shape)
