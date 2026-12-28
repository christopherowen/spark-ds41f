# on the node: union of the prepare indexes joined with the code check
import json,glob,os,ast,collections,sys
C=os.path.expanduser('~/projects/spark-ds41f/cache/spark-ds41f/jit/tilelang/0.1.16_snapshot_3535ada26855650c2700b4ef74f8e3ba704fc258/linux-aarch64')
rows={r['key']:r for r in json.load(open(os.path.expanduser('~/mma-throughput/check.json')))}
byhash=collections.defaultdict(list)
import hashlib
files=sorted(glob.glob(C+'/prepare-index-*.json'),key=os.path.getmtime)
served={}
for f in files:
    for sig,e in json.load(open(f))['entries'].items(): served[e['cache_key']]=(sig,os.path.basename(f)[14:22])
out=[];missing=0
for key,(sig,idx) in served.items():
    p=f'{C}/kernels/{key}/device_kernel.cu'
    if key in rows: r=rows[key]
    else:
        try: h=hashlib.sha256(open(p).read().encode()).hexdigest()[:12]
        except OSError: missing+=1; continue
        r=next((x for x in rows.values() if x['config']==h),None)
        if r is None: continue
    s=ast.literal_eval(sig)
    out.append(dict(name=r['name'],config=r['config'],changed=r.get('changed'),bytes=r.get('bytes'),rs=r.get('registers_stack'),fn=s[1],args=s[2],kw=s[3],cfg=s[8],idx=idx))
json.dump(out,open(os.path.expanduser('~/mma-throughput/served.json'),'w'))
print(len(served),'served kernels,',len(out),'with a matrix multiply,',sum(bool(o['changed']) for o in out),'change; missing files',missing)
c=collections.defaultdict(lambda:[0,0,0])
for o in out:
    c[o['name']][0]+=1; c[o['name']][1]+=bool(o['changed']); c[o['name']][2]+= bool(o['rs'] and o['rs'][1][1]>o['rs'][0][1])
for n,v in sorted(c.items(),key=lambda x:-x[1][1]): print(f'{n:52s} configs {v[0]:4d} changed {v[1]:4d} more stack {v[2]}')
