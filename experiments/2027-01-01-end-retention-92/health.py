"""Health and per-board energy over the Sonar captures on local NVMe."""
import csv, hashlib, sys, json, socket
from pathlib import Path
for name in sys.argv[1:]:
    root=Path('startup')/name
    first,last=json.loads((root/'interval.json').read_text())
    log=(root/'engine.log').read_bytes()
    markers=[b' ERROR ',b'Traceback',b'EngineDeadError',b'CUDA error:',b'io_uring_submit failed',b'stay without memory',b'remain unmapped',b'slots unavailable',b'fell back to threads']
    errs={s.decode():log.count(s) for s in markers if s in log}
    rows=list(csv.DictReader((root/'board.csv').open()))
    ready=(root/'ready').stat().st_mtime
    live=[r for r in rows if float(r['time'])>=ready]
    a,b=[min(rows,key=lambda r:abs(float(r["time"])-t)) for t in (first,last)]
    assert all(abs(float(r["time"])-t)<0.6 for r,t in ((a,first),(b,last)))
    j=(int(b['board_mj'])-int(a['board_mj']))/1000
    assert j>0
    rec=dict(name=name,host=socket.gethostname(),live_min_gib=round(min(int(r['available_kib']) for r in live)/2**20,3),
       live_max_c=max(int(r['max_millic']) for r in live)/1000,live_swap_growth_mib=round((max(int(r['swap_used_kib']) for r in live)-int(live[0]['swap_used_kib']))/1024,2),
       board_j=j,engine_log_sha256=hashlib.sha256(log).hexdigest(),
       errors=errs,samples=len(live),duration=last-first)
    print(json.dumps(rec))
    assert not errs,errs
