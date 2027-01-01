"""Exercise the actual scheduler manager and distinguish saved-end retention from lookup identity."""
import runpy, statistics, time, gc, json
from spark_ds41.model.saved_ends import MAX_ENDS,SavedEnds
print("CAPACITY",MAX_ENDS,flush=True)
d=runpy.run_path("tests/v1/core/test_saved_ends.py")
Engine,words=d["Engine"],d["words"]
engine,opening,answer=Engine(num_blocks=4000),words(100),words(20,2)
chats=[opening+words(60,10+i) for i in range(30)]
chats.append(chats[0][:130]+[3]+chats[0][131:])
for chat in chats:engine.run(engine.request(chat,answer))
for chat in chats:
    assert engine.run(engine.request(chat+answer+words(40,3)))==[178]
probe=engine.request(chats[1][:130]+[3]+chats[1][131:])
print("fork",engine.run(probe),"floor",engine.cached_from[probe.request_id],flush=True)
for width in (120,231):
    e=Engine(num_blocks=20000)
    def chat(i):
        return [0]+[2001]*(width-31)+[i+10001]+[3001]*29
    for i in range(MAX_ENDS//2):
        e.run(e.request(chat(i),[14,15,16,17,18]))
    print("table",len(e.ends._ends),width,flush=True)
    assert len(e.ends._ends)==MAX_ENDS
    for name,p in (("shared",chat(10000)),("unrelated",[0]+[5001]*(width-1)),("short",[0]+[5001]*15),("retained",chat(12))):
        q=e.request(p)
        for _ in range(6):hit=e.ends.find(q)
        ts=[]
        for _ in range(2):
            gc.collect()
            times=[]
            for _ in range(60):
                start=time.perf_counter_ns()
                e.ends.find(q)
                times.append((time.perf_counter_ns()-start)/1000)
            ts.append(round(statistics.median(times),2))
        print(json.dumps(dict(width=width,case=name,us=ts,hit=hit[1] if hit else 0)),flush=True)
