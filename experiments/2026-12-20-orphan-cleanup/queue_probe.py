"""#1417. Isolated CPU queue test. No access to production sockets or GPUs."""
from __future__ import annotations
import ast, copyreg, hashlib, io, ipaddress, json, logging, multiprocessing as mp
import os, pickle, select, signal, socket, sys, time, types, weakref
from pathlib import Path
from dataclasses import dataclass, field
from contextlib import contextmanager
import zmq
from zmq import Context, SUB, SUBSCRIBE, XPUB, XPUB_VERBOSE, IPV6
from zmq.utils.monitor import recv_monitor_message

ROOT = Path("/opt/spark-ds41f/candidate/vllm/vllm") if __file__ == "<stdin>" else Path(__file__).parent/"prepared/vllm"
QUEUE = ROOT/"distributed/device_communicators/shm_broadcast.py"
EXEC = ROOT/"v1/executor/multiproc_executor.py"
GRACE = 1.0
WINDOW = 2.0
CTX = mp.get_context("fork")
def emit(**kw):
    print(json.dumps(kw,sort_keys=True),flush=True)
for f,want in [(QUEUE,"9f9cc6f75c6c8769aeeaef9bfe1d602dc6522e1406602da51d111f5f8191635f"),
               (EXEC,"3d37e4b7b5ae49c7fd7af138a231223213bff29ba6413ea57ff267c08c1593e3")]:
    actual=hashlib.sha256(f.read_bytes()).hexdigest()
    emit(file=f.name,sha256=actual)
    assert actual==want
assert __debug__
emit(python=sys.version.split()[0],pyzmq=zmq.__version__,libzmq=zmq.zmq_version(),grace_s=GRACE,window_s=WINDOW)
# Extract intact definitions. Avoid importing GPU modules. Only plain tuples go over TCP.
logger=logging.getLogger("probe")
torch=types.SimpleNamespace(Tensor=type("UnusedTensor",(),{}))
def is_valid_ipv6_address(ip):
    return ipaddress.ip_address(ip).version==6
tree=ast.parse(QUEUE.read_bytes())
tree.body=[n for n in tree.body if getattr(n,"name",None) in {"Handle","MessageQueue","_close_zmq","_reduce_tensor"}]
assert len(tree.body)==4
exec(compile(tree,str(QUEUE),"exec"))

def writer(pipe):
    q=MessageQueue(3,0,connect_ip="127.0.0.1")
    pipe.send(q.export_handle())
    q.wait_until_ready()
    seq=0
    while True:
        q.enqueue(("probe",seq))
        pipe.send(seq)
        seq+=1
        pipe.recv()

def reader(pipe,handle,rank,monitor):
    q=MessageQueue.create_from_handle(handle,rank)
    if monitor:
        events=q.remote_socket.get_monitor_socket(events=zmq.EVENT_DISCONNECTED|zmq.EVENT_HANDSHAKE_SUCCEEDED)
        poll=zmq.Poller()
        poll.register(events,zmq.POLLIN)
        poll.register(q.remote_socket,zmq.POLLIN)
    q.wait_until_ready()
    assert q.dequeue(indefinite=True)==("probe",0)
    pipe.send(("received",0))
    until=None
    while True:
        if monitor:
            # Prototype only: external wrapper around the stock transport.
            timeout=None if until is None else max(0,int((until-time.monotonic())*1000)+1)
            ready=dict(poll.poll(timeout))
            if events in ready:
                event=recv_monitor_message(events)["event"]
                if event==zmq.EVENT_DISCONNECTED and until is None:
                    until=time.monotonic()+GRACE
                    pipe.send(("disconnect",time.monotonic()))
                elif event==zmq.EVENT_HANDSHAKE_SUCCEEDED and until is not None:
                    until=None
                    pipe.send(("reconnect",time.monotonic()))
            if until is not None and time.monotonic() >= until:
                pipe.send(("expired",time.monotonic()))
                # The queue's context finalizer only knows its own sockets.
                q.remote_socket.disable_monitor()
                events.close(linger=0)
                raise SystemExit(42)
            if q.remote_socket not in ready:
                continue
        payload=q.dequeue(indefinite=True)
        assert payload[0]=="probe"
        pipe.send(("received",payload[1]))

def relay(pipe,port):
    # One reader's private TCP path. Break only this path on command.
    listen=socket.socket()
    listen.bind(("127.0.0.1",0))
    listen.listen(5)
    pipe.send(listen.getsockname()[1])
    while True:
        client,_=listen.accept()
        with client, socket.create_connection(("127.0.0.1",port),timeout=3) as upstream:
            while True:
                ready,_,_=select.select([client,upstream,pipe],[],[])
                if pipe in ready:
                    cmd=pipe.recv()
                    break
                for src in ready:
                    b=src.recv(65536)
                    if not b:
                        return
                    (client if src is upstream else upstream).sendall(b)
        if cmd=="cut":
            listen.close()
            pipe.send("cut")
            return

def get(conn,timeout=6):
    if not conn.poll(timeout):
        raise TimeoutError("control timeout")
    return conn.recv()

def run(case):
    tasks=[]
    def start(func,*args):
        a,b=CTX.Pipe()
        p=CTX.Process(target=func,args=(b,*args))
        p.start()
        tasks.append((p,a))
        b.close()
        return p,a
    try:
        emit(case=case,stage="begin")
        w,wp=start(writer)
        handle=get(wp)
        links=case in ("transient","partition")
        if links:
            proxy,control=start(relay,int(handle.remote_subscribe_addr.rsplit(":",1)[1]))
            port=get(control)
        peers=[]
        for rank in range(1,4):
            h=pickle.loads(pickle.dumps(handle))
            if links and rank==1:
                h.remote_subscribe_addr="tcp://127.0.0.1:"+str(port)
            peers.append(start(reader,h,rank,case!="stock"))
        assert get(wp)==0
        assert [get(c) for p,c in peers]==[("received",0)]*3
        time.sleep(GRACE+0.15)
        assert w.is_alive() and all(p.is_alive() and not c.poll() for p,c in peers)
        wp.send("send")
        assert get(wp)==1
        assert [get(c) for p,c in peers]==[("received",1)]*3
        emit(case=case,stage="idle_control_passed",messages_per_reader=2)
        t=time.monotonic()
        if not links:
            w.kill()
            w.join(3)
            assert w.exitcode==-signal.SIGKILL
        else:
            control.send("reset" if case=="transient" else "cut")
        if case=="stock":
            time.sleep(WINDOW)
            alive=[p.is_alive() and not c.poll() for p,c in peers]
            emit(case=case,writer_exit=w.exitcode,readers_waiting=alive,elapsed_s=round(time.monotonic()-t,3))
            assert all(alive)
            return
        observed=peers[:1] if links else peers
        for p,c in observed:
            first=get(c)
            last=get(c)
            emit(case=case,event1=first[0],event2=last[0],writer_alive=w.is_alive(),
                 delay_ms=round((last[1]-t)*1000,2))
            assert first[0]=="disconnect"
            if case=="transient":
                assert last[0]=="reconnect"
            else:
                assert last[0]=="expired"
                p.join(3)
                emit(case=case,reader_exit=p.exitcode)
                assert p.exitcode==42
        if links:
            assert w.is_alive()
            if case=="transient":
                time.sleep(GRACE+0.2)
            wp.send("send")
            assert get(wp)==2
            intact=peers if case=="transient" else peers[1:]
            assert [get(c) for p,c in intact]==[("received",2)]*len(intact)
            emit(case=case,readers_receiving=len(intact),false_exit=case=="partition")
    finally:
        for p,c in tasks:
            if p.is_alive():
                p.terminate()
            p.join(1)
            if p.is_alive():
                p.kill()
                p.join(2)
            c.close()
        assert all(p.exitcode is not None for p,c in tasks)

for case in ("stock","monitored","transient","partition"):
    run(case)
    emit(case=case,stage="complete")
print("probe_complete",flush=True)
