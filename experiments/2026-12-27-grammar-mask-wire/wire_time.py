#!/usr/bin/env python3
"""Times one step's grammar bitmask from the engine's queue to the other nodes.

It runs the serving image's own MessageQueue and GrammarOutput, with no engine and no GPU.
``head`` publishes to one local reader and to every ``reader`` node, one message each 150 ms
as a 32-stream step does. A reader answers with eight bytes once it holds the rebuilt bitmask,
so every time is read on the head's clock and includes one trip back.

  wire_time.py head BIND_IP CONTROL_IP PORT READERS OUT.json LABEL
  wire_time.py reader CONTROL_IP PORT NAME
"""

import json
import pickle
import statistics as st
import sys
import time

import numpy as np
import zmq

import spark_ds41  # noqa: F401  (installs the sparse wire format, as the engine does)
from vllm.distributed.device_communicators.shm_broadcast import MessageQueue
from vllm.v1.core.sched.output import GrammarOutput

WORDS = 4040  # 129,280 tokens
REPEATS = 40
PERIOD = 0.15


def bitmask(rows, constrained, distinct):
    """``rows`` rows of which the first ``constrained`` hold ``distinct`` different masks."""
    rng = np.random.default_rng(7)
    pool = rng.integers(0, 1 << 31, size=(max(1, distinct), WORDS), dtype=np.int32)
    out = np.full((rows, WORDS), -1, dtype=np.int32)
    for i in range(constrained):
        out[i] = pool[i % distinct]
    return out


# name: (rows, constrained rows). A step of 32 streams with a schema on each carried 191
# constrained rows of which 19 were distinct; ``x32-distinct`` is the size of those 19 alone.
PAYLOADS = {
    "x32-all-rows": (256, 191, 19),
    "x8-all-rows": (64, 48, 10),
    "x32-distinct": (256, 19, 19),
    "x32-no-rows": (256, 0, 1),
}


def head(bind_ip, control_ip, port, readers, out, label):
    context = zmq.Context()
    control = context.socket(zmq.ROUTER)
    control.bind(f"tcp://{control_ip}:{port}")
    queue = MessageQueue(int(readers), 0, connect_ip=bind_ip)
    handle = pickle.dumps(queue.export_handle())
    names = {}
    while len(names) < int(readers):
        who, _, name = control.recv_multipart()
        names[who] = name.decode()
        control.send_multipart([who, b"", handle])
    queue.wait_until_ready()
    results = []
    for _ in range(5):  # opens the TCP windows
        queue.enqueue(("warm", GrammarOutput(["r"], bitmask(256, 191, 19))))
        for _ in names:
            control.recv_multipart()
        time.sleep(PERIOD)
    for name, shape in PAYLOADS.items():
        payload = GrammarOutput([f"request-{i}" for i in range(32)], bitmask(*shape))
        enqueue, first, last = [], [], []
        for _ in range(REPEATS):
            start = time.perf_counter()
            queue.enqueue(("sample_tokens", payload))
            enqueue.append(1000 * (time.perf_counter() - start))
            acks = []
            for _ in names:
                control.recv_multipart()
                acks.append(1000 * (time.perf_counter() - start))
            first.append(min(acks))
            last.append(max(acks))
            time.sleep(max(0.0, PERIOD - (time.perf_counter() - start)))
        row = {
            "label": label, "payload": name, "readers": int(readers),
            "wire_bytes": len(pickle.dumps(payload, protocol=5)),
            "enqueue_ms": st.median(enqueue), "first_ms": st.median(first),
            "last_ms": st.median(last), "last_p10": sorted(last)[REPEATS // 10],
            "last_p90": sorted(last)[-REPEATS // 10],
        }
        results.append(row)
        print(f"{label:<14}{name:<14}{row['wire_bytes'] / 1e6:6.2f} MB a node  enqueue "
              f"{row['enqueue_ms']:6.2f}  first node {row['first_ms']:6.2f}  last node "
              f"{row['last_ms']:6.2f} ms (p10 {row['last_p10']:.2f}, p90 {row['last_p90']:.2f})",
              flush=True)
    queue.enqueue(("stop", None))
    time.sleep(1)
    with open(out, "w") as handle_:
        json.dump(results, handle_, indent=1)


def reader(control_ip, port, name):
    context = zmq.Context()
    control = context.socket(zmq.REQ)
    control.connect(f"tcp://{control_ip}:{port}")
    control.send(name.encode())
    queue = MessageQueue.create_from_handle(pickle.loads(control.recv()), 9)
    acks = context.socket(zmq.DEALER)
    acks.connect(f"tcp://{control_ip}:{port}")
    queue.wait_until_ready()
    while True:
        kind, payload = queue.dequeue(indefinite=True)
        if kind == "stop":
            return
        assert payload.grammar_bitmask.shape[1] == WORDS
        acks.send(b"ack-ack-")


if __name__ == "__main__":
    {"head": head, "reader": reader}[sys.argv[1]](*sys.argv[2:])
