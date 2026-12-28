"""One save of six blocks through the Python drive engine in a fresh process, beside a caller that polls for the result.

    spin.py RING_FILE [imported] [paused] [interval=SECONDS] [limit=SECONDS]

imported: the two packages that the engine asks are imported before the save; paused: the caller sleeps 1 ms between two polls;
interval: the interpreter's switch interval instead of 5 ms. Every 5 s the stacks of all threads go to stderr, from a thread that needs no
interpreter lock, so that looking does not wake anything."""
import ctypes, faulthandler, sys, threading, time
from collections import Counter

from spark_ds41.kv_offload.worker import _PortableRingEngine

args = dict(a.partition("=")[::2] for a in sys.argv[2:])
if "imported" in args:
    import spark_ds41.engram_rows.rows, spark_ds41.expert_slots.cache
if "interval" in args:
    sys.setswitchinterval(float(args["interval"]))
before = set(sys.modules)
print("already imported:", sorted(m for m in before if m in ("spark_ds41.expert_slots.cache", "spark_ds41.engram_rows.rows")), flush=True)
engine = _PortableRingEngine(sys.argv[1], 16, 8192, 12288, 7, True)
blocks = [ctypes.create_string_buffer(bytes([n + 1]) * 8192, 8192) for n in range(6)]
faulthandler.dump_traceback_later(5, repeat=True)
began, limit, polls, done = time.monotonic(), float(args.get("limit", 600)), 0, []
engine.submit(1, True, [ctypes.addressof(b) for b in blocks], [8192] * 6, range(6), [1] * 6, range(6))
while not done and time.monotonic() - began < limit:
    done = engine.poll_finished()
    polls += 1
    if "paused" in args:
        time.sleep(0.001)
took = time.monotonic() - began
faulthandler.cancel_dump_traceback_later()
[thread] = [t for t in threading.enumerate() if t.name.startswith("kv-nvme-sim")]
status = dict(line.split(":", 1) for line in open(f"/proc/self/task/{thread.native_id}/status") if ":" in line)
waits = int(status["voluntary_ctxt_switches"])
new = Counter(".".join(m.split(".")[:2]) if m.startswith("spark_ds41") else m.split(".")[0] for m in set(sys.modules) - before)
print(f"{' '.join(sys.argv[2:]) or 'plain'}: {'saved' if done and done[0].success else 'NOT DONE'} after {took:.3f} s, {polls} polls; the save's thread waited {waits} times, "
      f"{1000 * took / max(waits, 1):.2f} ms each; it imported {sum(new.values())} modules: {dict(new.most_common(12))}", flush=True)
sys.stdout.flush()
import os
os._exit(0)
