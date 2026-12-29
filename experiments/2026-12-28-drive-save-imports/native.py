"""Saves and loads through the native drive engine, which servers use, in a fresh process, beside a caller that polls without a pause.

    native.py RING_FILE READ_FILE

First alone, then while experts are read, as the engine sees it: its demand flag is set all the time (the worst case) or 1 ms in every 2, and four threads read
512 KiB pieces of READ_FILE from the drive, without the page cache, all the time. A second process makes the flag and the reads; no expert pool runs.
Each case: 32 blocks of the size one Spark uses, saved and read back into other blocks, 40 times or for 25 s. Every block is compared. Stops at 100 s with all stacks."""
import array, ctypes, faulthandler, mmap, os, statistics, subprocess, sys, time

import torch
from spark_ds41.kv_offload.spec import NVMeLoadStoreSpec
from spark_ds41.kv_offload.worker import SparkNVMeOffloadingWorker
from vllm.v1.kv_offload.base import CanonicalKVCaches, CanonicalKVCacheRef, CanonicalKVCacheTensor, DevicePointers

faulthandler.dump_traceback_later(100, exit=True)
asked = ("spark_ds41.expert_slots.cache", "spark_ds41.engram_rows.rows")
print("imported before the engine is made:", [m for m in asked if m in sys.modules], flush=True)
SIZE, COUNT = 227840, 32
memory = torch.zeros((3 * COUNT, SIZE), dtype=torch.uint8, device="cuda")
caches = CanonicalKVCaches(tensors=[CanonicalKVCacheTensor(memory, SIZE)], group_data_refs=[[CanonicalKVCacheRef(0, SIZE)]])
began = time.monotonic()
worker = SparkNVMeOffloadingWorker(caches, sys.argv[1], 4 * COUNT, 7)
print(f"{type(worker._engine).__name__} made in {time.monotonic() - began:.3f} s; imported then:", [m for m in asked if m in sys.modules], flush=True)


# The other process: it reads and sets the flag, so that it needs nothing from this one's interpreter lock. shared: flag, mode (0 ends it), pieces read.
OTHER = """
import ctypes, mmap, os, random, sys, threading, time
fd = os.open(sys.argv[1], os.O_RDWR)
shared = (ctypes.c_uint32 * 3).from_buffer(mmap.mmap(fd, 4096))
def read():
    file, size, buffer = os.open(sys.argv[2], os.O_RDONLY | os.O_DIRECT), os.path.getsize(sys.argv[2]), mmap.mmap(-1, 1 << 19)
    while shared[1]:
        if shared[1] == 1:
            time.sleep(0.001)
        else:
            os.preadv(file, [buffer], random.randrange(size >> 19) << 19)
            shared[2] += 1
for _ in range(4):
    threading.Thread(target=read, daemon=True).start()
while shared[1]:
    shared[0] = {1: 0, 2: shared[0] ^ 1, 3: 1}.get(shared[1], 0)
    time.sleep(0.001)
"""
path = sys.argv[1] + ".flag"
with open(path, "wb") as f:
    f.write(bytes(4096))
shared = (ctypes.c_uint32 * 3).from_buffer(mmap.mmap(os.open(path, os.O_RDWR), 4096))
shared[1] = 1
other = subprocess.Popen([sys.executable, "-c", OTHER, path, sys.argv[2]])


def go(job, submit, first, spec):
    base = memory.data_ptr()
    where = DevicePointers(ptrs=array.array("Q", (base + (first + i) * SIZE for i in range(COUNT))), sizes=array.array("Q", [SIZE] * COUNT),
                           group_block_counts=(COUNT,), group_data_ref_counts=(1,), block_indices=(0,))
    began = time.monotonic()
    assert submit(job, where, spec) if submit == worker.submit_store else submit(job, spec, where)
    while not (done := worker.get_finished()):
        pass
    [result] = done
    assert result.job_id == job and result.success
    return 1000 * (time.monotonic() - began)


job, wrong = 0, 0
for mode in ("alone", "blinking", "always reading"):
    worker._engine.set_expert_demand_flag(ctypes.addressof(shared) if mode != "alone" else 0)
    shared[1], shared[2] = {"alone": 1, "blinking": 2, "always reading": 3}[mode], 0
    time.sleep(0.1)
    saves, loads, start = [], [], time.monotonic()
    for n in range(40):
        if time.monotonic() - start > 25:
            break
        memory[:COUNT] = torch.randint(0, 256, (COUNT, 1), dtype=torch.uint8, device="cuda")
        job += 2
        slots = [(n % 3) * COUNT + i for i in range(COUNT)]
        spec = NVMeLoadStoreSpec(slots, [job] * COUNT, [job * 100 + i for i in range(COUNT)], 7)
        saves.append(go(job, worker.submit_store, 0, spec))
        loads.append(go(job + 1, worker.submit_load, COUNT, spec))
        wrong += int((memory[:COUNT] != memory[COUNT:2 * COUNT]).any())
    took = time.monotonic() - start
    show = lambda ms: f"first {ms[0]:.1f}, median {statistics.median(ms):.1f}, longest {max(ms):.1f} ms"
    print(f"{mode}: {len(saves)} saves ({show(saves)}), {len(loads)} loads ({show(loads)}); {shared[2] * 0.5 / 1024 / took:.1f} GiB/s read beside them", flush=True)
worker._engine.set_expert_demand_flag(0)
worker.shutdown()
shared[1] = 0
other.wait(10)
print(f"{job // 2} rounds, {wrong} with a wrong block; closed", flush=True)
os._exit(0)
