"""What copies and waits on the GPU cost, and whether a blocked stream can block others. In the engine's image, GPU idle: gpu_waits.py

1. A copy from pinned to GPU memory by size and by the kind it is declared as, alone and beside a kernel that reads memory.
2. From a store by the CPU to a stream that waits for it, there and back.
3. From handing over a piece's copy to the first kernel behind it, with the wait queued after it (as the engine does) or before.
4. One stream waits for a flag. Which of 64 other streams can still copy, run a kernel and record an event? With a copy queued on
   the blocked stream as well. A stream that cannot shares a queue with the blocked one, and waiting for it would never end."""
import ctypes, os, statistics as st, time

import torch

from spark_ds41.expert_slots.cache import alloc_pinned_aligned

now = time.perf_counter_ns
device = torch.device("cuda", 0)
torch.zeros(1, device=device)
rt = ctypes.CDLL("libcudart.so.13", mode=ctypes.RTLD_GLOBAL)
drv = ctypes.CDLL("libcuda.so.1")
P, Z, U = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint
rt.cudaMemcpyAsync.argtypes = (P, P, Z, ctypes.c_int, P)
for name in ("cuStreamWaitValue32_v2", "cuStreamWriteValue32_v2"):
    getattr(drv, name).argtypes = (P, P, U, U)


def ok(code):
    assert code == 0, code


raw = lambda s: P(s.cuda_stream)
wait_value = lambda s, address, v: ok(drv.cuStreamWaitValue32_v2(raw(s), address, v, 0))  # GEQ
write_value = lambda s, address, v: ok(drv.cuStreamWriteValue32_v2(raw(s), address, v, 0))
copy = lambda s, dst, src, n, kind=1: ok(rt.cudaMemcpyAsync(P(dst), P(src), n, kind, raw(s)))
flags_t, _ = alloc_pinned_aligned((1024,), torch.int32, device=device)
flags_t.zero_()
flags = (ctypes.c_uint32 * 1024).from_address(flags_t.data_ptr())
at = lambda i: P(flags_t.data_ptr() + 4 * i)
N = 64 << 20
pinned, pinned_gpu = alloc_pinned_aligned((N,), torch.uint8, device=device)
gpu = torch.zeros(N, dtype=torch.uint8, device=device)
big = torch.ones(1 << 30, dtype=torch.uint8, device=device).view(torch.int64)
one = torch.zeros(1, device=device)
main, copies = torch.cuda.current_stream(), torch.cuda.Stream()
print("CUDA_DEVICE_MAX_CONNECTIONS", os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS"))

print("1. copies: us alone, GB/s, us beside a kernel")
for kind, label in ((1, "host to device"), (3, "device to device"), (4, "default")):
    for size in (64 << 10, 256 << 10, 1 << 20, 4 << 20, 11 << 20):
        row = []
        for beside in (False, True):
            got = []
            for _ in range(30):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                if beside:
                    big.sum()
                with torch.cuda.stream(copies):
                    a.record(); copy(copies, gpu.data_ptr(), pinned.data_ptr(), size, kind); b.record()
                torch.cuda.synchronize()
                got.append(a.elapsed_time(b) * 1e3)
            row.append(st.median(got))
        print(f"  {label:17s}{size >> 10:6d} KiB {row[0]:8.1f} {size / row[0] / 1e3:7.1f} {row[1]:8.1f}")
for size in (256 << 10, 1 << 20, 11 << 20):
    dst, src = gpu[:size].view(torch.int64), pinned_gpu[:size].view(torch.int64)
    got = []
    for i in range(30):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); torch.bitwise_or(src, 0, out=dst); b.record(); torch.cuda.synchronize()
        got.append(a.elapsed_time(b) * 1e3)
    print(f"  by a kernel      {size >> 10:6d} KiB {st.median(got):8.1f} {size / st.median(got) / 1e3:7.1f}")

print("2. CPU store to a waiting stream and back, us:", end=" ")
got = []
for i in range(1, 300):
    wait_value(main, at(0), i); write_value(main, at(1), i)
    time.sleep(0.0003)
    t0 = now(); flags[0] = i
    while flags[1] != i:
        pass
    got.append((now() - t0) / 1e3)
print(f"{st.median(got):.1f} (90% {st.quantiles(got, n=10)[8]:.1f})")

print("3. one piece of 1 MiB handed over to the end of a small kernel behind it, us on the CPU")
event = torch.cuda.Event()
for way in ("copy, record, wait, launch", "launched before, copy stream writes the flag", "launched before, CPU sees the copy end and stores", "no copy, CPU stores"):
    got = []
    for i in range(1000, 1200):
        early = not way.startswith("copy")
        if early:
            wait_value(main, at(2), i)
            one.add_(1); write_value(main, at(3), i)
            time.sleep(0.0002)
        t0 = now()
        if way != "no copy, CPU stores":
            copy(copies, gpu.data_ptr(), pinned.data_ptr(), 1 << 20)
        if way.startswith("copy,"):
            event.record(copies); main.wait_event(event); one.add_(1); write_value(main, at(3), i)
        elif "copy stream writes" in way:
            write_value(copies, at(2), i)
        elif "CPU sees" in way:
            event.record(copies)
            while not event.query():
                pass
            flags[2] = i
        else:
            flags[2] = i
        limit = now() + 10**9
        while flags[3] != i & 0xFFFFFFFF and now() < limit:
            pass
        assert flags[3] == i, f"{way}: stuck"
        got.append((now() - t0) / 1e3)
    flags[2] = 0; flags[3] = 0
    if got:
        print(f"  {way:52s}{st.median(got):7.1f} (90% {st.quantiles(got, n=10)[8]:.1f})")

print("4. streams that cannot finish while one waits for a flag")
streams = [torch.cuda.Stream() for _ in range(64)]
v = 10000
for queued in ("nothing else", "a kernel", "a kernel and a copy"):
    for blocked in (main, streams[0], streams[5]):
        v += 1
        wait_value(blocked, at(4), v)
        with torch.cuda.stream(blocked):
            if queued != "nothing else":
                one.add_(1)
            if queued.endswith("copy"):
                copy(blocked, gpu.data_ptr() + (32 << 20), pinned.data_ptr() + (32 << 20), 1 << 20)
        stuck = {}
        for work in ("event", "copy and event", "kernel and event"):
            events = []
            for i, s in enumerate(streams):
                if s is blocked:
                    continue
                e = torch.cuda.Event()
                if work.startswith("copy"):
                    copy(s, gpu.data_ptr() + (i << 16), pinned.data_ptr() + (i << 16), 1 << 16)
                if work.startswith("kernel"):
                    with torch.cuda.stream(s):
                        one.view(-1).clone()
                e.record(s)
                events.append((i, e))
            end = now() + 300_000_000
            while now() < end and not all(e.query() for _, e in events):
                time.sleep(0.001)
            stuck[work] = [i for i, e in events if not e.query()]
        flags[4] = v
        torch.cuda.synchronize()
        name = "main" if blocked is main else f"stream {streams.index(blocked)}"
        print(f"  {name} waits, behind it {queued}: " + "; ".join(f"{k}: {v_ if v_ else 'none'}" for k, v_ in stuck.items()))
