#!/usr/bin/env python3
"""beside.py FOLDER LAYER:EXPERT   What does unpacking take from other kernels? In the image.

"alone": the same with no other kernels. One stream runs a train of kernels that each read 17.7 MB of GPU memory, as an expert's kernels do. A second one gets pieces of 1 MiB as the drive delivers
them, one expert every 1.1 ms: nothing, the plain copy of today, the copy and the prefix code's kernel, or that kernel straight from pinned memory."""
import os, sys, time
here = os.path.dirname(os.path.abspath(__file__)); source = open(here + "/unpack.py").read(); exec(source[: source.index("for limit in (12")])
limit = 12; cuda, function = compiled(limit); layer, expert = EXPERTS[0].split(":"); words, head, first, entries, plain = pack([f"layers.{layer}.ffn.experts.{expert}.{m}" for m in ("w1", "w3", "w2")], limit)
held = {place: [put(x) for x in (words, head, first)] for place, put in (("gpu", device), ("pinned", pinned))}; table = device(entries); out = torch.zeros(plain.nbytes, dtype=torch.uint8, device="cuda"); source = pinned(plain)
second = torch.cuda.Stream(priority=int(os.environ.get("PRIORITY", 0))); pieces = int(os.environ.get("PIECES", 17)); step = len(head) // pieces // 64 * 64; chunk = plain.nbytes // pieces; part = held["pinned"][0].numel() // pieces

def unpack(place, i):
    a, begin = held[place], i * step; count = len(head) - begin if i == pieces - 1 else step
    values = [ctypes.c_uint64(a[0].data_ptr()), ctypes.c_uint64(a[1].data_ptr() + 4 * begin), ctypes.c_uint64(a[2].data_ptr() + begin // 64 * 4), ctypes.c_uint64(table.data_ptr()), ctypes.c_uint64(out.data_ptr() + 128 * begin), ctypes.c_uint(count)]
    assert cuda.cuLaunchKernel(function, 48, 1, 1, 256, 1, 1, 0, ctypes.c_void_p(second.cuda_stream), (ctypes.c_void_p * 6)(*(ctypes.addressof(v) for v in values)), None) == 0

def piece(way, i):
    if way == "nothing": return
    with torch.cuda.stream(second):
        if way == "copy": out[i * chunk : (i + 1) * chunk].copy_(source[i * chunk : (i + 1) * chunk], non_blocking=True)
        if way == "copy and unpack": held["gpu"][0][i * part : (i + 1) * part].copy_(held["pinned"][0][i * part : (i + 1) * part], non_blocking=True); unpack("gpu", i)
        if way == "unpack from pinned memory": unpack("pinned", i)

data = [torch.randint(0, 255, (plain.nbytes // 4,), dtype=torch.int32, device="cuda") for _ in range(16)]; torch.cuda.synchronize()
for repeat in range(3):
    for way in ("nothing", "copy", "copy and unpack", "unpack from pinned memory"):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); a.record(); [data[i % 16].amax() for i in range(600 if repeat else 0)]; b.record(); began = time.perf_counter(); k = 0; late = 0.0; ends, delays = [], []
        while not b.query() if repeat else time.perf_counter() - began < 0.06:
            if ends and ends[0][1].query(): delays.append(time.perf_counter() - ends.pop(0)[0])
            wait = began + k * 1.1e-3 / pieces - time.perf_counter()
            if wait > 0: time.sleep(0) if wait > 2e-5 else None; continue
            late = max(late, -wait); piece(way, k % pieces); k += 1
            if k % pieces == 0 and way != "nothing": ends.append((time.perf_counter(), second.record_event()))
        second.synchronize(); print(f"{way:26} {'600 kernels in' if repeat else 'alone,'} {a.elapsed_time(b):7.2f} ms; {k / pieces:.0f} experts beside them, at most {late * 1e3:.2f} ms late" + (f"; an expert is there {np.median(delays) * 1e3:.3f} ms after its last piece (middle), {max(delays) * 1e3:.3f} at most, {len(ends)} not yet" if delays else ""), flush=True)
