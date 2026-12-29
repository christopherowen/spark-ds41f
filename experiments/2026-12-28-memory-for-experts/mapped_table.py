"""usage: mapped_table.py SNAPSHOT_DIR

Whether the GPU can look token rows up in a read-only mapping of the checkpoint file, and
what that costs: rows already in the page cache against the packed table in GPU memory,
rows that are not in the page cache, and rows the CPU fetched ahead. Every lookup is
compared with the file's bytes."""
import ctypes
import json
import mmap
import os
import random
import sys
import time
import zlib

import torch

from cuda.bindings import driver
from spark_ds41.direct_io.weight_transfer import safetensors_file_sources
from spark_ds41.tilelang import embedding

root = sys.argv[1]
index = json.load(open(f"{root}/model.safetensors.index.json"))["weight_map"]
name = next(n for n in ("embed.weight", "model.embed_tokens.weight", "embed_tokens.weight") if n in index)
source = safetensors_file_sources(f"{root}/{index[name]}")[name]
rows, width = source.shape
row_bytes = 2 * width
print("table", name, source.shape, source.dtype, "offset", source.offset, "mod 16:", source.offset % 16, "mod 4096:", source.offset % 4096)
torch.cuda.init()
torch.zeros(1, device="cuda")
for attribute in ("PAGEABLE_MEMORY_ACCESS", "PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES", "CONCURRENT_MANAGED_ACCESS"):
    print(attribute, driver.cuDeviceGetAttribute(getattr(driver.CUdevice_attribute, "CU_DEVICE_ATTRIBUTE_" + attribute), 0)[1])

fd = os.open(source.path, os.O_RDONLY)
PAGE = mmap.PAGESIZE
SPAN = -(-(row_bytes + PAGE - 1) // PAGE) * PAGE  # the pages a row can lie in
start = source.offset // PAGE * PAGE
length = source.offset - start + rows * row_bytes
view = mmap.mmap(fd, length, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ, offset=start)
view.madvise(mmap.MADV_RANDOM)
libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype = ctypes.c_void_p
address = ctypes.c_void_p()
buffer = torch.frombuffer(view, dtype=torch.uint8)
base = buffer.data_ptr() + source.offset - start
assert base % 16 == 0, f"row start is {base % 16} mod 16"


def on_gpu(pointer, shape, dtype):
    nbytes = shape[0] * shape[1] * dtype.itemsize
    device = torch.device("cuda", 0)
    storage = torch._C._construct_storage_from_data_pointer(pointer, device, nbytes)
    return torch.empty(0, dtype=dtype, device=device).set_(storage, 0, shape, (shape[1], 1))


table = on_gpu(base, (rows, width), torch.bfloat16)


def drop():
    """Take every page of the table out of the page cache."""
    view.madvise(mmap.MADV_DONTNEED)
    os.posix_fadvise(fd, start, length, os.POSIX_FADV_DONTNEED)


def cached_mib():
    vector = (ctypes.c_ubyte * ((length + PAGE - 1) // PAGE))()
    libc.mincore(ctypes.c_void_p(buffer.data_ptr()), ctypes.c_size_t(length), vector)
    return sum(v & 1 for v in bytes(vector)) * PAGE / 2**20


def lookup(ids, weight):
    out = torch.empty((len(ids), width), dtype=torch.bfloat16, device="cuda")
    gpu_ids = torch.tensor(ids, dtype=torch.int32, device="cuda")
    torch.cuda.synchronize()
    t = time.perf_counter()
    embedding.vocab_embedding(gpu_ids, weight, out, 0, rows, 0, rows, rows)
    torch.cuda.synchronize()
    return out, (time.perf_counter() - t) * 1e6


def right(out, ids):
    want = b"".join(os.pread(fd, row_bytes, source.offset + i * row_bytes) for i in ids)
    return out.view(torch.uint8).cpu().numpy().tobytes() == want


def spread(values):
    values = sorted(values)
    return f"median {values[len(values) // 2]:.0f} us, slowest {values[-1]:.0f} us"


print("cached now", round(cached_mib()), "MiB")
rng = random.Random(1)
resident = torch.empty((rows, width), dtype=torch.bfloat16, device="cuda")
for n in (1, 5, 80, 4096):
    lookup([rng.randrange(rows) for _ in range(n)], resident)
print("GPU memory:")
for n in (1, 5, 80, 4096):
    print(f"  {n} rows:", spread([lookup([rng.randrange(rows) for _ in range(n)], resident)[1] for _ in range(20)]))
del resident
torch.cuda.empty_cache()

print("not in the page cache:", flush=True)
for n in (1, 5, 80, 1024):
    drop()
    times, good = [], True
    for _ in range(20 if n < 1024 else 3):
        ids = [rng.randrange(rows) for _ in range(n)]
        out, us = lookup(ids, table)
        times.append(us)
        good &= right(out, ids)
    print(f"  {n} rows:", spread(times), "bits equal:", good, "cached", round(cached_mib()), "MiB", flush=True)

print("in the page cache, mapped by the CPU's or the GPU's own reads:", flush=True)
for n in (1, 5, 80, 4096):
    ids = [rng.randrange(rows) for _ in range(n)]
    lookup(ids, table)
    times = []
    for _ in range(20):
        out, us = lookup(ids, table)
        times.append(us)
    print(f"  {n} rows:", spread(times), "bits equal:", right(out, ids), flush=True)

libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
print("fetched ahead: MADV_WILLNEED for every row, then MADV_POPULATE_READ for every row:", flush=True)
for n in (80, 4096, 0):
    for state in ("not in the page cache", "in it"):
        if state != "in it":
            drop()
            ids = [rng.randrange(rows) for _ in range(n or 4096)]
        spans = [(base + i * row_bytes) // PAGE * PAGE for i in ids]
        spans = [(a, SPAN) for a in spans] if n else [(buffer.data_ptr(), length)]
        t = [time.perf_counter()]
        for advice in (3, 22):
            for a, size in spans:
                assert libc.madvise(a, min(size, buffer.data_ptr() + length - a), advice) == 0
            t.append(time.perf_counter())
        out, us = lookup(ids, table)
        print(f"  {n or 'all'} rows, {state}: {(t[1] - t[0]) * 1e3:.1f} + {(t[2] - t[1]) * 1e3:.1f} ms, lookup of"
              f" {len(ids)} rows after it {us:.0f} us, bits equal:", right(out, ids), "cached", round(cached_mib()), "MiB", flush=True)

print("fetched ahead: MADV_WILLNEED for every row, then a checksum by the CPU, which marks the pages as used:", flush=True)
whole = memoryview(view)
for n in (5, 80, 4096, 0):
    for state in ("not in the page cache", "in it"):
        if state != "in it":
            drop()
            ids = [rng.randrange(rows) for _ in range(n or 4096)]
        spans = [(source.offset - start + i * row_bytes) for i in ids]
        spans = [(a, a + row_bytes) for a in spans] if n else [(a, min(a + (8 << 20), length)) for a in range(0, length, 8 << 20)]
        t = [time.perf_counter()]
        for a, b in spans:
            page = a // 4096 * 4096
            if n:
                view.madvise(mmap.MADV_WILLNEED, page, b - page)
            else:
                os.posix_fadvise(fd, start + a, b - a, os.POSIX_FADV_WILLNEED)
        t.append(time.perf_counter())
        for a, b in spans:
            zlib.crc32(whole[a:b])
        t.append(time.perf_counter())
        out, us = lookup(ids, table)
        print(f"  {n or 'all'} rows, {state}: {(t[1] - t[0]) * 1e3:.1f} + {(t[2] - t[1]) * 1e3:.1f} ms, lookup of"
              f" {len(ids)} rows after it {us:.0f} us, bits equal:", right(out, ids), flush=True)
