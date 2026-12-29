"""usage: file_pages.py ARM SECONDS SNAPSHOT_DIR

The longest time the GPU waits for rows of a table that it reads through a mapping of a file.
Every wait over 5 ms is printed with the number of page faults of the whole node during it.
  tokens-resident   token table, all pages in memory and marked as used
  tokens-drop       token table; its pages are dropped, then a thread reads the table as the engine
                    does after a start while the GPU reads random rows; again and again
  tokens-alone      the same without the thread
  tokens-short      token table; a thread takes and gives back memory up to the container's limit, so the
                    kernel drops pages of the file while the GPU reads random rows
  tokens-cold       token table, all pages in memory; a thread marks random pieces as not used lately (MADV_COLD), as the
                    kernel does by itself when memory is short, while the GPU reads random rows
  tokens-populate   its pages are dropped and brought back by MADV_POPULATE_READ, which leaves them unmarked; again and again
  anon-cold, anon-resident    the same rows in ordinary memory without a file
  tokens-burst, anon-burst    the pieces are marked for 0.3 s, then left alone for up to 3 s while the GPU reads; again and again
  positions-cold    a position table's rows past the locked ones
  positions-drop, positions-short    the same for a position table, rows past the locked ones
  positions-locked  its locked rows, with memory short; where rows are locked on demand, all of them
"""
import ctypes
import json
import mmap
import os
import random
import sys
import threading
import time

import numpy as np
import torch

from spark_ds41.tilelang import embedding

MADV_COLD, MADV_PAGEOUT, MADV_POPULATE_READ = 20, 21, 22
arm, seconds, root = sys.argv[1], float(sys.argv[2]), sys.argv[3]
kind, how = arm.split("-")
libc = ctypes.CDLL(None, use_errno=True)
rng = random.Random(7)
T0 = time.perf_counter()


def say(*what):
    print(f"{time.strftime('%T', time.gmtime())} {time.perf_counter() - T0:7.2f}", *what, flush=True)


def faults():
    with open("/proc/vmstat") as f:
        return int(next(line for line in f if line.startswith("pgfault ")).split()[1])


torch.zeros(1, device="cuda")
if kind in ("tokens", "anon"):
    from spark_ds41.direct_io.mapped_table import _PIECE_ROWS, MappedTable, row_runs
    from spark_ds41.direct_io.weight_transfer import safetensors_file_sources

    index = json.load(open(f"{root}/model.safetensors.index.json"))["weight_map"]
    source = safetensors_file_sources(f"{root}/{index['embed.weight']}")["embed.weight"]
    table = MappedTable(source, torch.device("cuda"))
    tensor, first_row = table.tensor, 0
    fd = os.open(source.path, os.O_RDONLY)
    start, length = source.offset // mmap.PAGESIZE * mmap.PAGESIZE, len(table._map)

    def read_all():
        table._read(row_runs(np.sort(np.array(rng.sample(range(table.rows), 400)))))
        for first in range(0, table.rows, _PIECE_ROWS):
            table._read([(first, min(first + _PIECE_ROWS, table.rows))])
else:
    from spark_ds41.direct_io import position_table

    angle = torch.arange(1 << 20, dtype=torch.float32, device="cuda")[:, None] * torch.linspace(1, 0.01, 32, device="cuda")
    table = position_table.PositionTable(torch.cat((angle.cos(), angle.sin()), dim=-1), "/cache")
    tensor, first_row = table.tensor, 0 if how == "locked" else table.locked_rows
    fd = start = None
    length = len(table._map)

    if how == "locked" and hasattr(table, "lock"):
        for end in range(table.locked_rows, table.rows + 1, position_table.AHEAD_ROWS):
            assert table.lock(end)

    def read_all():
        for first in range(table.locked_rows, table.rows, position_table.AHEAD_ROWS):
            if hasattr(table, "read"):
                table.read(first, first + position_table.AHEAD_ROWS)
base = np.frombuffer(table._map, dtype=np.uint8).ctypes.data
if kind == "anon":
    copy = mmap.mmap(-1, length)
    copy[:] = table._map[:]
    base = np.frombuffer(copy, dtype=np.uint8).ctypes.data
    storage = torch._C._construct_storage_from_data_pointer(base + table._first, tensor.device, table.rows * table.row_bytes)
    tensor = torch.empty(0, dtype=tensor.dtype, device=tensor.device).set_(storage, 0, tensor.shape, (tensor.shape[1], 1))
rows = table.locked_rows if how == "locked" else table.rows
width = tensor.shape[1]
say(arm, f"{rows - first_row} rows of {table.row_bytes} bytes, page {mmap.PAGESIZE}")
true = torch.empty(tensor.shape, dtype=tensor.dtype, device="cuda")
read_all()
for first in range(0, table.rows, 4096):
    true[first : first + 4096] = tensor[first : first + 4096]


def cached():
    pages = (ctypes.c_ubyte * -(-length // mmap.PAGESIZE))()
    libc.mincore(ctypes.c_void_p(base), ctypes.c_size_t(length), pages)
    return np.frombuffer(pages, dtype=np.uint8) & 1


def drop():
    if fd is None:  # an unlinked file: through the mapping, past the locked rows
        at = -(-table.locked_rows * table.row_bytes // mmap.PAGESIZE) * mmap.PAGESIZE
        if libc.madvise(ctypes.c_void_p(base + at), ctypes.c_size_t(length - at), MADV_PAGEOUT) != 0:
            raise OSError(ctypes.get_errno(), "MADV_PAGEOUT")
    else:
        libc.madvise(ctypes.c_void_p(base), ctypes.c_size_t(length), mmap.MADV_DONTNEED)
        os.posix_fadvise(fd, start, length, os.POSIX_FADV_DONTNEED)


def cool(end, tell=True):
    low = 0 if kind != "positions" else -(-table.locked_rows * table.row_bytes // mmap.PAGESIZE) * mmap.PAGESIZE
    marked = 0
    while time.perf_counter() < end:
        size = rng.choice((1, 4, 32, 128)) * mmap.PAGESIZE
        at = rng.randrange(low, length - size) // mmap.PAGESIZE * mmap.PAGESIZE
        if libc.madvise(ctypes.c_void_p(base + at), ctypes.c_size_t(size), MADV_COLD) != 0:
            raise OSError(ctypes.get_errno(), "MADV_COLD")
        marked += size
        time.sleep(0.0002)
    if tell:
        say(f"marked {marked / length:.0f} times the table as not used lately")


now = {"since": None, "ids": None}


def watch():  # a wait that does not end is told while it lasts
    told = None
    while True:
        time.sleep(0.05)
        since, ids = now["since"], now["ids"]
        if since is None or told == since or time.perf_counter() - since < 1:
            continue
        told = since
        a = faults()
        time.sleep(0.2)
        rate = (faults() - a) * 5
        have = cached()
        first_page = (tensor.data_ptr() - base)
        state = {i: [int(have[p]) for p in range((first_page + i * table.row_bytes) // mmap.PAGESIZE,
                                                 (first_page + (i + 1) * table.row_bytes - 1) // mmap.PAGESIZE + 1)] for i in ids}
        say(f"HANG for over 1 s, {rate} page faults a second now, rows with their pages in the page cache: {state}")


threading.Thread(target=watch, daemon=True).start()


def churn(end):
    def number(name):
        text = open(f"/sys/fs/cgroup/{name}").read().split()
        return int(text[0])

    def anonymous():
        with open("/sys/fs/cgroup/memory.stat") as f:
            return int(f.readline().split()[1])

    limit = number("memory.max")
    say(f"container limit {limit / 2**30:.1f} GiB, {anonymous() / 2**30:.2f} of it held by this process")
    while time.perf_counter() < end:
        size = max(64 << 20, limit - anonymous() - (400 << 20))
        with mmap.mmap(-1, size) as piece:
            for at in range(0, size, mmap.PAGESIZE):
                piece[at] = 1
                if at % (256 << 20) == 0 and time.perf_counter() > end:
                    break
        time.sleep(0.05)


waits, slow, wrong, rounds, counted = [], [], 0, 0, faults()
end = time.perf_counter() + seconds
if how in ("short", "locked"):
    threading.Thread(target=churn, args=(end,), daemon=True).start()
if how == "cold":
    threading.Thread(target=cool, args=(end,), daemon=True).start()
low = 1.0
while time.perf_counter() < end:
    rounds += 1
    reader = None
    if how in ("drop", "alone", "populate"):
        torch.cuda.synchronize()
        drop()
        if rounds == 1:
            say(f"after a drop {cached().mean():.1%} of the pages are left")
    if how == "populate" and libc.madvise(ctypes.c_void_p(base), ctypes.c_size_t(length), MADV_POPULATE_READ) != 0:
        raise OSError(ctypes.get_errno(), "MADV_POPULATE_READ")
    if how == "burst":
        reader = threading.Thread(target=cool, args=(time.perf_counter() + 0.3, False))
        reader.start()
    if how == "drop":
        reader = threading.Thread(target=read_all)
        reader.start()
    until = time.perf_counter() + {"drop": 0.2, "burst": 0.6}.get(how, 1.0)
    while time.perf_counter() < until or (reader and reader.is_alive()):
        ids = [rng.randrange(first_row, rows) for _ in range(rng.choice((1, 1, 2, 5, 24)))]
        gpu_ids = torch.tensor(ids, dtype=torch.int32, device="cuda")
        out = torch.empty((len(ids), width), dtype=tensor.dtype, device="cuda")
        torch.cuda.synchronize()
        before = faults()
        now["ids"], t = ids, time.perf_counter()
        now["since"] = t
        if kind in ("tokens", "anon"):
            embedding.vocab_embedding(gpu_ids, tensor, out, 0, table.rows, 0, table.rows, table.rows)
        else:
            torch.index_select(tensor, 0, gpu_ids, out=out)
        torch.cuda.synchronize()
        took = time.perf_counter() - t
        now["since"] = None
        waits.append(took * 1e3)
        if took > 0.005:
            slow.append((took, faults() - before))
            if took > 0.05 or len(slow) < 6:
                say(f"waited {took * 1e3:.1f} ms for {len(ids)} rows, {slow[-1][1]} page faults, reader {'on' if reader and reader.is_alive() else 'off'}")
        want = true[gpu_ids].view(torch.uint8)
        if not torch.equal(out.view(torch.uint8), want):
            wrong += 1
            got, want = out.view(torch.uint8).cpu().numpy(), want.cpu().numpy()
            for i in np.flatnonzero((got != want).any(axis=1))[:4]:
                bad = np.flatnonzero(got[i] != want[i])
                at = tensor.data_ptr() - base + ids[i] * table.row_bytes
                say(f"WRONG row {ids[i]}, {len(ids)} read in {took * 1e3:.1f} ms: {len(bad)} of {table.row_bytes} bytes, from {bad[0]} to {bad[-1]}, i.e. bytes "
                    f"{(at + bad[0]) % mmap.PAGESIZE} to {(at + bad[-1]) % mmap.PAGESIZE} of a page; got {got[i][bad[0]:][:16].tobytes().hex()}, zeros {not got[i][bad].any()}; "
                    f"a second read is {'right' if torch.equal(tensor[ids[i]].view(torch.uint8).cpu(), torch.from_numpy(want[i])) else 'wrong too'}")
    if reader:
        reader.join()
    if how in ("short", "locked"):
        low = min(low, cached().mean())
waits.sort()
say(f"RESULT {arm}: {rounds} rounds, {len(waits)} reads, {wrong} wrong; median {waits[len(waits) // 2]:.3f} ms, 99.9% {waits[int(len(waits) * 0.999)]:.2f}, "
    f"longest {waits[-1]:.1f} ms; over 5 ms: {len(slow)}, over 1 s: {sum(t > 1 for t, _ in slow)}; {faults() - counted} page faults"
    + (f"; least of the file in memory {low:.0%}" if how in ("short", "locked") else ""))
