# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The native disk readers when the kernel or the drive misbehaves: no GPU, only a C
compiler, liburing and a filesystem with O_DIRECT (READER_TEST_DIR, default /cache)."""

import faulthandler
import importlib.util
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

# A kernel short of resources: each io_uring_submit() takes half of what is queued.
SHORT_SUBMIT = """
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <liburing.h>
static inline int short_submit(struct io_uring *ring) {
    unsigned queued = io_uring_sq_ready(ring);
    __atomic_store_n(ring->sq.ktail, ring->sq.sqe_tail, __ATOMIC_RELEASE);
    return io_uring_enter(ring->ring_fd, (queued + 1u) / 2u, 0, 0, NULL);
}
#define io_uring_submit short_submit
"""


# A GPU whose copies run late: a copy happens when an event recorded after it is waited for,
# or on the third time that event is queried.
LATE_COPIES = """
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>
static struct { void *dst; const void *src; size_t n; } late_copy[65536];
static unsigned late_issued, late_done;
typedef struct { unsigned upto, queries; } late_event_t;
static void late_run(unsigned upto) {
    for (; late_done < upto; late_done++)
        memcpy(late_copy[late_done % 65536u].dst, late_copy[late_done % 65536u].src,
               late_copy[late_done % 65536u].n);
}
static int late_memcpy(void *dst, const void *src, size_t n, int kind, void *stream) {
    if (kind != 1 || stream != (void *)8 || late_issued - late_done >= 65536u) return 1;
    late_copy[late_issued % 65536u].dst = dst;
    late_copy[late_issued % 65536u].src = src;
    late_copy[late_issued++ % 65536u].n = n;
    return 0;
}
static int late_create(void **event, unsigned flags) {
    (void)flags;
    return (*event = calloc(1, sizeof(late_event_t))) == NULL;
}
static int late_record(void *event, void *stream) {
    ((late_event_t *)event)->upto = late_issued;
    ((late_event_t *)event)->queries = 0;
    return stream != (void *)8;
}
static int late_sync(void *event) { late_run(((late_event_t *)event)->upto); return 0; }
static int late_query(void *event) {
    if (late_done < ((late_event_t *)event)->upto && ++((late_event_t *)event)->queries < 3) return 600;
    return late_sync(event);
}
static int late_destroy(void *event) { free(event); return 0; }
static int late_stream_sync(void *stream) { (void)stream; late_run(late_issued); return 0; }
static int late_wait(void *stream, void *event, unsigned flags) {
    (void)flags;
    return stream == (void *)16 ? late_sync(event) : 1;
}
static int late_capturing(void *stream, int *status) { (void)stream; *status = 0; return 0; }
static void *late_dlsym(void *library, const char *name) {
    (void)library;
    if (!strcmp(name, "cudaMemcpyAsync")) return (void *)late_memcpy;
    if (!strcmp(name, "cudaEventCreateWithFlags")) return (void *)late_create;
    if (!strcmp(name, "cudaEventRecord")) return (void *)late_record;
    if (!strcmp(name, "cudaEventQuery")) return (void *)late_query;
    if (!strcmp(name, "cudaEventSynchronize")) return (void *)late_sync;
    if (!strcmp(name, "cudaEventDestroy")) return (void *)late_destroy;
    if (!strcmp(name, "cudaStreamSynchronize")) return (void *)late_stream_sync;
    if (!strcmp(name, "cudaStreamWaitEvent")) return (void *)late_wait;
    return (void *)late_capturing;
}
#define dlsym late_dlsym
"""
COPY_STREAM, KERNEL_STREAM = 8, 16


@pytest.fixture
def disk():
    default_dir = "/cache" if Path("/cache").is_dir() or not Path("/c").is_dir() else "/c"
    root = Path(os.environ.get("READER_TEST_DIR", default_dir))
    if not root.is_dir():
        pytest.skip(f"{root} does not exist: set READER_TEST_DIR")
    directory = Path(tempfile.mkdtemp(prefix="reader-failures-", dir=root))
    faulthandler.dump_traceback_later(20, exit=True, file=sys.__stderr__)  # a lost read waits forever
    yield directory
    faulthandler.cancel_dump_traceback_later()
    shutil.rmtree(directory)


def _load(native, monkeypatch, disk, shim: str = ""):
    header = disk / "shim.h"
    header.write_text(shim)
    monkeypatch.setenv("CC", f"cc -include {header}")
    monkeypatch.setenv("XDG_CACHE_HOME", str(disk / "build"))
    try:
        path = native._build()
    except RuntimeError as error:
        if "needs" in str(error):
            pytest.skip(str(error))
        raise
    spec = importlib.util.spec_from_file_location(native._NAME, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _aligned(nbytes: int) -> np.ndarray:
    raw = np.zeros(nbytes + 4096, dtype=np.uint8)
    start = -raw.ctypes.data % 4096
    return raw[start : start + nbytes]


class _Pool:
    """A pool of small experts in host memory, and the pack file it reads. With no pieces
    of staging the reader reads tiles straight into the slots, and with some still into the
    first ``direct`` ones."""

    tiles, codes, base, meta = 8192, 512, 256, 4096

    def __init__(self, reader, disk, experts, slots, pieces, metas, stream, direct=0):
        self.reader, self.experts, self.slots, self.stream = reader, experts, slots, stream
        self.rng = np.random.default_rng(1)
        self.pack = self.rng.integers(
            0, 256, (experts, 2 * (self.tiles + self.meta)), dtype=np.uint8
        )
        path = disk / "layer.pack"
        path.write_bytes(bytes(4096) + self.pack.tobytes())
        self.held = {
            role + name: _aligned(slots * size).reshape(slots, size)
            for role in ("w13", "w2")
            for name, size in (("_tiles", self.tiles), ("_codes", self.codes), ("_base", self.base))
        }
        self.ready = np.ones(slots, dtype=np.uint8)
        self.staging = _aligned(metas * 2 * self.meta), _aligned(pieces << 20)
        self.capsule = reader.open_pool_reader(
            slots, *self._role("w13"), *self._role("w2"), self.staging[0].ctypes.data,
            self.ready.ctypes.data, metas, self.staging[1].ctypes.data if pieces else 0, pieces,
            COPY_STREAM if stream else 0, direct,
        )
        self.layer = reader.register_pool_file(self.capsule, str(path), experts)

    def _role(self, role):
        held = self.held
        return (held[role + "_tiles"].ctypes.data, self.tiles, held[role + "_codes"].ctypes.data,
                self.codes, 0, 0, held[role + "_base"].ctypes.data, self.base, self.meta)

    def read(self, experts, slots, background=False):
        experts, slots = (np.asarray(ids, dtype=np.int32) for ids in (experts, slots))
        layers = np.full(experts.size, self.layer, dtype=np.int32)
        self.reader.submit_pool_reads(
            self.capsule, layers.tobytes(), experts.tobytes(), slots.tobytes(), background
        )

    def check(self, experts, slots, roles=("w13", "w2")):
        for role in roles:
            want = self.pack[experts, 0 if role == "w13" else self.tiles + self.meta :]
            for name, start, size in (("_tiles", 0, self.tiles), ("_codes", self.tiles, self.codes),
                                      ("_base", self.tiles + self.codes, self.base)):
                assert np.array_equal(self.held[role + name][slots], want[:, start : start + size])


@pytest.mark.parametrize(
    ("copies", "staging"),
    [("", (0, 300)), ("", (0, 2)), ("", (600, 300)), ("", (3, 2)),
     (LATE_COPIES, (600, 300)), (LATE_COPIES, (3, 2))],
    ids=["into-slots", "into-slots-short-metadata", "host-slots-ample-staging",
         "host-slots-short-staging", "late-copies-ample-staging", "late-copies-short-staging"],
)
@pytest.mark.parametrize("shim", ["", SHORT_SUBMIT], ids=["full", "short-submit"])
@pytest.mark.parametrize("direct", [0, 120], ids=["", "some-direct"])
def test_expert_slots_complete_when_the_kernel_takes_part_of_the_queue(
    monkeypatch, disk, shim, staging, copies, direct
):
    from spark_ds41.expert_slots import _native

    reader = _load(_native, monkeypatch, disk, shim + copies)
    experts = 300
    pool = _Pool(
        reader, disk, experts, experts, *staging, KERNEL_STREAM if copies else 0, direct
    )
    order, slots = pool.rng.permutation(experts), np.arange(experts)
    pool.read(order, slots)
    reader.wait_role(pool.capsule, reader.ROLE_W13, pool.stream)
    pool.check(order, slots, ["w13"])
    reader.wait_role(pool.capsule, reader.ROLE_W2, pool.stream)
    pool.check(order, slots)
    # Closing with reads in flight waits for them.
    pool.read(order, slots)
    reader.close_reader(pool.capsule)


@pytest.mark.parametrize(
    ("staging", "direct"),
    [((64, 64), 0), ((2, 1), 0), ((0, 1), 0), ((64, 64), 7), ((2, 1), 7)],
    ids=["ample-staging", "short-staging", "into-slots", "some-direct", "some-direct-short-staging"],
)
def test_expert_slots_hold_their_last_expert_however_late_the_copies(
    monkeypatch, disk, staging, direct
):
    """Slots change experts while copies into them are still to run: background reads,
    cancelled reads and demand reads each leave a slot with the last expert asked of it."""
    from spark_ds41.expert_slots import _native

    reader = _load(_native, monkeypatch, disk, LATE_COPIES)
    pool = _Pool(reader, disk, 200, 16, *staging, KERNEL_STREAM if staging[0] else 0, direct)
    reader.set_queue_limits(pool.capsule, 4096, 16384, 8192)
    capsule, stream = pool.capsule, pool.stream
    for turn in range(200):
        slots = pool.rng.permutation(16)
        demand, background, dropped = slots[:6], slots[6:11], slots[11:]
        wanted = pool.rng.choice(200, 16, replace=False)
        pool.read(wanted[11:], dropped, background=True)
        reader.cancel_stale_bg(capsule, pool.layer, 1 << 40)
        pool.read(wanted[6:11], background, background=True)
        pool.read(wanted[:6], demand)
        reader.wait_role(capsule, reader.ROLE_W13, stream)
        pool.check(wanted[:6], demand, ["w13"])
        reader.wait_role(capsule, reader.ROLE_W2, stream)
        pool.check(wanted[:6], demand)
        if turn % 2:
            for slot in background:
                reader.wait_slot_ready(capsule, int(slot), stream)
        else:
            while not pool.ready[background].all():
                reader.drain_ready_cqes(capsule, stream)
        pool.check(wanted[6:11], background)
        for slot in dropped:  # a cancelled read may still be landing: its slot is not free yet
            reader.wait_slot_ready(capsule, int(slot), stream)
    stats = reader.stats(capsule)
    assert stats["bg_cancelled_unstarted"] + stats["bg_aborted_partial"] > 0
    assert stats["inflight_bytes"] == stats["pending_bg"] == 0
    reader.sync_copies(capsule)
    reader.close_reader(capsule)


def test_direct_slots_need_neither_copies_nor_staging(monkeypatch, disk):
    """All staging waits for copies that run only when the kernels' stream needs them; the
    direct slots fill anyway."""
    from spark_ds41.expert_slots import _native

    never = LATE_COPIES.replace("->queries < 3", "->queries < 1000000000")
    never = never.replace("late_sync(event) : 1;", "late_sync(event) : 0;")
    other_stream = 24  # its waits do not run the copies
    reader = _load(_native, monkeypatch, disk, never)
    pool = _Pool(reader, disk, 40, 40, 4, 40, KERNEL_STREAM, direct=30)
    staged, direct = np.arange(30, 32), np.arange(30)
    pool.read(staged, staged)
    while reader.stats(pool.capsule)["total_bytes_read"] < 2 * pool.pack.shape[1]:
        reader.drain_ready_cqes(pool.capsule, other_stream)
    pool.read(direct, direct)
    while reader.stats(pool.capsule)["total_bytes_read"] < 32 * pool.pack.shape[1]:
        reader.drain_ready_cqes(pool.capsule, other_stream)
    pool.check(direct, direct)
    assert not pool.held["w13_tiles"][staged].any()
    reader.wait_role(pool.capsule, reader.ROLE_ALL, pool.stream)
    pool.check(staged, staged)
    reader.close_reader(pool.capsule)


@pytest.mark.parametrize("tokens", [2, 64], ids=["one-ring", "parallel-rings"])
def test_failed_engram_prefetch_is_a_miss_and_a_failed_step_is_an_error(monkeypatch, disk, tokens):
    from spark_ds41.engram_rows import _native

    native = _load(_native, monkeypatch, disk)
    rows, columns = 4099, 24
    generator = np.random.default_rng(2)
    weight = generator.integers(0, 256, (rows, 256), dtype=np.uint8)
    scale = generator.integers(0, 256, (rows, 8), dtype=np.uint8)
    paths = disk / "weight.bin", disk / "scale.bin"
    paths[0].write_bytes(weight.tobytes())
    paths[1].write_bytes(scale.tobytes())
    count = tokens * columns
    ids, control = np.zeros(count, dtype=np.int64), np.zeros(native.CTRL_WORDS, dtype=np.uint32)
    got_weight = np.zeros((count, 256), dtype=np.uint8)
    got_scale = np.zeros((count, 8), dtype=np.uint8)
    reader = native.reader(rows, 0, rows, (1 << columns) - 1, count, 64, ids.ctypes.data,
                           got_weight.ctypes.data, got_scale.ctypes.data, control.ctypes.data,
                           5.0, 0.0, False, 4096, 0)
    native.add(reader, str(paths[0]), 0, False)
    native.add(reader, str(paths[1]), 0, True)

    def until(predicate):
        deadline = time.monotonic() + 20
        while not predicate():
            assert time.monotonic() < deadline, native.status(reader)
            time.sleep(0.001)

    # The file ends before most of these rows.
    os.truncate(paths[0], 100 * 256)
    wanted = generator.integers(0, rows, count)
    native.prefetch(reader, wanted, 5.0)
    until(lambda: native.status(reader)["prefetch_failures"] == 1)
    assert native.status(reader)["failure"] is None

    # The step reads them itself: the right bytes, nothing of the failed prefetch.
    with open(paths[0], "r+b") as file:
        file.write(weight.tobytes())
    native.submit(reader, 1, count, 5.0, wanted, 0)
    until(lambda: control[native.CTRL_ROWS_SEQ] == 1)
    assert np.array_equal(got_weight, weight[wanted])
    assert np.array_equal(got_scale, scale[wanted])
    control[native.CTRL_CONSUMED_SEQ] = 1

    # A step the drive cannot serve still fails, and its rows are never published.
    os.truncate(paths[0], 100 * 256)
    others = np.setdiff1d(np.arange(200, rows), wanted)[:count]
    native.submit(reader, 2, count, 5.0, others, 0)
    until(lambda: native.status(reader)["failure"])
    assert control[native.CTRL_ROWS_SEQ] == 1
    with pytest.raises(RuntimeError, match="short Engram row read"):
        native.prefetch(reader, others, 5.0)
