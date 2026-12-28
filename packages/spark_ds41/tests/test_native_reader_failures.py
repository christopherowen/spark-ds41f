# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The native disk readers when the kernel or the drive misbehaves: no GPU, only a C
compiler, liburing and a filesystem with O_DIRECT (READER_TEST_DIR, default /cache)."""

import ctypes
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

# Notes every read handed to the kernel, and refuses all after the first ``submits.limit``.
NOTED_SUBMIT = """
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <liburing.h>
struct { unsigned limit, count, kind[4096]; } submits = {.limit = 4096u};
static inline int noted_submit(struct io_uring *ring) {
    unsigned head = *ring->sq.khead, take = io_uring_sq_ready(ring);
    if (take > submits.limit - submits.count) take = submits.limit - submits.count;
    if (take == 0u) return -ENXIO;
    for (unsigned i = 0; i < take; i++) {
        const struct io_uring_sqe *sqe = &ring->sq.sqes[(head + i) & ring->sq.ring_mask];
        submits.kind[submits.count++] = (unsigned)(sqe->user_data >> 20) & 15u;
    }
    __atomic_store_n(ring->sq.ktail, ring->sq.sqe_tail, __ATOMIC_RELEASE);
    return io_uring_enter(ring->ring_fd, take, 0, 0, NULL);
}
#define io_uring_submit noted_submit
"""


class _Submits(ctypes.Structure):
    _fields_ = [("limit", ctypes.c_uint), ("count", ctypes.c_uint), ("kind", ctypes.c_uint * 4096)]

    @classmethod
    def of(cls, reader):
        return cls.in_dll(ctypes.CDLL(reader.__file__), "submits")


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
static unsigned late_values[65536];
static void late_run(unsigned upto) { /* and the values to be written right after */
    for (; late_done < upto || (late_done < late_issued &&
           late_copy[late_done % 65536u].src == &late_values[late_done % 65536u]); late_done++)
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
static int late_write_value(void *stream, unsigned long long word, unsigned value, unsigned flags) {
    (void)flags;
    late_values[late_issued % 65536u] = value;
    if (late_memcpy((void *)word, &late_values[late_issued % 65536u], 4, 1, stream) != 0) return 1;
    late_run(late_done);
    return 0;
}
static int late_wait_value(void *stream, unsigned long long word, unsigned value, unsigned flags) {
    (void)value;
    return stream != (void *)16 || word == 0 || flags != 0;
}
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
    if (!strcmp(name, "cuStreamWriteValue32_v2")) return (void *)late_write_value;
    if (!strcmp(name, "cuStreamWaitValue32_v2")) return (void *)late_wait_value;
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
    of staging the reader reads tiles straight into the slots."""

    tiles, codes, base, meta = 8192, 512, 256, 4096

    def __init__(self, reader, disk, experts, slots, pieces, metas, stream, frames=0):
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
        self.words = _aligned(8).view(np.uint32)  # what kernels launched early wait for
        self.capsule = reader.open_pool_reader(
            slots, *self._role("w13"), *self._role("w2"), self.staging[0].ctypes.data,
            self.ready.ctypes.data, metas, self.staging[1].ctypes.data if pieces else 0, pieces,
            COPY_STREAM if stream else 0, self.words.ctypes.data,
        )
        self.layer = reader.register_pool_file(self.capsule, str(path), experts)
        self.frame_of = np.full(experts, -1, dtype=np.int32)
        if frames:
            self.frames = {
                name: _aligned(frames * held.shape[1]).reshape(frames, -1)
                for name, held in self.held.items()
            }
            at = lambda name: self.frames[name].ctypes.data
            reader.add_frames(
                self.capsule, frames, at("w13_tiles"), at("w13_codes"), 0, at("w13_base"),
                at("w2_tiles"), at("w2_codes"), 0, at("w2_base"),
            )

    def _role(self, role):
        held = self.held
        return (held[role + "_tiles"].ctypes.data, self.tiles, held[role + "_codes"].ctypes.data,
                self.codes, 0, 0, held[role + "_base"].ctypes.data, self.base, self.meta)

    def read(self, experts, slots, background=False, first=0, framed=False):
        experts, slots = (np.asarray(ids, dtype=np.int32) for ids in (experts, slots))
        layers = np.full(experts.size, self.layer, dtype=np.int32)
        return self.reader.submit_pool_reads(
            self.capsule, layers.tobytes(), experts.tobytes(), slots.tobytes(), background, b"", first,
            self.frame_of.ctypes.data if framed else 0,
        )

    def launch(self):
        """Two kernels, the first waiting for W13 and the second for W2: the values that let them run."""
        for role in (self.reader.ROLE_W13, self.reader.ROLE_W2):
            self.reader.queue_role_wait(self.capsule, role, self.stream)
        self.launches = getattr(self, "launches", 0) + 1
        return self.launches

    def check(self, experts, slots, roles=("w13", "w2"), held=None):
        held = self.held if held is None else held
        for role in roles:
            want = self.pack[experts, 0 if role == "w13" else self.tiles + self.meta :]
            for name, start, size in (("_tiles", 0, self.tiles), ("_codes", self.tiles, self.codes),
                                      ("_base", self.tiles + self.codes, self.base)):
                assert np.array_equal(held[role + name][slots], want[:, start : start + size])


@pytest.mark.parametrize(
    ("copies", "staging"),
    [("", (0, 300)), ("", (0, 2)), ("", (600, 300)), ("", (3, 2)),
     (LATE_COPIES, (600, 300)), (LATE_COPIES, (3, 2))],
    ids=["into-slots", "into-slots-short-metadata", "host-slots-ample-staging",
         "host-slots-short-staging", "late-copies-ample-staging", "late-copies-short-staging"],
)
@pytest.mark.parametrize("shim", ["", SHORT_SUBMIT], ids=["full", "short-submit"])
def test_expert_slots_complete_when_the_kernel_takes_part_of_the_queue(
    monkeypatch, disk, shim, staging, copies
):
    from spark_ds41.expert_slots import _native

    reader = _load(_native, monkeypatch, disk, shim + copies)
    experts = 300
    pool = _Pool(reader, disk, experts, experts, *staging, stream=KERNEL_STREAM if copies else 0)
    slots = np.arange(experts)
    for first in (0, 1):  # everything at once, or one expert before the wait
        order = pool.rng.permutation(experts)
        pool.read(order, slots, first=first)
        reader.wait_role(pool.capsule, reader.ROLE_W13, pool.stream)
        pool.check(order, slots, ["w13"])
        reader.wait_role(pool.capsule, reader.ROLE_W2, pool.stream)
        pool.check(order, slots)
    # Closing with reads in flight waits for them.
    pool.read(order, slots)
    reader.close_reader(pool.capsule)


@pytest.mark.parametrize(
    "staging", [(64, 64), (2, 1), (0, 1)], ids=["ample-staging", "short-staging", "into-slots"]
)
def test_expert_slots_hold_their_last_expert_however_late_the_copies(monkeypatch, disk, staging):
    """Slots change experts while copies into them are still to run: background reads,
    cancelled reads and demand reads each leave a slot with the last expert asked of it."""
    from spark_ds41.expert_slots import _native

    reader = _load(_native, monkeypatch, disk, LATE_COPIES)
    pool = _Pool(reader, disk, 200, 16, *staging, stream=KERNEL_STREAM if staging[0] else 0)
    reader.set_queue_limits(pool.capsule, 4096, 16384, 8192)
    capsule, stream = pool.capsule, pool.stream
    for turn in range(200):
        slots = pool.rng.permutation(16)
        demand, background, dropped = slots[:6], slots[6:11], slots[11:]
        wanted = pool.rng.choice(200, 16, replace=False)
        pool.read(wanted[11:], dropped, background=True)
        reader.cancel_stale_bg(capsule, pool.layer, 1 << 40)
        pool.read(wanted[6:11], background, background=True)
        pool.read(wanted[:6], demand, first=turn % 3)
        launch = pool.launch() if stream else 0
        assert list(pool.words) == [max(launch - 1, 0)] * 2
        reader.wait_role(capsule, reader.ROLE_W13, stream)
        pool.check(wanted[:6], demand, ["w13"])
        assert list(pool.words) == [launch, max(launch - 1, 0)]
        reader.wait_role(capsule, reader.ROLE_W2, stream)
        pool.check(wanted[:6], demand)
        assert list(pool.words) == [launch, launch]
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


def test_a_call_starts_the_first_reads_and_the_waits_the_rest(monkeypatch, disk):
    """The caller launches kernels between the calls: asking starts no more reads than it allows,
    the wait for W13 no guess, and the drive gets W13, then W2, then the guesses."""
    from spark_ds41.expert_slots import _native

    reader = _load(_native, monkeypatch, disk, NOTED_SUBMIT)
    pool, submits = _Pool(reader, disk, 60, 40, 300, 64, stream=0), _Submits.of(reader)
    order, slots = pool.rng.permutation(60)[:40], np.arange(40)
    pool.read(order[:12], slots[:12], first=1)
    pool.read(order[12:], slots[12:], background=True)
    assert list(submits.kind[: submits.count]) == [1, 2]  # tiles and metadata of one W13
    reader.wait_role(pool.capsule, reader.ROLE_W13, 0)
    pool.check(order[:12], slots[:12], ["w13"])
    assert max(submits.kind[: submits.count]) <= 4
    reader.wait_role(pool.capsule, reader.ROLE_W2, 0)
    pool.check(order[:12], slots[:12])
    for slot in slots[12:]:
        reader.wait_slot_ready(pool.capsule, int(slot), 0)
    pool.check(order, slots)
    turns = [0 if kind <= 2 else 1 if kind <= 4 else 2 for kind in submits.kind[: submits.count]]
    assert len(turns) == 40 * 4 and turns == sorted(turns)
    reader.close_reader(pool.capsule)


@pytest.mark.parametrize(
    ("first", "taken"), [(0, 0), (0, 9), (1, 2), (1, 9)],
    ids=["none", "some", "none-of-the-rest", "some-of-the-rest"],
)
def test_refused_reads_are_an_error_and_never_run_later(monkeypatch, disk, first, taken):
    from spark_ds41.expert_slots import _native

    reader = _load(_native, monkeypatch, disk, NOTED_SUBMIT)
    pool, submits = _Pool(reader, disk, 60, 8, 300, 64, stream=0), _Submits.of(reader)
    submits.limit = taken
    if first:
        pool.read(np.arange(8), np.arange(8), first=first)
    with pytest.raises(RuntimeError, match="No such device or address"):
        if first:
            reader.wait_role(pool.capsule, reader.ROLE_W13, 0)
        else:
            pool.read(np.arange(8), np.arange(8))
    submits.limit = 4096
    reader.close_reader(pool.capsule)  # waits for the reads the kernel did take
    assert submits.count == taken
    # A new reader works as if nothing had happened.
    again = _Pool(reader, disk, 60, 8, 300, 64, stream=0)
    again.read(np.arange(8), np.arange(8), first=first)
    reader.wait_role(again.capsule, reader.ROLE_ALL, 0)
    again.check(np.arange(8), np.arange(8))
    reader.close_reader(again.capsule)


@pytest.mark.parametrize("background", [False, True], ids=["needed", "guessed"])
def test_a_read_the_drive_cannot_serve_is_an_error_of_the_wait(monkeypatch, disk, background):
    from spark_ds41.expert_slots import _native

    reader = _load(_native, monkeypatch, disk)
    pool = _Pool(reader, disk, 60, 8, 300, 64, stream=0)
    os.truncate(disk / "layer.pack", 4096 + 30 * pool.pack.shape[1])
    pool.read([3], [0])
    reader.wait_role(pool.capsule, reader.ROLE_ALL, 0)
    pool.check([3], [0])
    pool.read([4, 50], [1, 2], background)
    with pytest.raises(RuntimeError, match="short io_uring read"):
        if background:
            reader.wait_slot_ready(pool.capsule, 1, 0)
            reader.wait_slot_ready(pool.capsule, 2, 0)
        else:
            reader.wait_role(pool.capsule, reader.ROLE_ALL, 0)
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


@pytest.mark.parametrize("fault", ["refused", "short", "close"])
@pytest.mark.parametrize("role", ["w13", "w2"])
def test_kernels_that_wait_for_a_failed_read_are_let_go(monkeypatch, disk, fault, role):
    """The GPU waits for reads: whatever becomes of them, it must not wait forever."""
    from spark_ds41.expert_slots import _native

    reader = _load(_native, monkeypatch, disk, LATE_COPIES + NOTED_SUBMIT)
    pool, submits = _Pool(reader, disk, 60, 8, 64, 64, stream=KERNEL_STREAM), _Submits.of(reader)
    if fault == "short":  # the pack ends before the last expert's metadata of that half
        os.truncate(disk / "layer.pack", 4096 + pool.pack.size - (4 if role == "w13" else 1) * 4096)
    pool.read(np.arange(52, 60), np.arange(8), first=1)
    launch = pool.launch()
    if fault == "refused":  # each half is two reads
        submits.limit = 2 if role == "w13" else 8 * 2
    if fault == "close":
        if role == "w2":
            reader.wait_role(pool.capsule, reader.ROLE_W13, pool.stream)
        reader.close_reader(pool.capsule)
    else:
        with pytest.raises(RuntimeError):
            reader.wait_role(pool.capsule, reader.ROLE_W13, pool.stream)
            assert role == "w2"
            reader.wait_role(pool.capsule, reader.ROLE_W2, pool.stream)
    assert list(pool.words) == [launch, launch]
    if fault != "close":
        submits.limit = 4096
        reader.close_reader(pool.capsule)


def test_frames_hold_the_experts_before_their_slots_do(monkeypatch, disk):
    """Kernels read missing experts in frames while the copies to the slots are still to run. A
    frame is taken again only when its copies are done, a slot that changes its expert while a copy
    into it is under way ends with the last one, and without enough frames the slots are read."""
    from spark_ds41.expert_slots import _native

    reader = _load(_native, monkeypatch, disk, LATE_COPIES)
    pool = _Pool(reader, disk, 200, 16, 64, 64, stream=KERNEL_STREAM, frames=8)
    capsule, stream = pool.capsule, pool.stream
    in_frames = {True: 0, False: 0}
    late = 0
    for turn in range(200):
        slots = pool.rng.permutation(16)
        count = int(pool.rng.integers(1, 11))
        wanted = pool.rng.choice(200, 16, replace=False)
        demand, guessed = slots[:count], slots[count : count + 3]
        framed = pool.read(wanted[:count], demand, first=turn % 3, framed=True)
        in_frames[framed] += 1
        assert not framed or count <= 8
        if turn % 2:
            pool.read(wanted[count : count + 3], guessed, background=True)
        launch = pool.launch()
        for role, name in ((reader.ROLE_W13, "w13"), (reader.ROLE_W2, "w2")):
            reader.wait_role(capsule, role, stream)
            assert pool.words[role] == launch
            if framed:
                places = pool.frame_of[wanted[:count]]
                assert len(set(places)) == count
                pool.check(wanted[:count], places, [name], pool.frames)
                late += not np.array_equal(
                    pool.held[name + "_tiles"][demand], pool.frames[name + "_tiles"][places]
                )
            else:
                pool.check(wanted[:count], demand, [name])
        reader.drain_ready_cqes(capsule, stream, False)
        if turn % 3 == 0:  # the next layer: its kernels are ordered after the copies
            for slot in guessed if turn % 2 else ():
                reader.wait_slot_ready(capsule, int(slot), stream)
            reader.drain_ready_cqes(capsule, stream)
            pool.check(wanted[:count], demand)
        else:
            for slot in guessed if turn % 2 else ():
                reader.wait_slot_ready(capsule, int(slot), stream)
    assert min(in_frames.values()) > 20 and late > 20
    assert reader.stats(capsule)["inflight_bytes"] == 0
    reader.close_reader(capsule)


@pytest.mark.parametrize("role", ["w13", "w2"])
def test_a_failed_read_into_a_frame_lets_its_kernels_go(monkeypatch, disk, role):
    from spark_ds41.expert_slots import _native

    reader = _load(_native, monkeypatch, disk, LATE_COPIES)
    pool = _Pool(reader, disk, 60, 8, 64, 64, stream=KERNEL_STREAM, frames=8)
    os.truncate(disk / "layer.pack", 4096 + pool.pack.size - (4 if role == "w13" else 1) * 4096)
    assert pool.read(np.arange(52, 60), np.arange(8), first=1, framed=True)
    launch = pool.launch()
    with pytest.raises(RuntimeError, match="short"):
        reader.wait_role(pool.capsule, reader.ROLE_W13, pool.stream)
        reader.wait_role(pool.capsule, reader.ROLE_W2, pool.stream)
    assert list(pool.words) == [launch, launch]
    reader.close_reader(pool.capsule)
