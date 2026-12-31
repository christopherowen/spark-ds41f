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
# or on the third time that event is queried. The kernels' stream is busy for ``late_busy``
# queries.
LATE_COPIES = """
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>
static struct { void *dst; const void *src; size_t n; } late_copy[65536];
static unsigned late_issued, late_done;
unsigned late_busy;
typedef struct { unsigned upto, queries, busy; } late_event_t;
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
    ((late_event_t *)event)->upto = stream == (void *)8 ? late_issued : 0;
    ((late_event_t *)event)->queries = 0;
    ((late_event_t *)event)->busy = stream == (void *)8 ? 0 : late_busy;
    return stream != (void *)8 && stream != (void *)16;
}
static int late_sync(void *event) { late_run(((late_event_t *)event)->upto); return 0; }
static int late_query(void *event) {
    if (((late_event_t *)event)->busy > 0) { ((late_event_t *)event)->busy--; return 600; }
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
    """A pool of small experts in host memory, and the pack file it reads."""

    tiles, codes, base, meta = 8192, 512, 256, 4096

    def __init__(self, reader, disk, experts, slots, pieces, metas, stream):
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
            self.ready.ctypes.data, metas, self.staging[1].ctypes.data, pieces,
            COPY_STREAM if stream else 0,
        )
        self.layer = reader.register_pool_file(self.capsule, str(path), experts)

    def _role(self, role):
        held = self.held
        return (held[role + "_tiles"].ctypes.data, self.tiles, held[role + "_codes"].ctypes.data,
                self.codes, 0, 0, held[role + "_base"].ctypes.data, self.base, self.meta)

    def read(self, experts, slots, background=False, first=0, taken_over=()):
        experts, slots, taken_over = (
            np.asarray(ids, dtype=np.int32) for ids in (experts, slots, taken_over)
        )
        layers = np.full(experts.size, self.layer, dtype=np.int32)
        self.reader.submit_pool_reads(
            self.capsule, layers.tobytes(), experts.tobytes(), slots.tobytes(), background,
            taken_over.tobytes(), first,
        )

    def guess(self, experts, slots, chance, *tier):
        experts, slots = (np.asarray(ids, dtype=np.int32) for ids in (experts, slots))
        layers = np.full(experts.size, self.layer, dtype=np.int32)
        steps, chances = np.ones(experts.size, np.int64), np.full(experts.size, chance, np.float32)
        arrays = (layers, experts, slots, steps, chances)
        self.reader.enqueue_pool_bg_reads(self.capsule, *(a.tobytes() for a in arrays), *tier)

    def check(self, experts, slots, roles=("w13", "w2")):
        for role in roles:
            want = self.pack[experts, 0 if role == "w13" else self.tiles + self.meta :]
            for name, start, size in (("_tiles", 0, self.tiles), ("_codes", self.tiles, self.codes),
                                      ("_base", self.tiles + self.codes, self.base)):
                assert np.array_equal(self.held[role + name][slots], want[:, start : start + size])


@pytest.mark.parametrize(
    ("copies", "staging"),
    [("", (600, 300)), ("", (3, 2)), (LATE_COPIES, (600, 300)), (LATE_COPIES, (3, 2))],
    ids=["host-slots-ample-staging", "host-slots-short-staging",
         "late-copies-ample-staging", "late-copies-short-staging"],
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


@pytest.mark.parametrize("staging", [(64, 64), (2, 1)], ids=["ample-staging", "short-staging"])
def test_expert_slots_hold_their_last_expert_however_late_the_copies(monkeypatch, disk, staging):
    """Slots change experts while copies into them are still to run: background reads,
    cancelled reads and demand reads each leave a slot with the last expert asked of it."""
    from spark_ds41.expert_slots import _native

    reader = _load(_native, monkeypatch, disk, LATE_COPIES)
    pool = _Pool(reader, disk, 200, 16, *staging, stream=KERNEL_STREAM)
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


@pytest.mark.parametrize("count", [1, 2, 3, 5, 6])
def test_grouped_demand_issues_only_matching_complete_halves(monkeypatch, disk, count):
    from spark_ds41.expert_slots import _native

    reader = _load(_native, monkeypatch, disk, NOTED_SUBMIT)
    pool = _Pool(reader, disk, 12, 12, 64, 32, stream=0)
    recorded = _Submits.of(reader)
    ids = np.arange(count)
    # One half occupies 12288 bytes. The cap allows the first whole expert,
    # then postpones the next submission until the wait.
    pool.read(ids, ids, first=20000)
    reader.wait_role(pool.capsule, reader.ROLE_W13, 0)
    pool.check(ids, ids, ["w13"])
    reader.wait_role(pool.capsule, reader.ROLE_W2, 0)
    pool.check(ids, ids)
    kinds = list(recorded.kind[:recorded.count])
    reader.close_reader(pool.capsule)
    want = [1, 2, 3, 4] * count if 2 <= count <= 5 else [1, 2] * count + [3, 4] * count
    assert kinds == want


def test_collecting_what_has_arrived_starts_no_guess_unless_told_to(monkeypatch, disk):
    """A layer looks at what is there, asks for what it needs, and only then sends guesses."""
    from spark_ds41.expert_slots import _native

    reader = _load(_native, monkeypatch, disk, NOTED_SUBMIT)
    pool, submits = _Pool(reader, disk, 60, 12, 300, 64, stream=0), _Submits.of(reader)
    reader.set_queue_limits(pool.capsule, 4096, 8192, 8192)  # two pieces of a guess at a time
    needed, guessed = np.arange(4), np.arange(4, 12)
    pool.read(guessed, guessed, background=True)
    sent = submits.count
    assert sent == 2
    for _ in range(100):
        reader.drain_ready_cqes(pool.capsule, 0, False)
        time.sleep(1e-4)
    assert submits.count == sent and reader.stats(pool.capsule)["pending_bg"] == 0
    pool.read(needed, needed)
    assert all(kind <= 4 for kind in submits.kind[sent : submits.count])
    reader.wait_role(pool.capsule, reader.ROLE_ALL, 0)
    pool.check(needed, needed)
    while not pool.ready[guessed].all():
        reader.drain_ready_cqes(pool.capsule, 0)
    pool.check(guessed, guessed)
    reader.close_reader(pool.capsule)


@pytest.mark.parametrize("staging", [(64, 64), (2, 1)], ids=["ample-staging", "short-staging"])
def test_guesses_are_sent_while_the_cpu_waits_for_the_gpu(monkeypatch, disk, staging):
    from spark_ds41.expert_slots import _native

    reader = _load(_native, monkeypatch, disk, NOTED_SUBMIT + LATE_COPIES)
    pool, submits = _Pool(reader, disk, 60, 12, *staging, stream=KERNEL_STREAM), _Submits.of(reader)
    busy = ctypes.c_uint.in_dll(ctypes.CDLL(reader.__file__), "late_busy")
    reader.set_queue_limits(pool.capsule, 4096, 8192, 8192)  # two pieces of a guess at a time
    guessed = np.arange(12)
    reader.wait_stream(pool.capsule, KERNEL_STREAM)  # nothing to do, and the GPU is done
    pool.guess(guessed, guessed, 0.9)
    assert submits.count <= 2 and reader.guesses_waiting(pool.capsule) == 12
    reader.wait_stream(pool.capsule, KERNEL_STREAM)
    assert submits.count <= 2  # the GPU was done at once: no time to send
    busy.value = 1_000_000
    reader.wait_stream(pool.capsule, KERNEL_STREAM)
    assert submits.count == 12 * 6 and reader.guesses_waiting(pool.capsule) == 0
    reader.drain_ready_cqes(pool.capsule, pool.stream, False)
    assert pool.ready[guessed].all()
    pool.check(guessed, guessed)
    # A read that fails is an error of the wait, raised once the GPU is done.
    os.truncate(disk / "layer.pack", 4096 + 30 * pool.pack.shape[1])
    pool.read([50], [1], background=True)
    with pytest.raises(RuntimeError, match="short io_uring read"):
        reader.wait_stream(pool.capsule, KERNEL_STREAM)
    reader.close_reader(pool.capsule)


@pytest.mark.parametrize("staging", [(600, 300), (3, 2)], ids=["ample-staging", "short-staging"])
@pytest.mark.parametrize("taken", [100, 300])
def test_a_layer_takes_over_any_number_of_queued_reads(monkeypatch, disk, taken, staging):
    """Reads that nobody waited for become a layer's own while nearly all are still queued. Each
    slot holds its expert when the layer has waited, and can be given to another one after."""
    from spark_ds41.expert_slots import _native

    reader = _load(_native, monkeypatch, disk, LATE_COPIES)
    pool = _Pool(reader, disk, 800, 350, *staging, stream=KERNEL_STREAM)
    capsule, stream = pool.capsule, pool.stream
    reader.set_queue_limits(capsule, 4096, 8192, 8192)  # two pieces of a guess at a time
    for _ in range(2):
        experts, slots = pool.rng.permutation(800)[:350], pool.rng.permutation(350)
        later = slice(taken, taken + 20)  # queued as well, and not taken over
        own = slice(taken + 20, None)
        pool.guess(experts[: taken + 20], slots[: taken + 20], 0.9)
        assert reader.guesses_waiting(capsule) > taken
        pool.read(experts[own], slots[own], taken_over=slots[:taken])
        reader.wait_role(capsule, reader.ROLE_W13, stream)
        pool.check(experts[:taken], slots[:taken], ["w13"])
        pool.check(experts[own], slots[own], ["w13"])
        reader.wait_role(capsule, reader.ROLE_W2, stream)
        pool.check(experts[:taken], slots[:taken])
        pool.check(experts[own], slots[own])
        assert pool.ready[slots[:taken]].all()
        for slot in slots[later]:
            reader.wait_slot_ready(capsule, int(slot), stream)
        pool.check(experts, slots)
        stats = reader.stats(capsule)
        assert not any(stats[k] for k in ("pending_w13", "pending_w2", "pending_bg", "bg_queue_active"))
        assert pool.ready.all()
    reader.close_reader(capsule)


@pytest.mark.parametrize("staging", [(600, 300), (3, 2)], ids=["ample-staging", "short-staging"])
def test_reading_ahead_goes_on_until_the_mark(monkeypatch, disk, staging):
    """The likeliest expert first, each whole before the next, and all of them while the GPU is
    busy, however little staging there is. What has not started can be dropped."""
    from spark_ds41.expert_slots import _native

    reader = _load(_native, monkeypatch, disk, NOTED_SUBMIT + LATE_COPIES)
    pool, submits = _Pool(reader, disk, 60, 40, *staging, stream=KERNEL_STREAM), _Submits.of(reader)
    capsule, stream, ahead = pool.capsule, pool.stream, reader.BG_TIER_AHEAD
    busy = ctypes.c_uint.in_dll(ctypes.CDLL(reader.__file__), "late_busy")
    with pytest.raises(ValueError, match="no mark"):
        reader.read_until_mark(capsule)
    order, slots = pool.rng.permutation(60)[:40], np.arange(40)
    pool.guess(order, slots, -np.arange(40), ahead)
    busy.value = 5000
    reader.mark_stream(capsule, KERNEL_STREAM)
    reader.read_until_mark(capsule)
    sent = list(submits.kind[: submits.count])
    if staging == (3, 2):  # an expert that waits for staging lets the next one begin
        assert sorted(sent) == sorted([5, 6, 7, 8] * 40)
    else:
        assert sent == [5, 6, 7, 8] * 40  # W13, its metadata, W2, its metadata
    reader.drain_ready_cqes(capsule, stream, False)
    assert pool.ready.all()
    pool.check(order, slots)
    # The GPU is done at once: nothing holds the caller, and the rest is dropped.
    busy.value = 0
    pool.guess(order[::-1], slots, -np.arange(40), ahead)
    reader.mark_stream(capsule, KERNEL_STREAM)
    reader.read_until_mark(capsule)
    dropped = [np.frombuffer(b, np.int32) for b in reader.cancel_stale_bg(capsule, pool.layer, 1)]
    if staging == (3, 2):
        assert dropped[0].size > 30
    for slot in slots:
        reader.wait_slot_ready(capsule, int(slot), stream)
    kept = np.setdiff1d(slots, np.concatenate(dropped))
    pool.check(order[::-1][kept], kept)
    pool.check(order[dropped[0]], dropped[0])  # still what they held
    reader.close_reader(capsule)


def test_a_marked_wait_leaves_out_what_the_stream_got_later(monkeypatch, disk):
    from spark_ds41.expert_slots import _native

    reader = _load(_native, monkeypatch, disk, NOTED_SUBMIT + LATE_COPIES)
    pool = _Pool(reader, disk, 60, 12, 64, 64, stream=KERNEL_STREAM)
    busy = ctypes.c_uint.in_dll(ctypes.CDLL(reader.__file__), "late_busy")
    with pytest.raises(ValueError, match="no mark"):
        reader.wait_stream(pool.capsule, KERNEL_STREAM, True)
    # What the stream holds at the mark is waited for, although the caller waits later.
    guessed = np.arange(12)
    reader.set_queue_limits(pool.capsule, 4096, 8192, 8192)
    pool.guess(guessed, guessed, 0.9)
    busy.value = 1_000_000
    reader.mark_stream(pool.capsule, KERNEL_STREAM)
    busy.value = 0
    reader.wait_stream(pool.capsule, KERNEL_STREAM, True)
    assert reader.guesses_waiting(pool.capsule) == 0  # there was time to send them
    reader.drain_ready_cqes(pool.capsule, pool.stream, False)
    pool.check(guessed, guessed)
    # What it gets after the mark is not.
    reader.mark_stream(pool.capsule, KERNEL_STREAM)
    busy.value = 1_000_000
    pool.guess(guessed[:6] + 20, guessed[:6], 0.9)
    reader.wait_stream(pool.capsule, KERNEL_STREAM, True)
    assert reader.guesses_waiting(pool.capsule) >= 5  # the GPU was done at once: no time to send
    reader.close_reader(pool.capsule)


def test_unlikely_guesses_do_not_start_shortly_before_the_routes(monkeypatch, disk):
    from spark_ds41.expert_slots import _native

    reader = _load(_native, monkeypatch, disk, NOTED_SUBMIT + LATE_COPIES)
    pool, submits = _Pool(reader, disk, 60, 12, 600, 300, stream=KERNEL_STREAM), _Submits.of(reader)
    busy = ctypes.c_uint.in_dll(ctypes.CDLL(reader.__file__), "late_busy")
    reader.set_queue_limits(pool.capsule, 4096, 8192, 8192)  # two pieces of a guess at a time
    for _ in range(3):  # the GPU takes 1 ms at most from one wait to the next
        reader.wait_stream(pool.capsule, KERNEL_STREAM)
    pool.guess(np.arange(6), np.arange(6), 0.3)
    pool.guess(np.arange(6, 12), np.arange(6, 12), 0.7)
    time.sleep(0.005)  # the routes are due
    busy.value = 1_000_000
    reader.wait_stream(pool.capsule, KERNEL_STREAM)
    reader.drain_ready_cqes(pool.capsule, pool.stream, False)
    assert pool.ready[6:12].all() and not pool.ready[1:6].any()
    assert reader.guesses_waiting(pool.capsule) in (5, 6)  # one had begun when it was queued
    reader.close_reader(pool.capsule)


@pytest.mark.parametrize("copies", ["", LATE_COPIES], ids=["host-slots", "late-copies"])
def test_a_read_starts_before_its_slot_is_chosen(monkeypatch, disk, copies):
    """The first half of an expert is on its way, or even there, when the caller names its slot."""
    from spark_ds41.expert_slots import _native

    reader = _load(_native, monkeypatch, disk, NOTED_SUBMIT + copies)
    monkeypatch.setattr(_Pool, "tiles", (2 << 20) + 8192)  # three pieces
    stream = KERNEL_STREAM if copies else 0
    pool, submits = _Pool(reader, disk, 12, 8, 7, 2, stream), _Submits.of(reader)
    capsule = pool.capsule
    for turn in range(24):
        experts, slots = pool.rng.permutation(12)[:3], pool.rng.permutation(8)[:3]
        before = {name: held.copy() for name, held in pool.held.items()}
        submits.count = 0
        assert reader.start_first_half(capsule, pool.layer, int(experts[turn % 3]))
        assert list(submits.kind[: submits.count]) == [1, 1, 1]
        assert not reader.start_first_half(capsule, pool.layer, int(experts[0]))  # one at a time
        if turn % 2:
            while reader.stats(capsule)["inflight_bytes"]:
                reader.drain_ready_cqes(capsule, stream)
        assert all(np.array_equal(pool.held[name], before[name]) for name in before)
        pool.read(experts, slots, first=1)
        reader.wait_role(capsule, reader.ROLE_W13, stream)
        pool.check(experts, slots, ["w13"])
        reader.wait_role(capsule, reader.ROLE_W2, stream)
        pool.check(experts, slots)
        assert submits.count == 3 * 2 * (3 + 1)  # nothing twice
    reader.sync_copies(capsule)
    # Closing waits for a first half that no slot was named for.
    assert reader.start_first_half(capsule, pool.layer, 0)
    with pytest.raises(ValueError, match="no expert 12"):
        reader.start_first_half(capsule, pool.layer, 12)
    reader.close_reader(capsule)


def test_a_read_without_room_waits_for_its_slot(monkeypatch, disk):
    from spark_ds41.expert_slots import _native

    reader = _load(_native, monkeypatch, disk)
    monkeypatch.setattr(_Pool, "tiles", (2 << 20) + 8192)
    pool = _Pool(reader, disk, 4, 2, 2, 2, stream=0)  # one piece of staging too few
    assert not reader.start_first_half(pool.capsule, pool.layer, 3)
    pool.read([3, 1], [0, 1], first=1)
    reader.wait_role(pool.capsule, reader.ROLE_ALL, 0)
    pool.check([3, 1], [0, 1])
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


@pytest.mark.parametrize("missing", ["w2_meta", "whole_expert"])
@pytest.mark.parametrize("copies", ["", LATE_COPIES], ids=["host", "late-copies"])
def test_truncated_background_expert_is_never_published(monkeypatch, disk, missing, copies):
    from spark_ds41.expert_slots import _native

    reader = _load(_native, monkeypatch, disk, copies)
    pool = _Pool(reader, disk, 2, 2, 8, 8, KERNEL_STREAM if copies else 0)
    absent = pool.meta if missing == "w2_meta" else pool.pack.shape[1]
    os.truncate(disk / "layer.pack", 4096 + pool.pack.nbytes - absent)
    pool.held["w2_codes"].fill(0x5A)
    pool.held["w2_base"].fill(0x5A)
    try:
        pool.read([1], [0], background=True)
        with pytest.raises(RuntimeError, match="short io_uring read"):
            reader.wait_slot_ready(pool.capsule, 0, pool.stream)
        assert not pool.ready[0]
        with pytest.raises(RuntimeError, match="failed on an earlier read"):
            reader.wait_slot_ready(pool.capsule, 0, pool.stream)
    finally:
        reader.close_reader(pool.capsule)  # may consume other CQEs for the same slot
    assert not pool.ready[0]
    assert np.all(pool.held["w2_codes"][0] == 0x5A)
    assert np.all(pool.held["w2_base"][0] == 0x5A)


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


@pytest.mark.parametrize("slot", [1, 5], ids=["move-destination", "lent-tail"])
def test_cancelled_read_retires_before_a_slot_loan(monkeypatch, disk, slot):
    from spark_ds41.expert_slots import _native
    from spark_ds41.expert_slots.cache import GlobalExpertSlotPool

    reader = _load(_native, monkeypatch, disk)
    pool = _Pool(reader, disk, 4, 8, 8, 8, stream=0)
    cap = pool.capsule
    reader.set_queue_limits(cap, 4096, 8192, 8192)
    try:
        # Submit part of one background expert. Leave native completions unseen
        # until an explicit wait, even if a fast drive has already finished.
        pool.read([2], [slot], background=True)
        p = object.__new__(GlobalExpertSlotPool)
        p._mod, p._reader, p.slot_ready_np = reader, cap, pool.ready
        p.bg_inflight_map = {(0, 2): slot}
        p.bg_slot_to_key = {slot: (0, 2)}
        p._bg_prev_owner, p.bg_demand_set = {}, set()
        p.slot_owner_layer = np.full(8, -1)
        p.slot_owner_expert = np.full(8, -1)
        p.slot_score, p.slot_last_call = np.zeros(8), np.zeros(8)
        p.slot_probationary = np.zeros(8, dtype=np.bool_)
        p._slot_writes, p._free_slots = {"w13": [], "w2": []}, []
        assert p.cancel_stale_bg_for_view(pool.layer, 1 << 40) == 1
        assert not p.bg_inflight_map and not pool.ready[slot]
        assert reader.stats(cap)["pending_bg"] > 0
        pool.ready[6:] = 0  # already unavailable, must stay so
        p.wait_all_pending = lambda: None
        p.poll_completed_bg = lambda: 0
        p._consumer_stream = lambda: 0

        def before_moves(candidates):
            assert reader.stats(cap)["pending_bg"] == 0
            assert pool.ready[:6].all() and not pool.ready[6:].any()
            return np.arange(candidates.size, dtype=float)

        p._next_use_order = before_moves
        p._empty_slots(4, 6)
        reader.drain_ready_cqes(cap, 0)
        assert pool.ready[:4].all() and not pool.ready[4:].any()
    finally:
        reader.close_reader(cap)
