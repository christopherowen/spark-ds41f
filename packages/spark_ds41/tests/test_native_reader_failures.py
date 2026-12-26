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


@pytest.mark.parametrize("pieces", [600, 3], ids=["ample-staging", "short-staging"])
@pytest.mark.parametrize("shim", ["", SHORT_SUBMIT], ids=["full", "short-submit"])
def test_expert_slots_complete_when_the_kernel_takes_part_of_the_queue(
    monkeypatch, disk, shim, pieces
):
    from spark_ds41.expert_slots import _native

    reader = _load(_native, monkeypatch, disk, shim)
    experts, tiles, codes, base, meta = 300, 8192, 512, 256, 4096
    generator = np.random.default_rng(1)
    pack = generator.integers(0, 256, (experts, 2 * (tiles + meta)), dtype=np.uint8)
    path = disk / "layer.pack"
    path.write_bytes(bytes(4096) + pack.tobytes())
    held = {
        name: _aligned(experts * size)
        for role in ("w13", "w2")
        for name, size in ((role + "_tiles", tiles), (role + "_codes", codes), (role + "_base", base))
    }
    staging = _aligned(experts * 2 * meta)

    def role(name):
        return (held[name + "_tiles"].ctypes.data, tiles, held[name + "_codes"].ctypes.data, codes,
                0, 0, held[name + "_base"].ctypes.data, base, meta)

    # No copy stream: the slots are host memory, filled from staging with memcpy.
    tile_staging = _aligned(pieces << 20)
    capsule = reader.open_pool_reader(
        experts, *role("w13"), *role("w2"), staging.ctypes.data, 0, experts,
        tile_staging.ctypes.data, pieces, 0,
    )
    layer = reader.register_pool_file(capsule, str(path), experts)
    order = generator.permutation(experts).astype(np.int32)
    slots = np.arange(experts, dtype=np.int32)
    reads = np.full(experts, layer, dtype=np.int32).tobytes(), order.tobytes(), slots.tobytes()
    reader.submit_pool_reads(capsule, *reads)
    reader.wait_role(capsule, 2, 0)
    for start, name in ((0, "w13"), (tiles + meta, "w2")):
        want = pack[order, start:]
        assert np.array_equal(held[name + "_tiles"].reshape(experts, -1), want[:, :tiles])
        assert np.array_equal(held[name + "_codes"].reshape(experts, -1), want[:, tiles : tiles + codes])
        assert np.array_equal(held[name + "_base"].reshape(experts, -1),
                              want[:, tiles + codes : tiles + codes + base])
    # Closing with reads in flight waits for them.
    reader.submit_pool_reads(capsule, *reads)
    reader.close_reader(capsule)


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
