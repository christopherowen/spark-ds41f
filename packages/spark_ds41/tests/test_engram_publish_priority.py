# SPDX-License-Identifier: Apache-2.0
"""Regression tests for Engram foreground step priority, mid-prefetch yielding,
and per-reader GPU CTA synchronization buffers (#1531).
"""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest
import torch

from spark_ds41.engram_rows.rows import ALL_COLUMNS, ROW_BYTES, SCALE_BYTES, EngramDiskRows


def _write_temp_table(tmp_path: Path, table_rows: int) -> tuple[str, str]:
    rng = np.random.default_rng(1531)
    weights = rng.integers(0, 120, size=(table_rows, ROW_BYTES), dtype=np.uint8)
    scales = np.full((table_rows, SCALE_BYTES), 127, dtype=np.uint8)
    w_path = tmp_path / "weights.bin"
    s_path = tmp_path / "scales.bin"
    w_path.write_bytes(weights.tobytes())
    s_path.write_bytes(scales.tobytes())
    return str(w_path), str(s_path)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_foreground_step_preempts_queued_background_prefetches_and_isolates_gpu_sync(
    tmp_path: Path,
):
    """Urgent foreground ``stage()`` steps must bypass queued background
    ``prefetch()`` bursts rather than stalling behind them in FIFO order, and
    two tables with identical geometry must own distinct ``_gpu_sync`` buffers."""
    table_rows = 8192
    w_path, s_path = _write_temp_table(tmp_path, table_rows)
    dev = torch.device("cuda", torch.cuda.current_device())

    r1 = EngramDiskRows(
        device=dev,
        table_rows=table_rows,
        shard_start=0,
        shard_end=table_rows,
        max_lookups=4096 * 24,
        columns=ALL_COLUMNS,
        rows_timeout_s=2.0,
        cache_rows=4096,
    )
    r2 = EngramDiskRows(
        device=dev,
        table_rows=table_rows,
        shard_start=0,
        shard_end=table_rows,
        max_lookups=4096 * 24,
        columns=ALL_COLUMNS,
        rows_timeout_s=2.0,
        cache_rows=4096,
    )
    try:
        r1.add_source(w_path, 0, scale=False)
        r1.add_source(s_path, 0, scale=True)
        r2.add_source(w_path, 0, scale=False)
        r2.add_source(s_path, 0, scale=True)

        # Distinct per-reader GPU CTA sync buffers stored at control[58..59].
        ptr1 = int(r1.control.host[58:60].view(torch.int64)[0].item())
        ptr2 = int(r2.control.host[58:60].view(torch.int64)[0].item())
        assert ptr1 != 0 and ptr2 != 0 and ptr1 != ptr2

        # Prepare the shared gather kernel as the engine does. Compiling it
        # inside the timed interval can exceed the deadline on its own. Do
        # this before enqueueing anything so both row caches stay cold.
        from spark_ds41.tilelang.engram_rows import row_kernel_calls

        for fn, args, kwargs in row_kernel_calls(
            r1.max_lookups, r1.shard_start, r1.shard_end, r1.columns
        ):
            fn(*args, **kwargs)

        stream = torch.cuda.Stream(device=dev)
        side = torch.cuda.Stream(device=dev)
        ids1 = torch.arange(4 * 24, dtype=torch.int64, device=dev).view(4, 24) % table_rows
        ids2 = (torch.arange(4 * 24, dtype=torch.int64, device=dev).view(4, 24) + 77) % table_rows
        live = torch.tensor([4], dtype=torch.int32, device=dev)
        out1 = torch.empty((4, 24 * ROW_BYTES), dtype=torch.bfloat16, device=dev)
        out2 = torch.empty((4, 24 * ROW_BYTES), dtype=torch.bfloat16, device=dev)
        early1 = ids1.cpu().numpy().reshape(-1)
        early2 = ids2.cpu().numpy().reshape(-1)

        # Offer more than the 64 background queue slots, then submit both
        # foreground steps immediately. Overflow may drop prefetches.
        rng = np.random.default_rng(99)
        for _ in range(72):
            pf_ids = rng.integers(0, table_rows, size=(1024 * 24,), dtype=np.int64)
            r2.prefetch(pf_ids)

        t0 = time.monotonic()
        r1.stage(stream, ids1, 4 * 24, early1)
        r2.stage(side, ids2, 4 * 24, early2)
        with torch.cuda.stream(stream):
            r1.gather(out1, ids1, live)
        with torch.cuda.stream(side):
            r2.gather(out2, ids2, live)
        stream.synchronize()
        side.synchronize()
        elapsed = time.monotonic() - t0

        assert r1.failure() is None
        assert r2.failure() is None
        assert int(r1._control[r1.native.CTRL_ROWS_SEQ]) == 1
        assert int(r2._control[r2.native.CTRL_ROWS_SEQ]) == 1
        # Foreground step completed without draining all 64 queued cold prefetches first.
        assert elapsed < 1.5
    finally:
        r1.close()
        r2.close()
