# SPDX-License-Identifier: Apache-2.0
"""Regression tests for explicit ``is_prefill`` Engram row-cache insertion on
wide (>64-token) multi-stream decode steps (#1512)."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest
import torch

from spark_ds41.engram_rows.rows import ALL_COLUMNS, ROW_BYTES, SCALE_BYTES, EngramDiskRows


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_wide_decode_step_above_64_tokens_caches_rows_when_is_prefill_is_false(
    tmp_path: Path,
):
    """Under ``**kw``, a 96-token (>64) multi-stream decode step
    must insert missed rows with decode retention rather than being
    misclassified as prefill and skipped once cache ways reach usage >= 2."""
    table_rows = 4096
    rng = np.random.default_rng(1512)
    w_path = tmp_path / "w.bin"
    s_path = tmp_path / "s.bin"
    w_path.write_bytes(rng.integers(0, 100, size=(table_rows, ROW_BYTES), dtype=np.uint8).tobytes())
    s_path.write_bytes(np.full((table_rows, SCALE_BYTES), 127, dtype=np.uint8).tobytes())

    dev = torch.device("cuda", torch.cuda.current_device())
    # 64-row cache = 16 sets x 4 ways (set index = row & 15).
    rows = EngramDiskRows(
        device=dev,
        table_rows=table_rows,
        shard_start=0,
        shard_end=table_rows,
        max_lookups=128 * 24,
        columns=ALL_COLUMNS,
        cache_rows=64,
    )
    try:
        rows.add_source(str(w_path), 0, scale=False)
        rows.add_source(str(s_path), 0, scale=True)
        stream = torch.cuda.current_stream(dev)
        kw = {"is_prefill": False} if "is_prefill" in inspect.signature(rows.stage).parameters else {}

        def _set_idx(r: int) -> int:
            h = (r * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            return int((h ^ (h >> 32)) & 15)

        same_set = [r for r in range(table_rows) if _set_idx(r) == 0][:5]
        assert len(same_set) == 5
        probe_row = same_set[4]

        # Fill all 4 ways of set 0 and touch them twice so their usage reaches >= 2
        # (where prefill misses are skipped by ple_cache_insert!).
        seed_ids = np.zeros((4, 24), dtype=np.int64)
        for i, r in enumerate(same_set[:4]):
            seed_ids[i, :] = r
        seed_gpu = torch.as_tensor(seed_ids, device=dev)
        live4 = torch.tensor([4], dtype=torch.int32, device=dev)
        out4 = torch.empty((4, 24 * ROW_BYTES), dtype=torch.bfloat16, device=dev)
        for _ in range(2):
            rows.stage(stream, seed_gpu, 4 * 24, seed_ids.reshape(-1), **kw)
            rows.gather(out4, seed_gpu, live4)
            stream.synchronize()

        # Now run a 96-token (> 64!) decode step requesting row 64 (also in set 0).
        wide_ids = np.full((96, 24), probe_row, dtype=np.int64)
        wide_gpu = torch.as_tensor(wide_ids, device=dev)
        live96 = torch.tensor([96], dtype=torch.int32, device=dev)
        out96 = torch.empty((96, 24 * ROW_BYTES), dtype=torch.bfloat16, device=dev)
        rows.stage(stream, wide_gpu, 96 * 24, wide_ids.reshape(-1), **kw)
        rows.gather(out96, wide_gpu, live96)
        stream.synchronize()

        before_hits = rows.stats()["cache_hits"]
        # Repeat row 64: because the 96-token step had **kw, row 64
        # MUST have been inserted into set 0 and now hit 100% from cache!
        probe_ids = np.full((1, 24), probe_row, dtype=np.int64)
        probe_gpu = torch.as_tensor(probe_ids, device=dev)
        live1 = torch.tensor([1], dtype=torch.int32, device=dev)
        out1 = torch.empty((1, 24 * ROW_BYTES), dtype=torch.bfloat16, device=dev)
        rows.stage(stream, probe_gpu, 24, probe_ids.reshape(-1), **kw)
        rows.gather(out1, probe_gpu, live1)
        stream.synchronize()

        after_hits = rows.stats()["cache_hits"]
        assert after_hits - before_hits == 24
    finally:
        rows.close()
