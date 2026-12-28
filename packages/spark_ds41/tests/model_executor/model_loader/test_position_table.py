# SPDX-License-Identifier: Apache-2.0
"""The rotary position tables that lie in a file on one Spark."""

import ctypes
import mmap
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spark_ds41.direct_io import position_table
from spark_ds41.direct_io.position_table import AHEAD_ROWS, PositionReader, PositionTable

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _values(rows: int) -> torch.Tensor:
    angle = torch.arange(rows, dtype=torch.float32, device="cuda")[:, None] * torch.linspace(
        1.0, 0.01, 32, device="cuda"
    )
    return torch.cat((angle.cos(), angle.sin()), dim=-1)


def _resident(table: PositionTable, first: int, end: int) -> np.ndarray:
    address = np.frombuffer(table._map, dtype=np.uint8).ctypes.data
    begin = first * table.row_bytes // mmap.PAGESIZE * mmap.PAGESIZE
    length = end * table.row_bytes - begin
    pages = (ctypes.c_ubyte * -(-length // mmap.PAGESIZE))()
    libc = ctypes.CDLL(None, use_errno=True)
    assert libc.mincore(ctypes.c_void_p(address + begin), ctypes.c_size_t(length), pages) == 0
    return np.frombuffer(pages, dtype=np.uint8) & 1


def test_the_gpu_reads_the_same_values(tmp_path):
    values = _values(50_000)
    table = PositionTable(values, str(tmp_path), locked_rows=16_384)
    assert table.tensor.device == values.device and table.tensor.shape == values.shape
    assert torch.equal(table.tensor.view(torch.int32), values.view(torch.int32))
    assert not list(tmp_path.iterdir())


def test_rope_gives_the_same_bits(tmp_path):
    from spark_ds41.tilelang.rope import rope_

    values = _values(50_000)
    table = PositionTable(values, str(tmp_path), locked_rows=16_384)
    positions = torch.tensor([0, 7, 16_383, 16_384, 49_999], device="cuda")
    want = torch.randn(5, 64, 512, device="cuda").to(torch.bfloat16)
    got = want.clone()
    rope_(want, positions, values, 1, False)
    rope_(got, positions, table.tensor, 1, False)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


def test_the_first_rows_stay_and_the_others_come_when_a_request_nears_them(tmp_path):
    table = PositionTable(_values(60_000), str(tmp_path), locked_rows=16_384)
    assert _resident(table, 0, 16_384).all()
    assert not _resident(table, 20_000, 60_000).any()
    reader = PositionReader([table])

    def wait_for(first: int, end: int) -> None:
        deadline = time.monotonic() + 10
        while not _resident(table, first, end).all():
            assert time.monotonic() < deadline
            time.sleep(0.01)

    reader.add("short", 0, 4_000)
    reader.add("long", 0, 20_000)
    wait_for(16_384, 20_000 + AHEAD_ROWS)
    assert not _resident(table, 20_000 + 2 * AHEAD_ROWS, 60_000).any()
    for _ in range(AHEAD_ROWS // 8 + 1):
        reader.advance("long", 8)
        reader.advance("short", 8)
    wait_for(20_000 + AHEAD_ROWS, 20_000 + 3 * AHEAD_ROWS // 2)
    reader.drop("long")
    reader.advance("long", 1 << 20)
    assert set(reader._requests) == {"short"}
    assert reader._requests["short"][1] == 16_384  # nothing was read for it


def test_a_request_past_the_table_reads_to_its_end(tmp_path):
    table = PositionTable(_values(20_000), str(tmp_path), locked_rows=16_384)
    reader = PositionReader([table])
    reader.add("full", 0, 20_000)
    deadline = time.monotonic() + 10
    while not _resident(table, 0, 20_000).all():
        assert time.monotonic() < deadline
        time.sleep(0.01)
    reader.add("restored", 19_999, 20_000)


@pytest.mark.parametrize("enabled,world,moves", [(True, 1, True), (True, 2, False), (False, 1, False)])
def test_only_one_spark_with_expert_slots_keeps_its_table_in_a_file(
    tmp_path, monkeypatch, enabled, world, moves
):
    import vllm.distributed

    from spark_ds41 import cluster_features

    monkeypatch.setattr(vllm.distributed, "get_tensor_model_parallel_world_size", lambda: world)
    config = SimpleNamespace(enabled=enabled, cache_dir=str(tmp_path))
    monkeypatch.setattr(cluster_features, "get_expert_offload_config", lambda: config)
    rotary = torch.nn.Module()
    rotary.register_buffer("cos_sin_cache", _values(1_000), persistent=False)
    before = rotary.cos_sin_cache
    position_table.keep_in_file(rotary)
    assert (rotary.cos_sin_cache is not before) is moves
    kept = rotary.cos_sin_cache
    position_table.keep_in_file(rotary)  # the next layer that shares it
    assert rotary.cos_sin_cache is kept
    assert torch.equal(kept, before)
