# SPDX-License-Identifier: Apache-2.0
"""The rotary position tables of which only the rows in use have memory on one Spark."""

import ctypes
import mmap
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spark_ds41.direct_io import position_table
from spark_ds41.direct_io.position_table import AHEAD_ROWS, PositionLock, PositionTable
from spark_ds41.worker import mem_utils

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
    for end in (16_384, 50_000):
        table.lock(end)
        assert torch.equal(table.tensor[:end].view(torch.int32), values[:end].view(torch.int32))
    assert not list(tmp_path.iterdir())


def test_rope_gives_the_same_bits(tmp_path):
    from spark_ds41.tilelang.rope import rope_

    values = _values(50_000)
    table = PositionTable(values, str(tmp_path), locked_rows=16_384)
    table.lock(50_000)
    positions = torch.tensor([0, 7, 16_383, 16_384, 49_999], device="cuda")
    want = torch.randn(5, 64, 512, device="cuda").to(torch.bfloat16)
    got = want.clone()
    rope_(want, positions, values, 1, False)
    rope_(got, positions, table.tensor, 1, False)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


def _locked_bytes() -> int:
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) << 10 for line in f if line.startswith("VmLck"))


def _batch(*requests):
    """(request, rows already computed, rows of this step, prompt length) of each."""
    req_ids, computed, scheduled, prompts = zip(*requests)
    return SimpleNamespace(
        num_reqs=len(requests),
        req_ids=list(req_ids),
        num_computed_prefill_tokens_np=np.array(computed),
        num_scheduled_tokens=np.array(scheduled),
        prefill_len_np=np.array(prompts),
    )


def test_every_row_a_step_can_use_is_locked_before_it(tmp_path):
    before = _locked_bytes()
    tables = [PositionTable(_values(60_000), str(tmp_path), locked_rows=16_384) for _ in range(2)]
    assert _locked_bytes() - before == 2 * 16_384 * 256
    assert _resident(tables[0], 0, 16_384).all()
    assert not _resident(tables[0], 20_000, 60_000).any()
    lock = PositionLock(tables)
    lock.before_step(_batch(("short", 0, 4_000, 4_000)))
    assert _locked_bytes() - before == 2 * 16_384 * 256

    # A long prompt's rows, with its first chunk.
    lock.before_step(_batch(("long", 0, 4_000, 20_000), ("short", 4_000, 6, 4_000)))
    page = mmap.PAGESIZE
    assert lock.locked_rows == 20_000 + AHEAD_ROWS
    assert min(table.locked_rows for table in tables) >= lock.locked_rows
    assert _locked_bytes() - before == 2 * -(-lock.locked_rows * 256 // page) * page
    for table in tables:
        assert _resident(table, 0, lock.locked_rows).all()
        assert not _resident(table, lock.locked_rows + 2 * AHEAD_ROWS, 60_000).any()

    # Generated rows: always locked past the last one, drafts included.
    end = 20_000
    while end < 40_000:
        lock.before_step(_batch(("long", 20_000, 6, 20_000), ("short", 4_000, 6, 4_000)))
        end += 6
        assert min(table.locked_rows for table in tables) >= end + 64
    lock.drop("long")
    held = _locked_bytes()
    lock.before_step(_batch(("short", 4_000, 6, 4_000)))
    assert _locked_bytes() == held  # a step under way may still read them
    assert set(lock._past_prompt) == {"short"}


def test_a_request_at_the_end_of_the_table(tmp_path):
    table = PositionTable(_values(20_000), str(tmp_path), locked_rows=16_384)
    lock = PositionLock([table])
    lock.before_step(_batch(("full", 0, 20_000, 20_000)))
    assert table.locked_rows == 20_000 and _resident(table, 0, 20_000).all()
    lock.before_step(_batch(("full", 20_000, 1, 20_000)))


def test_rows_locked_later_have_their_values_and_are_registered(tmp_path):
    from cuda.bindings import runtime as cudart

    values = _values(50_001)
    table = PositionTable(values, str(tmp_path), locked_rows=1_000)
    for end in (1_001, 1_300, 30_000, 50_001):
        table.lock(end)
        assert table.locked_rows >= end
        assert torch.equal(table.tensor[:end], values[:end])
        for row in (0, end - 1):
            error, attributes = cudart.cudaPointerGetAttributes(table._base + row * table.row_bytes)
            assert error == cudart.cudaError_t.cudaSuccess
            assert attributes.type == cudart.cudaMemoryType.cudaMemoryTypeHost


def test_a_dropped_table_gives_its_memory_back(tmp_path):
    before = _locked_bytes()
    for _ in range(3):  # the next one may get the same addresses
        table = PositionTable(_values(20_000), str(tmp_path), locked_rows=1_000)
        table.lock(20_000)
        assert _locked_bytes() - before == 20_000 * 256 // mmap.PAGESIZE * mmap.PAGESIZE + mmap.PAGESIZE
        torch.cuda.synchronize()
        del table
        assert _locked_bytes() == before


def test_a_step_does_not_start_without_its_rows(tmp_path, monkeypatch):
    table = PositionTable(_values(30_000), str(tmp_path), locked_rows=16_384)
    lock = PositionLock([table])
    monkeypatch.setattr(mem_utils, "mlock_memory", lambda *_: False)
    with pytest.raises(RuntimeError, match="cannot lock"):
        lock.before_step(_batch(("long", 0, 4_000, 20_000)))


def test_a_table_that_cannot_be_locked_stays_in_gpu_memory(tmp_path, monkeypatch):
    import vllm.distributed

    from spark_ds41 import cluster_features

    monkeypatch.setattr(vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 1)
    config = SimpleNamespace(enabled=True, cache_dir=str(tmp_path))
    monkeypatch.setattr(cluster_features, "get_expert_offload_config", lambda: config)
    monkeypatch.setattr(mem_utils, "mlock_memory", lambda *_: False)
    rotary = torch.nn.Module()
    rotary.register_buffer("cos_sin_cache", _values(1_000), persistent=False)
    before = rotary.cos_sin_cache
    position_table.keep_in_file(rotary)
    assert rotary.cos_sin_cache is before
    assert getattr(rotary, "position_table", None) is None


@pytest.mark.parametrize("enabled,world,moves", [(True, 1, True), (True, 2, False), (False, 1, False)])
def test_only_one_spark_with_expert_slots_moves_its_table(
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
