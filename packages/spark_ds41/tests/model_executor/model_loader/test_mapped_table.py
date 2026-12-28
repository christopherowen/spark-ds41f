# SPDX-License-Identifier: Apache-2.0
"""The token table read by the GPU from a mapping of its checkpoint file."""

import mmap
import os
import time

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from spark_ds41.direct_io import mapped_table
from spark_ds41.direct_io.weight_transfer import safetensors_file_sources

PAGE = mmap.PAGESIZE


def test_page_runs_cover_the_rows_and_join_neighbours():
    base, row = 5 * PAGE + 1000, 10240
    ids = np.array([0, 1, 2, 50, 90, 91])
    runs = mapped_table.page_runs(ids, base, row)
    assert len(runs) == 3
    for address, length in runs:
        assert address % PAGE == 0 and length % PAGE == 0
    for i in ids:
        first, last = base + int(i) * row, base + int(i + 1) * row
        assert any(a <= first and last <= a + n for a, n in runs)
    covered = sum(n for _, n in runs)
    assert covered <= len(ids) * row + 2 * PAGE * len(runs)
    assert mapped_table.page_runs(np.array([], dtype=np.int64), base, row) == []


@pytest.fixture
def table_file(tmp_path):
    generator = torch.Generator().manual_seed(3)
    table = torch.randint(-32768, 32767, (4096, 512), generator=generator, dtype=torch.int16)
    table = table.view(torch.bfloat16)
    path = tmp_path / "model.safetensors"
    save_file({"a": torch.zeros(24, dtype=torch.uint8), "embed.weight": table}, path)
    return table, safetensors_file_sources(str(path))["embed.weight"]


def _drop(table: mapped_table.MappedTable, source) -> None:
    table._map.madvise(mmap.MADV_DONTNEED)
    fd = os.open(source.path, os.O_RDONLY)
    os.fsync(fd)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("fetched", [False, True])
def test_lookups_return_the_files_bits(table_file, monkeypatch, fetched):
    pytest.importorskip("tilelang")
    from spark_ds41.tilelang.embedding import vocab_embedding

    want, source = table_file
    monkeypatch.setattr(mapped_table, "COMMON_ROWS", 16)
    table = mapped_table.MappedTable(source, torch.device("cuda"))
    assert table.tensor.shape == want.shape and table.tensor.dtype == want.dtype
    for seed, count in enumerate((1, 5, 700)):
        ids = torch.randint(0, 4096, (count,), generator=torch.Generator().manual_seed(seed))
        time.sleep(0.05)
        _drop(table, source)
        if fetched:
            table._asked[:] = False
            table.fetch(ids.numpy())
        out = torch.empty((count, 512), dtype=torch.bfloat16, device="cuda")
        vocab_embedding(ids.cuda(), table.tensor, out, 0, 4096, 0, 4096, 4096)
        assert torch.equal(out.cpu().view(torch.int16), want[ids].view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_each_row_is_asked_for_once(table_file, monkeypatch):
    _, source = table_file
    monkeypatch.setattr(mapped_table, "COMMON_ROWS", 8)
    monkeypatch.setattr(mapped_table.MappedTable, "_reader", lambda self: None)
    table = mapped_table.MappedTable(source, torch.device("cuda"))
    assert table._queue.get_nowait().tolist() == list(range(8))
    table.fetch(np.array([5, 9, 9, 4000, -1, 5000]))
    assert table._queue.get_nowait().tolist() == [9, 4000]
    table.fetch(np.array([9, 4000]))
    assert table._queue.empty()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_truncated_file_is_refused(table_file):
    _, source = table_file
    os.truncate(source.path, source.offset + 1000)
    with pytest.raises(ValueError, match="ends inside"):
        mapped_table.MappedTable(source, torch.device("cuda"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_embedding_layer_takes_the_mapping(table_file, monkeypatch):
    pytest.importorskip("tilelang")
    from types import SimpleNamespace

    from vllm.model_executor.layers import vocab_parallel_embedding as vllm_embedding

    from spark_ds41.direct_io.weight_transfer import file_source_tensor
    from spark_ds41.tilelang import embedding

    class Layer(torch.nn.Module):
        pass

    want, source = table_file
    monkeypatch.setattr(vllm_embedding, "VocabParallelEmbedding", Layer)
    monkeypatch.setattr(embedding, "_reads_rows_from_file", lambda: True)
    layer = Layer()
    layer.shard_indices = SimpleNamespace(
        org_vocab_start_index=0, org_vocab_end_index=4096, num_org_vocab_padding=0,
        added_vocab_start_index=4096, added_vocab_end_index=4096,
    )
    method = embedding.TileLangEmbeddingMethod()
    method.create_weights(layer, 512, [4096], 512, 4096, torch.bfloat16)
    assert layer.weight.is_meta
    with pytest.raises(ValueError, match="of the checkpoint"):
        layer.weight.weight_loader(layer.weight, want)
    layer.weight.weight_loader(layer.weight, file_source_tensor(source))
    method.process_weights_after_loading(layer)
    assert layer.weight.is_cuda and not hasattr(layer, "packed_bf16_exponent_base")
    ids = torch.tensor([[1, 4095], [17, 17]], device="cuda")
    out = method.embedding(layer, ids)
    assert out.shape == (2, 2, 512)
    assert torch.equal(out.cpu().view(torch.int16), want[ids.cpu()].view(torch.int16))
