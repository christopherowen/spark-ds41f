# SPDX-License-Identifier: Apache-2.0
"""The token table read by the GPU from a mapping of its checkpoint file."""

import mmap
import os
import threading
import time
from dataclasses import replace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from spark_ds41.direct_io import mapped_table
from spark_ds41.direct_io.weight_transfer import safetensors_file_sources


def test_row_runs_cover_the_rows_and_join_neighbours():
    ids = np.array([0, 1, 2, 50, 90, 91])
    assert mapped_table.row_runs(ids) == [(0, 3), (50, 51), (90, 92)]
    assert mapped_table.row_runs(ids, most=2) == [(0, 2), (2, 3), (50, 51), (90, 92)]
    assert mapped_table.row_runs(np.arange(5), most=2) == [(0, 2), (2, 4), (4, 5)]
    assert mapped_table.row_runs(np.array([], dtype=np.int64)) == []


@pytest.fixture
def table_file(tmp_path):
    generator = torch.Generator().manual_seed(3)
    table = torch.randint(-32768, 32767, (4096, 512), generator=generator, dtype=torch.int16)
    table = table.view(torch.bfloat16)
    path = tmp_path / "model.safetensors"
    for name in ("z", 9 * "z"):  # with one of them the table starts at a multiple of 16
        save_file({"embed.weight": table, name: torch.zeros(24, dtype=torch.uint8)}, path)
        source = safetensors_file_sources(str(path))["embed.weight"]
        if source.offset % 16 == 0:
            return table, source
    raise AssertionError(source)


def _drop(table: mapped_table.MappedTable, source) -> None:
    table._map.madvise(mmap.MADV_DONTNEED)
    fd = os.open(source.path, os.O_RDONLY)
    os.fsync(fd)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("fetched", [False, True])
def test_lookups_return_the_files_bits(table_file, fetched):
    pytest.importorskip("tilelang")
    from spark_ds41.tilelang.embedding import vocab_embedding

    want, source = table_file
    table = mapped_table.MappedTable(source, torch.device("cuda"))
    assert table.tensor.shape == want.shape and table.tensor.dtype == want.dtype
    for seed, count in enumerate((1, 5, 700)):
        ids = torch.randint(0, 4096, (count,), generator=torch.Generator().manual_seed(seed))
        _drop(table, source)
        if fetched:
            table.fetch(ids.numpy())
        out = torch.empty((count, 512), dtype=torch.bfloat16, device="cuda")
        vocab_embedding(ids.cuda(), table.tensor, out, 0, 4096, 0, 4096, 4096)
        assert torch.equal(out.cpu().view(torch.int16), want[ids].view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_prompts_are_read_before_the_rest_of_the_table(table_file, monkeypatch):
    _, source = table_file
    read, reached = [], threading.Event()

    def record(self, runs):
        read.append(runs)
        if len(read) == 3:
            self.fetch(np.array([7]))
        if runs == [(4095, 4096)]:
            reached.set()

    monkeypatch.setattr(mapped_table.MappedTable, "_read", record)
    table = mapped_table.MappedTable(source, torch.device("cuda"))
    table.fetch(np.array([5, 9, 9, 4000, -1, 5000]))
    while len(read) < 10:
        time.sleep(0.01)
    table.fetch(np.array([4095]))
    assert reached.wait(10)
    assert read[:5] == [[(5, 6), (9, 10), (4000, 4001)], [(0, 512)], [(512, 1024)], [(7, 8)], [(1024, 1536)]]
    assert read[-2:] == [[(3584, 4096)], [(4095, 4096)]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_truncated_file_is_refused(table_file):
    _, source = table_file
    os.truncate(source.path, source.offset + 1000)
    with pytest.raises(ValueError, match="ends inside"):
        mapped_table.MappedTable(source, torch.device("cuda"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_rows_the_lookup_cannot_load_are_refused(table_file):
    _, source = table_file
    with pytest.raises(ValueError, match="multiple of 16"):
        mapped_table.MappedTable(replace(source, offset=source.offset + 8), torch.device("cuda"))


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
