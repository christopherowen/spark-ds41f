# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import functools
import gc
import json
import pickle
import time
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from vllm.config.engram import EngramConfig
from vllm.config.load import LoadConfig
from vllm.model_executor.model_loader import default_loader, weight_utils
from vllm.model_executor.models.utils import WeightsMapper
from spark_ds41.model import engram as engram_module
from spark_ds41.model.engram import (
    Engram,
    NgramHashState,
    ParallelEngramEmbedding,
)
from spark_ds41.tilelang import engram_hash as native
from spark_ds41.tilelang import engram_rows as engram_rows_module
from spark_ds41.model.dspark import DSparkDeepseekV4ForCausalLM
from spark_ds41.model.model import (
    DeepseekV4Model,
    DeepseekV41LLMForCausalLM,
)
from spark_ds41.model.model_state import DeepseekV41ModelState
from spark_ds41.model.vl_model import (
    DeepseekV41ForCausalLM,
    _make_deepseek_v4_vl_weights_mapper,
)
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.workspace import collect_cuda_graph_capture_resources

# The smallest width the TileLang gate takes: a multiple of its 256 threads' 4-wide
# vectors (the model's is 4096).
HIDDEN = 1024


@contextmanager
def _frozen_kernels(reason):
    """Refuse every TileLang kernel not yet compiled, as serving does after kernel
    preparation (capture compiles nothing)."""
    from tilelang.cache import freeze, thaw

    freeze(reason)
    try:
        yield
    finally:
        thaw()


@pytest.fixture
def tiny_engram_checkpoint(tmp_path, dist_init):
    """Real target modules, omitting unrelated attention/MoE."""
    # Both global row counts leave two padded rows on the final TP4 shard.
    geometry = native.build_geometry(base_table_size=19, compressed_vocab_size=32)
    caps = tuple(
        native.Caps(
            device="cuda",
            max_tokens=8,
            max_seqs=2,
            max_requests=2,
            vocab_size=32,
            layer_id=layer_id,
            tp_size=1,
            tp_rank=0,
        )
        for layer_id in geometry.layer_ids
    )
    config = SimpleNamespace(
        hidden_size=HIDDEN,
        hc_mult=4,
        rms_norm_eps=1e-6,
        num_attention_heads=1,
    )
    weights = {}
    paths = []
    for index, cap in enumerate(caps):
        prefix = f"layers.{cap.layer_id}.engram."
        rows = torch.arange(geometry.num_embeddings[index])[:, None]
        table = (rows.remainder(7) + index + 1).expand(-1, 256)
        layer_weights = {
            prefix + "embed.weight": table.to(torch.float8_e4m3fn).contiguous(),
            prefix + "embed.scale": torch.arange(124, 132, dtype=torch.uint8)
            .expand(geometry.num_embeddings[index], -1)
            .contiguous()
            .view(torch.float8_e8m0fnu),
            prefix + "q_weight": torch.full((4, HIDDEN), 0.5, dtype=torch.bfloat16),
            prefix + "k_weight": torch.full((4, HIDDEN), 0.25, dtype=torch.bfloat16),
            prefix + "wkv.weight": torch.full(
                (5 * HIDDEN, 6144), (index + 1) / 8192, dtype=torch.bfloat16
            ),
        }
        path = tmp_path / f"layer-{index}.safetensors"
        save_file(layer_weights, str(path))
        paths.append(path)
        weights.update(layer_weights)

    def make_model(memory, *, tp_size=1, tp_rank=0):
        local_caps = tuple(
            replace(cap, tp_size=tp_size, tp_rank=tp_rank) for cap in caps
        )
        layout = SimpleNamespace(
            caps=local_caps,
            layer_ids=geometry.layer_ids,
            geometry=geometry,
            token_map=list(range(32)),
            table_memory=memory,
        )
        target = DeepseekV4Model.__new__(DeepseekV4Model)
        nn.Module.__init__(target)
        target.config = config
        target.disk_engram = memory == "disk"
        target.file_backed_engram = memory in ("ram", "disk")
        target.engram_layout = layout
        target.start_layer, target.end_layer = 0, max(layout.layer_ids) + 1
        target.layers = nn.ModuleList(nn.Module() for _ in range(target.end_layer))
        old_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            with torch.device("cuda"):
                for index, layer_id in enumerate(layout.layer_ids):
                    target.layers[layer_id].engram = Engram(
                        config,
                        None,
                        layout,
                        index,
                        False,
                        f"model.layers.{layer_id}.engram",
                    )
        finally:
            torch.set_default_dtype(old_dtype)
        target.engram_hash = NgramHashState(None, layout, None)
        if memory == "disk":
            target.register_engram_hashes()
        target.get_expert_mapping = lambda: []
        language = DeepseekV41LLMForCausalLM.__new__(DeepseekV41LLMForCausalLM)
        nn.Module.__init__(language)
        language.model = target
        language.hf_to_vllm_mapper = WeightsMapper()
        root = DeepseekV41ForCausalLM.__new__(DeepseekV41ForCausalLM)
        nn.Module.__init__(root)
        # The image span's learned delimiters, which loading stacks into a table.
        root.embed_dtype = torch.bfloat16
        for name in ("image_start", "image_end", "image_newline"):
            setattr(
                root,
                name,
                nn.Parameter(
                    torch.zeros(config.hidden_size, device="cuda"), requires_grad=False
                ),
            )
        root.language_model = language
        root.hf_to_vllm_mapper = _make_deepseek_v4_vl_weights_mapper(
            "fp4", "weight_scale_inv"
        )
        return root, target

    return make_model, weights, paths


def _engrams(target):
    return tuple(
        target.layers[index].engram for index in target.engram_layout.layer_ids
    )


def _load_checkpoint(root, directory, load_format="safetensors"):
    loader = default_loader.DefaultModelLoader(
        LoadConfig(load_format=load_format, use_tqdm_on_load=False)
    )
    with torch.no_grad():
        loaded = root.load_weights(
            loader.get_all_weights(
                SimpleNamespace(model=str(directory), revision=None), root
            )
        )
        root.process_weights_after_loading()
        return loaded


def _prepare_engram(target):
    """Declare every table's TileLang row kernels (outside a runner they compile now):
    a disk table's step kernel, a resident table's gather."""
    for engram in _engrams(target):
        engram.embed_tokens.declare_kernels()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "load_format", ["safetensors", "fastsafetensors", "instanttensor"]
)
@pytest.mark.parametrize("table_memory", ["disk", "ram"])
def test_engram_descriptor_loading_preserves_ordinary_weights(
    tiny_engram_checkpoint,
    tmp_path,
    monkeypatch,
    load_format,
    table_memory,
):
    """Raw table entries never reach payload readers or placeholder parameters."""
    monkeypatch.setattr(engram_module, "ENGRAM_PACKED_DIR", "")
    make_model, weights, _ = tiny_engram_checkpoint
    root, target = make_model(table_memory)
    real_open = weight_utils.safe_open

    @contextmanager
    def guarded_open(*args, **kwargs):
        with real_open(*args, **kwargs) as archive:

            class GuardedArchive:
                def __getattr__(self, name):
                    return getattr(archive, name)

                def get_tensor(self, name):
                    assert not root.checkpoint_file_weight_filter(name)
                    return archive.get_tensor(name)

            yield GuardedArchive()

    def forbid_bulk(*args, **kwargs):
        raise AssertionError("mixed Engram file reached bulk payload loading")

    monkeypatch.setattr(weight_utils, "safe_open", guarded_open)
    monkeypatch.setattr(default_loader, f"{load_format}_weights_iterator", forbid_bulk)
    _load_checkpoint(root, tmp_path, load_format)
    _prepare_engram(target)
    for layer_id, engram in zip(target.engram_layout.layer_ids, _engrams(target)):
        for name in ("q_weight", "k_weight", "wkv.weight"):
            actual = engram.get_parameter(name)
            torch.testing.assert_close(
                actual.cpu(), weights[f"layers.{layer_id}.engram.{name}"]
            )
        indices = torch.arange(24, device="cuda").expand(4, -1).contiguous()
        count = torch.tensor([3], dtype=torch.int32, device="cuda")
        if table_memory == "disk":
            # The model's hash writes the layer's IDs and live count in place.
            engram.embed_tokens.hashes[:4].copy_(indices)
            engram.embed_tokens.num_tokens.copy_(count)
            engram.stage_rows(4, torch.cuda.current_stream())
            engram.embed_tokens.gather_rows(engram.staged_rows)
        else:
            engram.embed_tokens.lookup(indices[:3], engram.staged_rows)
        table = weights[f"layers.{layer_id}.engram.embed.weight"].float()
        expected = table[:24] * torch.pow(2.0, torch.arange(-3, 5)).repeat_interleave(
            32
        )
        torch.testing.assert_close(
            engram.staged_rows[:3].cpu(),
            expected.reshape(1, -1).expand(3, -1).to(torch.bfloat16),
            rtol=0,
            atol=0,
        )
        assert torch.count_nonzero(engram.staged_rows[3:]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("tp_rank", [0, 3])
@torch.inference_mode()
def test_ram_engram_checkpoint_tp4_graph_reads_live_host_aliases(
    tiny_engram_checkpoint, tmp_path, tp_rank
):
    """Packed host planes survive model deletion and are read afresh on replay."""
    from cuda.bindings import runtime as cudart

    make_model, weights, paths = tiny_engram_checkpoint
    root, target = make_model("ram", tp_size=4, tp_rank=tp_rank)
    _load_checkpoint(root, tmp_path)
    _prepare_engram(target)
    embedding = _engrams(target)[0].embed_tokens
    caps = embedding.caps
    shard_rows = embedding.shard_rows
    table_rows = embedding.table_rows
    shard_start = embedding.shard_start
    shard_end = embedding.shard_end
    prefix = f"layers.{caps.layer_id}.engram.embed."
    source_weight = weights[prefix + "weight"]
    source_scale = weights[prefix + "scale"].view(torch.uint8)
    host_weight = embedding.weight_load_view
    host_scale = embedding.weight_scale_load_view
    local_rows = min(shard_rows, table_rows - shard_start)
    for actual, source in (
        (host_weight, source_weight),
        (host_scale, source_scale),
    ):
        assert actual.device.type == "cpu"
        torch.testing.assert_close(
            actual[:local_rows].view(torch.uint8),
            source[shard_start : shard_start + local_rows].view(torch.uint8),
            rtol=0,
            atol=0,
        )
        assert torch.count_nonzero(actual[local_rows:].view(torch.uint8)) == 0
    assert embedding.mapped_host_nbytes == shard_rows * (256 + 8)
    pointers = (
        (embedding.weight.data_ptr(), host_weight.data_ptr()),
        (embedding.weight_scale_inv.data_ptr(), host_scale.data_ptr()),
    )

    def assert_mapped_pointers():
        with torch.cuda.device(caps.device):
            for device_pointer, host_pointer in pointers:
                error, attributes = cudart.cudaPointerGetAttributes(device_pointer)
                assert error == cudart.cudaError_t.cudaSuccess
                assert attributes.type == cudart.cudaMemoryType.cudaMemoryTypeHost
                assert int(attributes.devicePointer) == device_pointer
                assert int(attributes.hostPointer) == host_pointer

    assert_mapped_pointers()
    ids_cpu = torch.tensor(
        [
            [
                shard_start,
                min(shard_end, table_rows) - 1,
                shard_start - 1,
                shard_end,
                table_rows,
                -1,
            ]
            * 4
        ]
        * 4,
        dtype=torch.int64,
    )
    ids = ids_cpu.to(caps.device)
    out = torch.full(
        (caps.max_tokens, 6144),
        float("nan"),
        dtype=torch.bfloat16,
        device=caps.device,
    )
    decoded = source_weight.float() * torch.pow(
        2.0, source_scale.float() - 127
    ).repeat_interleave(32, dim=1)

    def expected_output():
        expected = torch.zeros((caps.max_tokens, 24, 256), dtype=torch.bfloat16)
        owned = (
            (ids_cpu >= shard_start) & (ids_cpu < shard_end) & (ids_cpu < table_rows)
        )
        expected[: len(ids_cpu)][owned] = decoded[ids_cpu[owned]].to(torch.bfloat16)
        return expected.view(caps.max_tokens, 6144)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    resources = []
    with _frozen_kernels("RAM Engram graph replay"):
        try:
            with torch.cuda.stream(stream):
                embedding.lookup(ids, out)
                stream.synchronize()
                torch.testing.assert_close(out.cpu(), expected_output(), rtol=0, atol=0)
                with (
                    collect_cuda_graph_capture_resources() as resources,
                    torch.cuda.graph(graph, stream=stream),
                ):
                    embedding.lookup(ids, out)
                # No checkpoint file or model reference is needed after capture.
                # Only the graph resource collector may retain the mapped owners.
                del embedding, target, root
                for path in paths:
                    path.unlink()
                gc.collect()
                assert_mapped_pointers()
                graph.replay()
                stream.synchronize()
                torch.testing.assert_close(out.cpu(), expected_output(), rtol=0, atol=0)

                # Finish every GPU read before mutating write-combined CPU aliases.
                # Change both planes to detect a stale device copy of either one.
                torch.cuda.synchronize(caps.device)
                host_weight[0].copy_(torch.full((256,), -4.0).to(torch.float8_e4m3fn))
                host_scale[0].view(torch.uint8).fill_(129)
                decoded[shard_start].fill_(-16.0)
                graph.replay()
                stream.synchronize()
                torch.testing.assert_close(out.cpu(), expected_output(), rtol=0, atol=0)

                ids_cpu.fill_(-1)
                ids.copy_(ids_cpu)
                graph.replay()
                stream.synchronize()
                torch.testing.assert_close(out.cpu(), expected_output(), rtol=0, atol=0)
        finally:
            stream.synchronize()
            graph.reset()
            resources.clear()


def _settled_reader_stats(model, timeout_s: float = 30.0) -> list[dict]:
    """Each disk table's reader counters once it has served every queued step. The
    worker updates them just after publishing a step, so a snapshot taken while the
    GPU is still on its way (or the second table is still being read) would race."""
    torch.cuda.synchronize()
    deadline = time.monotonic() + timeout_s
    while True:
        stats = [engram.embed_tokens.disk_rows.stats() for engram in _engrams(model)]
        if all(s["queued"] == 0 for s in stats) or time.monotonic() > deadline:
            return stats
        time.sleep(0.001)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_disk_engram_preparation_refreshes_graph_and_rejects_stale_rows(
    tiny_engram_checkpoint,
    tmp_path,
    monkeypatch,
):
    """Accepted GPU history, images, padding and failures cross the eager boundary."""
    monkeypatch.setattr(engram_module, "ENGRAM_PACKED_DIR", "")
    monkeypatch.setattr(engram_module, "ENGRAM_ROW_CACHE_ROWS", 0)
    make_model, weights, paths = tiny_engram_checkpoint
    # The reader serves rows it has read before from its row cache (a checkpoint
    # is immutable while serving). Every step of this test reads the files, so
    # the truncation below is read.
    monkeypatch.setattr(
        engram_module,
        "EngramDiskRows",
        functools.partial(engram_module.EngramDiskRows, cache_rows=0),
    )
    root, target = make_model("disk")
    resident_root, resident = make_model("device")
    _load_checkpoint(root, tmp_path)
    with torch.no_grad():
        resident_root.load_weights(weights.items())
        for engram in (*_engrams(target), *_engrams(resident)):
            engram.process_weights_after_loading()
    _prepare_engram(target)
    _prepare_engram(resident)

    state = DeepseekV41ModelState.__new__(DeepseekV41ModelState)
    state.steering, state.steered_requests = None, None
    state.ced_state = None
    state.lookback_token_ids = torch.empty(2, 3, dtype=torch.int32, device="cuda")
    state.disk_engram_models = (target,)
    state._prefill_tokens = {}
    state._host_engram_hash = None
    monkeypatch.setattr(DefaultModelState, "prepare_inputs", lambda *args: {})
    monkeypatch.setattr(DefaultModelState, "prepare_dummy_inputs", lambda *args: {})
    batch = SimpleNamespace(
        input_ids=torch.zeros(4, dtype=torch.int32, device="cuda"),
        query_start_loc=torch.tensor([0, 2, 2], dtype=torch.int32, device="cuda"),
        idx_mapping=torch.tensor([0], dtype=torch.int32, device="cuda"),
        has_prefill=False,
    )
    req_states = SimpleNamespace(
        num_computed_tokens=SimpleNamespace(
            gpu=torch.tensor([3, 4], dtype=torch.int32, device="cuda")
        ),
        all_token_ids=SimpleNamespace(
            gpu=torch.tensor(
                [[5, 9, 13, 17, 19, 23], [4, 129264, 6, 8, 10, 12]],
                dtype=torch.int32,
                device="cuda",
            )
        ),
    )
    hidden = torch.ones(4, 4, HIDDEN, dtype=torch.bfloat16, device="cuda")

    def consume():
        # The gate takes the token ids: the image sentinel's rows pass.
        return tuple(
            engram(hidden, target.prepared_engram_hashes[:4, index], batch.input_ids)
            for index, engram in enumerate(_engrams(target))
        )

    with pytest.raises(RuntimeError, match="not prepared"):
        consume()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode(), torch.cuda.stream(stream):

        def forbid_lookup(*args, **kwargs):
            raise AssertionError("capture preparation/consumer performed table lookup")

        with monkeypatch.context() as capture_guard:
            capture_guard.setattr(
                engram_rows_module, "engram_resident_lookup", forbid_lookup
            )
            state.prepare_dummy_inputs(2, 4)
            for _ in range(3):
                consume()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                actual = consume()
            graph.replay()
            for output in actual:
                torch.testing.assert_close(output, hidden, rtol=0, atol=0)
        for ids, request, accepted, live in (
            ([11, 12, 31, 31], 0, 3, 2),
            ([21, 22, 23, 31], 0, 4, 3),
            ([7, 129264, 9, 31], 1, 3, 3),
            ([25, 31, 31, 31], 0, 1, 1),
        ):
            batch.input_ids.copy_(torch.tensor(ids, dtype=torch.int32, device="cuda"))
            batch.idx_mapping.fill_(request)
            req_states.num_computed_tokens.gpu[request] = accepted
            batch.query_start_loc[1:].fill_(live)
            state.prepare_inputs(batch, req_states)
            # Replay immediately, before reference work can hide a late lookup.
            graph.replay()
            immediate = tuple(output.clone() for output in actual)
            # Build expected lookback independently of the serving gather kernel.
            history = torch.full((2, 3), -1, dtype=torch.int32, device="cuda")
            width = min(accepted, 3)
            history[0, 3 - width :] = req_states.all_token_ids.gpu[
                request, accepted - width : accepted
            ]
            hashes = resident.engram_hash(
                batch.input_ids, None, batch.query_start_loc, history
            )
            for index, engram in enumerate(_engrams(resident)):
                engram.prepare_embeddings(hashes[:, index])
            stats = _settled_reader_stats(target)
            graph.replay()
            assert stats == _settled_reader_stats(target)
            for index, engram in enumerate(_engrams(resident)):
                expected = engram(hidden, hashes[:, index], batch.input_ids)
                torch.testing.assert_close(immediate[index], expected, rtol=0, atol=0)
                torch.testing.assert_close(actual[index], expected, rtol=0, atol=0)
                torch.testing.assert_close(
                    actual[index][live:], hidden[live:], rtol=0, atol=0
                )
            torch.testing.assert_close(
                actual[0][batch.input_ids == 129264], hidden[batch.input_ids == 129264]
            )

        # A smaller host preparation must retire previously populated rows,
        # even though this existing graph still consumes its four-row buffers.
        batch.input_ids.copy_(
            torch.tensor([11, 12, 13, 14], dtype=torch.int32, device="cuda")
        )
        batch.query_start_loc[1:].fill_(4)
        state.prepare_inputs(batch, req_states)
        graph.replay()
        first_rows = [output[:1].clone() for output in actual]
        small_batch = SimpleNamespace(**vars(batch))
        small_batch.input_ids = batch.input_ids[:1]
        batch.query_start_loc[1:].fill_(1)
        state.prepare_inputs(small_batch, req_states)
        graph.replay()
        for index, engram in enumerate(_engrams(target)):
            assert engram.staged_rows[1:].eq(0).all()
            torch.testing.assert_close(
                actual[index][:1], first_rows[index], rtol=0, atol=0
            )
            torch.testing.assert_close(actual[index][1:], hidden[1:], rtol=0, atol=0)

        # A failed read is recorded and never published: the next step's staging
        # names it, and the forward refuses the layer. (Replaying the graph now
        # would wait for rows that never arrive until the GPU's bound stops it.)
        with open(paths[1], "r+b") as file:
            file.truncate(1)
        state.prepare_inputs(batch, req_states)
        failing = _engrams(target)[1].embed_tokens.disk_rows
        deadline = time.monotonic() + 30
        while failing.failure() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert "short Engram row read" in failing.failure()
        with pytest.raises(RuntimeError, match="short Engram row read"):
            state.prepare_inputs(batch, req_states)
        with pytest.raises(RuntimeError, match="not prepared"):
            consume()
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_disk_engram_rows_the_host_hashed_equal_the_gpu_rows(
    tiny_engram_checkpoint, tmp_path, monkeypatch
):
    """The host hashes a step's prefill chunks and the reader reads their rows before
    the GPU's hash; a decode row in the same step comes from the GPU's hash. With the
    debug check on, every early ID equals the GPU's, and the rows equal the resident
    table's: a first chunk, a later chunk with history, a mixed step (decode first,
    an image token in its history) and a decode-only step."""
    monkeypatch.setattr(engram_module, "ENGRAM_PACKED_DIR", "")
    monkeypatch.setattr(engram_module, "ENGRAM_CHECK_EARLY_IDS", True)
    make_model, weights, paths = tiny_engram_checkpoint
    root, target = make_model("disk")
    resident_root, resident = make_model("device")
    _load_checkpoint(root, tmp_path)
    with torch.no_grad():
        resident_root.load_weights(weights.items())
        for engram in (*_engrams(target), *_engrams(resident)):
            engram.process_weights_after_loading()
    _prepare_engram(target)
    _prepare_engram(resident)
    for engram in _engrams(target):
        assert engram.embed_tokens.disk_rows.check_early

    prompt = [5, 9, 13, 17, 19, 23]
    state = DeepseekV41ModelState.__new__(DeepseekV41ModelState)
    state.steering, state.steered_requests = None, None
    state.ced_state = None
    state.lookback_token_ids = torch.empty(2, 3, dtype=torch.int32, device="cuda")
    state.disk_engram_models = (target,)
    state._prefill_tokens = {"a": np.array(prompt, dtype=np.int32)}
    state._host_engram_hash = None
    monkeypatch.setattr(DefaultModelState, "prepare_inputs", lambda *args: {})
    all_token_ids = torch.tensor(
        [prompt, [4, 129264, 6, 8, 10, 12]], dtype=torch.int32, device="cuda"
    )
    slots = {"a": 0, "b": 1}
    hidden = torch.ones(4, 4, HIDDEN, dtype=torch.bfloat16, device="cuda")
    # (input ids, [(request, computed tokens, rows, prefilling)], early lookups)
    steps = (
        ([13, 17, 19, 31], [("a", 2, 3, True)], 4 * 24),
        ([23, 31, 31, 31], [("a", 5, 1, True)], 4 * 24),
        ([10, 13, 17, 31], [("b", 4, 1, False), ("a", 2, 2, True)], 3 * 24),
        ([10, 31, 31, 31], [("b", 4, 1, False)], 0),
    )
    with torch.inference_mode():
        for ids, requests, early in steps:
            names = [name for name, *_ in requests]
            computed = torch.zeros(2, dtype=torch.int32, device="cuda")
            for name, done, _, _ in requests:
                computed[slots[name]] = done
            rows = np.array([n for _, _, n, _ in requests], dtype=np.int32)
            starts = np.zeros(len(requests) + 1, dtype=np.int32)
            np.cumsum(rows, out=starts[1:])
            loc = (
                np.concatenate([starts, [starts[-1]]]) if len(requests) == 1 else starts
            )
            prefilling = np.array([p for *_, p in requests], dtype=np.bool_)
            batch = SimpleNamespace(
                input_ids=torch.tensor(ids, dtype=torch.int32, device="cuda"),
                query_start_loc=torch.tensor(loc, dtype=torch.int32, device="cuda"),
                idx_mapping=torch.tensor(
                    [slots[n] for n in names], dtype=torch.int32, device="cuda"
                ),
                req_ids=names,
                query_start_loc_np=loc,
                num_scheduled_tokens=rows,
                num_computed_prefill_tokens_np=np.array(
                    [d for _, d, _, _ in requests], dtype=np.int32
                ),
                is_prefilling_np=prefilling,
                has_prefill=bool(prefilling.any()),
                num_draft_tokens_per_req=None,
            )
            req_states = SimpleNamespace(
                num_computed_tokens=SimpleNamespace(gpu=computed),
                all_token_ids=SimpleNamespace(gpu=all_token_ids),
            )
            before = [s["early_lookups"] for s in _settled_reader_stats(target)]
            state.prepare_inputs(batch, req_states)
            ids = batch.input_ids
            actual = tuple(
                engram(hidden, target.prepared_engram_hashes[:4, index], ids)
                for index, engram in enumerate(_engrams(target))
            )
            stats = _settled_reader_stats(target)
            for engram in _engrams(target):
                assert engram.embed_tokens.disk_rows.failure() is None
            assert [s["early_lookups"] - b for s, b in zip(stats, before)] == [
                early
            ] * 2

            history = torch.full((2, 3), -1, dtype=torch.int32, device="cuda")
            for row, (name, done, _, _) in enumerate(requests):
                width = min(done, 3)
                history[row, 3 - width :] = all_token_ids[
                    slots[name], done - width : done
                ]
            hashes = resident.engram_hash(
                batch.input_ids, None, batch.query_start_loc, history
            )
            for index, engram in enumerate(_engrams(resident)):
                engram.prepare_embeddings(hashes[:, index])
                expected = engram(hidden, hashes[:, index], ids)
                torch.testing.assert_close(actual[index], expected, rtol=0, atol=0)


def test_dspark_checkpoint_filter_does_not_read_target_engram(tmp_path, monkeypatch):
    target = "layers.1.engram.embed.weight"
    draft = "mtp.0.main_proj.weight"
    target_path, draft_path = (
        tmp_path / "target.safetensors",
        tmp_path / "draft.safetensors",
    )
    save_file({target: torch.zeros(4, 8)}, str(target_path))
    save_file({draft: torch.ones(2, 2), target: torch.zeros(4, 8)}, str(draft_path))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {target: target_path.name, draft: draft_path.name}})
    )
    real_open = weight_utils.safe_open

    @contextmanager
    def guarded_open(path, **kwargs):
        assert str(path) != str(target_path)
        with real_open(path, **kwargs) as archive:

            class GuardedArchive:
                def __getattr__(self, name):
                    return getattr(archive, name)

                def get_tensor(self, name):
                    assert name != target
                    return archive.get_tensor(name)

            yield GuardedArchive()

    monkeypatch.setattr(weight_utils, "safe_open", guarded_open)
    loader = default_loader.DefaultModelLoader(LoadConfig(load_format="safetensors"))
    loaded = dict(
        loader.get_all_weights(
            SimpleNamespace(model=str(tmp_path), revision=None),
            SimpleNamespace(
                checkpoint_weight_name_prefixes=DSparkDeepseekV4ForCausalLM.checkpoint_weight_name_prefixes
            ),
        )
    )
    assert loaded.keys() == {draft}
    torch.testing.assert_close(loaded[draft], torch.ones(2, 2))


@pytest.mark.parametrize("value", [0, 32])
def test_engram_rejects_removed_prefetch_option(value):
    with pytest.raises(ValueError, match="disk_prefetch_max_tokens"):
        EngramConfig(table_memory="disk", disk_prefetch_max_tokens=value)


def test_engram_rejects_removed_resident_scales():
    EngramConfig(table_memory="disk", disk_resident_scales=False)
    with pytest.raises(ValueError, match="disk_resident_scales was removed"):
        EngramConfig(table_memory="disk", disk_resident_scales=True)


@pytest.mark.parametrize("cpu_offload", [False, True])
def test_engram_storage_selection_changes_graph_configuration(cpu_offload):
    hashes = {
        EngramConfig(table_memory=memory, cpu_offload=cpu_offload).compute_hash()
        for memory in ("device", "ram", "disk")
    }
    assert len(hashes) == 3
    with pytest.raises(ValueError):
        EngramConfig(table_memory="invalid")
    disk_hashes = {
        EngramConfig(table_memory="disk", **options).compute_hash()
        for options in (
            {},
            {"projection_tp": True},
        )
    }
    assert len(disk_hashes) == 2


def test_ram_engram_budget_reserves_memory_and_survives_worker_serialization(
    monkeypatch,
):
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    model_config = SimpleNamespace(
        architecture="DeepseekV41ForCausalLM",
        hf_text_config=SimpleNamespace(
            engram_layer_ids=(1, 14), engram_num_embeddings=(17, 31)
        ),
    )
    # TP4 rounds the two global tables to 20 and 32 packed 264-byte rows.
    available = (4 << 30) + (20 + 32) * 264 - 1
    monkeypatch.setattr(weight_utils, "_get_available_ram_bytes", lambda: available)
    config = EngramConfig(table_memory="ram")
    graph_hash = config.compute_hash()
    with pytest.raises(ValueError, match="Insufficient RAM"):
        config.verify_model_config(model_config, tp_size=4)

    available += 1
    config.verify_model_config(model_config, tp_size=4)
    assert config.compute_hash() == graph_hash

    # Workers see memory after their peers allocate. Revalidating the same
    # serialized preflight must not charge all tables against remaining RAM.
    worker_config = pickle.loads(pickle.dumps(config))
    available = 0
    worker_config.verify_model_config(model_config, tp_size=4)
    assert worker_config.compute_hash() == graph_hash
    with pytest.raises(ValueError, match="Insufficient RAM"):
        EngramConfig(table_memory="ram").verify_model_config(model_config, tp_size=4)
    # A different padded footprint is not covered by the original preflight.
    with pytest.raises(ValueError, match="Insufficient RAM"):
        worker_config.verify_model_config(model_config, tp_size=8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_engram_graphs_gate_text_rows_and_pass_the_image_sentinel_rows(dist_init):
    from spark_ds41.tilelang.engram_hash import IMAGE_SENTINEL

    device = torch.device("cuda", torch.cuda.current_device())
    capacity, hidden, streams = 7, HIDDEN, 4
    geometry = native.build_geometry(base_table_size=19, compressed_vocab_size=32)
    caps = native.Caps(
        device=device,
        max_tokens=capacity,
        max_seqs=2,
        max_requests=2,
        vocab_size=32,
        layer_id=1,
        tp_size=1,
        tp_rank=0,
    )
    layout = SimpleNamespace(
        caps=(caps,),
        geometry=geometry,
        table_memory="device",
        projection_tp=False,
    )
    config = SimpleNamespace(hidden_size=hidden, hc_mult=streams, rms_norm_eps=1e-3)
    old_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device(device):
            module = Engram(config, None, layout, 0, False, "engram_graph_test")
    finally:
        torch.set_default_dtype(old_dtype)
    module.q_weight.fill_(0.5)
    module.k_weight.fill_(0.25)
    module.wkv.weight.normal_(std=0.01)
    module.embed_tokens.weight.fill_(2)
    module.embed_tokens.weight_scale_inv.fill_(127)
    module.process_weights_after_loading()
    module.embed_tokens.declare_kernels()
    ids = torch.arange(24, device=device).expand(capacity, -1).contiguous()
    residual = torch.randn(
        (capacity, streams, hidden),
        device=device,
        dtype=torch.bfloat16,
    ).mul_(0.1)
    # The gate takes the step's token ids; rows of the image sentinel pass through.
    mask = torch.ones(capacity, dtype=torch.bool, device=device)
    mask[::2] = False
    token_ids = torch.empty(capacity, dtype=torch.int32, device=device)

    def fill_ids(with_images):
        sentinel = torch.full_like(token_ids, IMAGE_SENTINEL)
        token_ids.copy_(torch.where(mask, 7, sentinel) if with_images else 7)

    def reference(rows, token_mask):
        source = residual[:rows].float()
        projected = module.wkv(module.staged_rows[:rows]).float()
        key = projected[:, : streams * hidden].view(rows, streams, hidden)
        value = projected[:, streams * hidden :]
        score = (source * module.norm_weights.view(streams, hidden) * key).sum(-1)
        score *= torch.rsqrt(source.square().mean(-1) + config.rms_norm_eps)
        score *= torch.rsqrt(key.square().mean(-1) + config.rms_norm_eps)
        score *= hidden**-0.5
        gate = torch.sigmoid(torch.copysign(score.abs().clamp_min(1e-6).sqrt(), score))
        if token_mask is not None:
            gate.masked_fill_(~token_mask[:, None], 0)
        return (source + gate[..., None] * value[:, None]).bfloat16()

    module.prepare_embeddings(ids)
    for rows in (1, capacity):
        for with_images in (False, True):
            token_mask = mask[:rows] if with_images else None
            fill_ids(with_images)
            module(residual[:rows], ids[:rows], token_ids[:rows])
            graph = torch.cuda.CUDAGraph()
            try:
                with _frozen_kernels("Engram graph capture"), torch.cuda.graph(graph):
                    actual = module(residual[:rows], ids[:rows], token_ids[:rows])
                pointer = actual.data_ptr()
                allocated = torch.cuda.memory_allocated(device)
                residual.mul_(-0.5)
                module.staged_rows.mul_(0.75)
                mask.logical_not_()
                fill_ids(with_images)
                actual.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize(device)
                assert torch.cuda.memory_allocated(device) == allocated
                assert actual.data_ptr() == pointer
                assert torch.isfinite(actual).all() and torch.count_nonzero(actual) > 0
                torch.testing.assert_close(
                    actual,
                    reference(rows, token_mask),
                    rtol=1e-2,
                    atol=1e-2,
                )
                if token_mask is not None:
                    torch.testing.assert_close(
                        actual[~token_mask],
                        residual[:rows][~token_mask],
                        rtol=0,
                        atol=0,
                    )
            finally:
                graph.reset()


@pytest.mark.parametrize("num_layers", [1, 3])
@pytest.mark.parametrize("num_tokens", [1, 13])
def test_engram_hash_first_forward_uses_declared_geometry(
    monkeypatch, num_layers, num_tokens
):
    """The first output has a plane for every declared Engram layer."""
    module = NgramHashState.__new__(NgramHashState)
    nn.Module.__init__(module)
    module.layout = SimpleNamespace(layer_ids=tuple(range(num_layers)))

    def run_native(ids, starts, history, out):
        for layer in range(num_layers):
            out[:, layer].copy_(ids[:, None].expand(-1, 24) + layer)

    monkeypatch.setattr(module, "run_native", run_native)
    ids = torch.arange(num_tokens, dtype=torch.int64)
    starts = torch.tensor([0, num_tokens], dtype=torch.int32)
    history = torch.full((1, 3), -1, dtype=torch.int64)
    for offset in (0, 7):
        actual = module(ids + offset, ids, starts, history)
        expected = (
            ids[:, None, None] + offset + torch.arange(num_layers)[None, :, None]
        ).expand(-1, -1, 24)
        assert actual.shape == (num_tokens, num_layers, 24)
        assert actual.dtype == torch.int64 and actual.device == ids.device
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_disk_engram_model_allocates_hash_buffer_from_declared_caps(monkeypatch):
    from spark_ds41.model import model as model_module

    caps = SimpleNamespace(max_tokens=13, device=torch.device("cpu"))
    layout = SimpleNamespace(caps=(caps,), layer_ids=(1, 14), table_memory="disk")
    config = SimpleNamespace(
        vocab_size=32,
        hidden_size=64,
        hc_mult=4,
        hc_eps=1e-6,
        rms_norm_eps=1e-6,
        index_topk=8,
        num_hidden_layers=0,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=config,
            dtype=torch.bfloat16,
            # The sink detector's settings follow the served architecture.
            architecture="DeepseekV41ForCausalLM",
        ),
        quant_config=SimpleNamespace(get_name=lambda: "deepseek_v41_fp8"),
        parallel_config=SimpleNamespace(use_ubatching=False, tensor_parallel_size=1),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=13),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=0),
        lora_config=None,
        speculative_config=None,
    )
    monkeypatch.setattr(
        model_module, "VocabParallelEmbedding", lambda *args, **kwargs: nn.Identity()
    )
    monkeypatch.setattr(
        model_module, "get_tensor_model_parallel_world_size", lambda: 1
    )
    monkeypatch.setattr(
        model_module.kernels, "rms_norm", lambda *args, **kwargs: nn.Identity()
    )
    class _StubLayer(model_module.DeepseekV4DecoderLayer):
        def __init__(self):
            nn.Module.__init__(self)
            self.engram = SimpleNamespace(
                layer_hash_index=0,
                embed_tokens=SimpleNamespace(share_hashes=lambda *a: None),
            )
            self.attn = SimpleNamespace(swa_cache_layer=SimpleNamespace(prefix="swa"))

    monkeypatch.setattr(model_module.EngramLayout, "from_config", lambda _: layout)
    monkeypatch.setattr(
        model_module,
        "NgramHashState",
        lambda *a, **k: SimpleNamespace(num_tokens=torch.zeros(1, dtype=torch.int32)),
    )
    monkeypatch.setattr(
        model_module,
        "make_layers",
        lambda *args, **kwargs: (0, 1, nn.ModuleList([_StubLayer()])),
    )
    model = model_module.DeepseekV4Model(vllm_config=vllm_config)
    hashes = model.prepared_engram_hashes
    assert hashes.shape == (13, 2, 24)
    assert hashes.dtype == torch.int64 and hashes.device == caps.device
    # Layer-major: each layer's plane is a contiguous [max_tokens, 24].
    assert hashes.permute(1, 0, 2).is_contiguous()
    assert (hashes == -1).all()
    assert "prepared_engram_hashes" not in model.state_dict()


def test_disk_engram_shares_staged_rows_and_skips_throwaway_hash_buffers(monkeypatch):
    import spark_ds41.model.engram as engram_module

    monkeypatch.setattr(
        engram_module,
        "ReplicatedLinear",
        lambda *args, **kwargs: nn.Identity(),
    )
    caps = SimpleNamespace(
        max_tokens=8,
        max_seqs=2,
        max_requests=2,
        vocab_size=32,
        layer_id=1,
        tp_size=1,
        tp_rank=0,
        device=torch.device("cpu"),
    )
    caps_next = SimpleNamespace(**{**vars(caps), "layer_id": 14})
    geometry = native.build_geometry(base_table_size=19, compressed_vocab_size=32)
    config = SimpleNamespace(hidden_size=64, hc_mult=4, rms_norm_eps=1e-3)
    disk_layout = SimpleNamespace(
        caps=(caps, caps_next),
        geometry=geometry,
        table_memory="disk",
        projection_tp=False,
    )
    first = Engram(config, None, disk_layout, 0, False, "engram_0")
    second = Engram(config, None, disk_layout, 1, False, "engram_1")
    assert first.staged_rows.data_ptr() == second.staged_rows.data_ptr()
    assert first.embed_tokens._buffers["hashes"] is None
    assert first.embed_tokens._buffers["num_tokens"] is None
    shared_hashes = torch.full((8, 24), -1, dtype=torch.int64)
    shared_num_tokens = torch.zeros((1,), dtype=torch.int32)
    first.embed_tokens.share_hashes(shared_hashes, shared_num_tokens)
    assert first.embed_tokens.hashes.data_ptr() == shared_hashes.data_ptr()
    assert first.embed_tokens.num_tokens.data_ptr() == shared_num_tokens.data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("tp_rank", [0, 3])
@torch.inference_mode()
def test_disk_rows_read_whole_table_sources(tmp_path, dist_init, monkeypatch, tp_rank):
    """Each rank reads its shard (its hash columns) of the global tables from unaligned
    file offsets, and other ranks' columns gather as zeros; a disk table declares only
    its reader's step kernel, no resident gather."""
    monkeypatch.setattr(engram_module, "ENGRAM_PACKED_DIR", "")
    from spark_ds41.tilelang import engram_rows, prepare

    device = torch.device("cuda", torch.cuda.current_device())
    capacity = 7
    geometry = native.build_geometry(base_table_size=19, compressed_vocab_size=32)
    caps = native.Caps(
        device=device,
        max_tokens=capacity,
        max_seqs=2,
        max_requests=2,
        vocab_size=32,
        layer_id=1,
        tp_size=4,
        tp_rank=tp_rank,
    )
    layout = SimpleNamespace(
        caps=(caps,),
        geometry=geometry,
        table_memory="disk",
        projection_tp=False,
    )
    config = SimpleNamespace(hidden_size=64, hc_mult=4, rms_norm_eps=1e-3)
    old_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device(device):
            module = Engram(config, None, layout, 0, False, "engram_disk_test")
    finally:
        torch.set_default_dtype(old_dtype)
    embed = module.embed_tokens
    row_values = torch.arange(embed.table_rows).remainder(7).add(1)
    weight = row_values[:, None].expand(-1, 256).to(torch.float8_e4m3fn).contiguous()
    scales = torch.full((embed.table_rows, 8), 127, dtype=torch.uint8)
    for name, tensor, offset, scale in (
        ("weight.bin", weight, 4093, False),
        ("scale.bin", scales, 123, True),
    ):
        path = tmp_path / name
        with path.open("wb") as stream:
            stream.write(bytes(offset))
            stream.write(tensor.view(torch.uint8).numpy().tobytes())
        embed._disk_sources.append((str(path), offset, scale))
    embed.open_disk_rows()
    declared = []
    with monkeypatch.context() as patch:
        patch.setattr(
            prepare, "declare", lambda calls=None, **_: declared.extend(calls())
        )
        embed.declare_kernels()
    assert [function for function, _, _ in declared] == [
        engram_rows.engram_rows_step_kernel,
    ]
    assert embed.disk_rows.weights.nbytes == capacity * 6 * 256
    assert embed.disk_rows.scales.nbytes == capacity * 6 * 8
    assert declared[0][1][0] == embed.disk_rows.rows_e4m3.shape[0] == capacity * 6
    ids = torch.arange(24, device=device) + embed.shard_start + 1
    ids = ids.expand(capacity, -1).contiguous()
    count = torch.tensor([capacity], device=device, dtype=torch.int32)
    try:
        output = module.staged_rows
        address = output.data_ptr()
        for shift in (0, 1):
            embed.hashes[:capacity].copy_(ids + shift)
            embed.num_tokens.copy_(count)
            module.stage_rows(capacity, torch.cuda.current_stream())
            embed.gather_rows(output)
            # The rank's own columns, side by side.
            owned = [h for h in range(24) if embed.column_mask >> h & 1]
            assert len(owned) == 24 // caps.tp_size
            reference = weight.float()[ids.cpu()[:, owned] + shift].flatten(1)
            torch.testing.assert_close(
                output.cpu(), reference.bfloat16(), rtol=0, atol=0
            )
            assert output.data_ptr() == address
    finally:
        embed.close()


@pytest.mark.parametrize("tp_size", [1, 2, 3, 4, 5, 6, 7, 8])
def test_disk_shards_interleave_hash_columns(tp_size):
    """For every TP size up to 24, rank r reads every tp-th column from r: the
    ranks' columns tile all 24 once, and each rank holds heads of every n-gram order
    (heads 0-7 2-grams, 8-15 3-grams, 16-23 4-grams) as evenly as the split allows,
    so no rank reads only the longest n-grams' distinct rows."""
    from spark_ds41.model.engram import column_shard

    geometry = native.build_geometry(base_table_size=19, compressed_vocab_size=32)
    for index in range(len(geometry.layer_ids)):
        shards = [column_shard(geometry, index, tp_size, r) for r in range(tp_size)]
        assert sorted(c for shard in shards for c in shard) == list(range(24))
        for rank, shard in enumerate(shards):
            assert shard == tuple(range(rank, 24, tp_size))
            orders = [sum(1 for c in shard if c // 8 == order) for order in range(3)]
            assert max(orders) - min(orders) <= 1, (tp_size, rank, orders)
    assert column_shard(geometry, 0, 25, 0) is None


def test_owned_lookup_capacity_compaction_and_non_multiple_of_24():
    """Owned lookup capacity compacts row buffers by popcount(columns) / 24 for every
    TP mask and arbitrary bitmask, including max_lookups not divisible by 24."""
    from spark_ds41.engram_rows.rows import (
        ALL_COLUMNS,
        ROW_BYTES,
        SCALE_BYTES,
        owned_lookup_capacity,
    )

    tp2_mask = sum(1 << c for c in range(0, 24, 2))
    tp3_mask = sum(1 << c for c in range(1, 24, 3))
    tp4_mask = sum(1 << c for c in range(2, 24, 4))
    tp5_rank4_mask = sum(1 << c for c in range(4, 24, 5))

    tokens = 32768
    full_lookups = tokens * 24
    assert owned_lookup_capacity(full_lookups, ALL_COLUMNS) == tokens * 24
    assert owned_lookup_capacity(full_lookups, tp2_mask) == tokens * 12
    assert owned_lookup_capacity(full_lookups, tp3_mask) == tokens * 8
    assert owned_lookup_capacity(full_lookups, tp4_mask) == tokens * 6
    assert owned_lookup_capacity(full_lookups, tp5_rank4_mask) == tokens * 4
    # TP4 reduces mapped weight+scale bytes by exactly 4x (75% savings).
    tp1_bytes = owned_lookup_capacity(full_lookups, ALL_COLUMNS) * (ROW_BYTES + SCALE_BYTES)
    tp4_bytes = owned_lookup_capacity(full_lookups, tp4_mask) * (ROW_BYTES + SCALE_BYTES)
    assert tp1_bytes == 4 * tp4_bytes

    # Non-multiple-of-24 max_lookups and arbitrary non-strided bitmasks.
    assert owned_lookup_capacity(1, 1 << 23) == 1
    assert owned_lookup_capacity(10, tp4_mask) == 6
    assert owned_lookup_capacity(16, tp3_mask) == 8
    assert owned_lookup_capacity(24, tp4_mask) == 6
    assert owned_lookup_capacity(25, tp4_mask) == 12
    assert owned_lookup_capacity(48, 0b1011) == 6
    assert owned_lookup_capacity(49, 0b1011) == 9

    with pytest.raises(ValueError, match="positive"):
        owned_lookup_capacity(0, ALL_COLUMNS)
    with pytest.raises(ValueError, match="24-bit mask"):
        owned_lookup_capacity(24, 0)
    with pytest.raises(ValueError, match="24-bit mask"):
        owned_lookup_capacity(24, 1 << 24)


@pytest.mark.parametrize("tokens", [1, 5])
@pytest.mark.parametrize("tp_size", [1, 2, 3, 4, 5, 6, 7, 8])
def test_interleaved_rows_restore_column_order(tp_size, tokens, monkeypatch):
    """Every rank's columns, all-gathered as 256-wide rows along the last dimension,
    restore the 24-column order (with no copy when tp_size divides 24, and slicing
    off the trailing padded columns with packed row stride when 24 % tp_size != 0)."""
    from types import SimpleNamespace
    import spark_ds41.model.engram as engram_module

    max_cols = (24 + tp_size - 1) // tp_size
    padded = torch.zeros(tokens, max_cols * tp_size * 256, dtype=torch.bfloat16)
    full = torch.randn(tokens, 24 * 256).bfloat16()
    padded[:, : 24 * 256] = full
    locals_ = [
        padded.view(tokens, max_cols, tp_size, 256)[:, :, r, :].reshape(tokens, -1)
        for r in range(tp_size)
    ]
    gathered = []

    def all_gather(local, dim):
        assert local.shape == (tokens * max_cols, 256) and dim == -1
        gathered.append(torch.cat([part.view(-1, 256) for part in locals_], dim=dim))
        return gathered[-1]

    monkeypatch.setattr(engram_module, "tensor_model_parallel_all_gather", all_gather)
    rows = engram_module.interleaved_rows(locals_[0])
    assert rows.shape == (tokens, 24 * 256)
    assert rows.stride() == (24 * 256, 1)
    assert torch.equal(rows.view(torch.int16), full.view(torch.int16))
    if 24 % tp_size == 0:
        assert rows.data_ptr() == gathered[0].data_ptr()

    sp_rows = SimpleNamespace(
        real_rows=tokens,
        local_rows=tokens,
        exchange_rows=lambda local: torch.stack(locals_, dim=0),
    )
    sp_out = engram_module.interleaved_sp_rows(locals_[0], sp_rows)
    assert sp_out.shape == (tokens, 24 * 256)
    assert sp_out.stride() == (24 * 256, 1)
    assert torch.equal(sp_out.view(torch.int16), full.view(torch.int16))



@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_engram_forward_fuses_mhc_post_and_gate(dist_init):
    """Engram.forward with previous_output, post_mix, and res_mix fuses mhc.post
    into engram_post_gate and produces bit-identical output to standalone mhc.post
    followed by Engram.forward."""
    from spark_ds41.model import sp_prefill
    from spark_ds41.tilelang.collectives import RankOrderParts
    from spark_ds41.tilelang.engram_hash import IMAGE_SENTINEL
    from spark_ds41.tilelang.mhc import _mhc_post

    device = torch.device("cuda", torch.cuda.current_device())
    capacity, hidden, streams = 9, HIDDEN, 4
    geometry = native.build_geometry(base_table_size=19, compressed_vocab_size=32)
    caps = native.Caps(
        device=device,
        max_tokens=capacity,
        max_seqs=2,
        max_requests=2,
        vocab_size=32,
        layer_id=1,
        tp_size=1,
        tp_rank=0,
    )
    layout = SimpleNamespace(
        caps=(caps,),
        geometry=geometry,
        table_memory="device",
        projection_tp=False,
    )
    config = SimpleNamespace(hidden_size=hidden, hc_mult=streams, rms_norm_eps=1e-3)
    old_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device(device):
            module = Engram(config, None, layout, 0, False, "engram_fused_post_test")
    finally:
        torch.set_default_dtype(old_dtype)
    module.q_weight.fill_(0.5)
    module.k_weight.fill_(0.25)
    module.wkv.weight.normal_(std=0.01)
    module.embed_tokens.weight.fill_(2)
    module.embed_tokens.weight_scale_inv.fill_(127)
    module.process_weights_after_loading()

    ids = torch.arange(24, device=device).expand(capacity, -1).contiguous()
    module.prepare_embeddings(ids)
    gen = torch.Generator(device=device).manual_seed(43)
    layer_out = torch.randn(
        (capacity, hidden), generator=gen, device=device, dtype=torch.bfloat16
    )
    residual = torch.randn(
        (capacity, streams, hidden), generator=gen, device=device, dtype=torch.bfloat16
    )
    post_mix = torch.rand(
        (capacity, streams), generator=gen, device=device, dtype=torch.float32
    )
    res_mix = torch.rand(
        (capacity, streams, streams), generator=gen, device=device, dtype=torch.float32
    )
    token_ids = torch.full((capacity,), 7, dtype=torch.int32, device=device)
    token_ids[2] = IMAGE_SENTINEL
    token_ids[6] = IMAGE_SENTINEL

    reconstructed = torch.empty_like(residual)
    _mhc_post(layer_out, residual, post_mix, res_mix, reconstructed)
    expected = module(reconstructed, ids, token_ids)
    actual = module(
        residual,
        ids,
        token_ids,
        previous_output=layer_out,
        post_mix=post_mix,
        res_mix=res_mix,
    )
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))

    # Also verify RankOrderParts input and SP prefill with trailing pad rows.
    half = (layer_out.float() * 0.5).bfloat16()
    parts = RankOrderParts(torch.stack((half, layer_out - half)))
    reconstructed_parts = torch.empty_like(residual)
    _mhc_post(parts.sum(), residual, post_mix, res_mix, reconstructed_parts)
    for rank in range(2):
        sp_layout = sp_prefill.SPRows(capacity, 2, rank)
        local_rec = sp_layout.local_slice(reconstructed_parts)
        local_res = sp_layout.local_slice(residual)
        local_post = sp_layout.local_slice(post_mix)
        local_comb = sp_layout.local_slice(res_mix)
        local_parts = RankOrderParts(
            torch.stack(
                (
                    sp_layout.local_slice(parts.packed[0]),
                    sp_layout.local_slice(parts.packed[1]),
                )
            )
        )
        expected_sp = module(local_rec, ids, token_ids, sp_rows=sp_layout)
        actual_sp = module(
            local_res,
            ids,
            token_ids,
            sp_rows=sp_layout,
            previous_output=local_parts,
            post_mix=local_post,
            res_mix=local_comb,
        )
        assert torch.equal(actual_sp.view(torch.int16), expected_sp.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Disk Engram needs CUDA")
def test_disk_rows_pack_and_read_rank_compacted_files(monkeypatch):
    import os
    from spark_ds41.model import engram as engram_mod
    from spark_ds41.engram_rows import packed_table_bytes

    geometry = native.build_geometry(
        layer_ids=(1, 14), base_table_size=19, compressed_vocab_size=32
    )
    caps = native.Caps(
        device=torch.device("cuda"),
        max_tokens=4,
        max_seqs=2,
        max_requests=2,
        vocab_size=32,
        layer_id=1,
        tp_size=3,
        tp_rank=1,
    )
    rows_total = geometry.num_embeddings[0]
    weight_bytes = torch.randint(0, 120, (rows_total, 256), dtype=torch.uint8)
    scale_bytes = torch.randint(120, 134, (rows_total, 8), dtype=torch.uint8)
    base_dir = os.environ.get("ENGRAM_ROWS_TEST_DIR", "/cache/engram-rows-test")
    os.makedirs(base_dir, exist_ok=True)
    w_path = os.path.join(base_dir, "model_pack_w.bin")
    s_path = os.path.join(base_dir, "model_pack_s.bin")
    with open(w_path, "wb") as f:
        f.write(weight_bytes.numpy().tobytes())
    with open(s_path, "wb") as f:
        f.write(scale_bytes.numpy().tobytes())

    import shutil
    packed_dir = os.path.join(base_dir, f"packed-{os.getpid()}")
    shutil.rmtree(packed_dir, ignore_errors=True)
    os.makedirs(packed_dir, exist_ok=True)
    legacy_file = os.path.join(packed_dir, "engram-layer1-tp3-rank1.packed")
    with open(legacy_file, "wb") as f:
        f.write(b"\0" * 16)
    if "SPARK_DS41F_ENGRAM_PACKED_DIR" not in os.environ:
        assert engram_mod.ENGRAM_PACKED_DIR == "/cache/spark-ds41f/engram-264-v1"
    monkeypatch.setattr(engram_mod, "ENGRAM_PACKED_DIR", packed_dir)
    embed = ParallelEngramEmbedding(caps, geometry, table_memory="disk")
    embed._disk_sources = [(w_path, 0, False), (s_path, 0, True)]
    embed.open_disk_rows()
    try:
        expected_rows = sum(geometry.primes[0][c] for c in range(1, 24, 3))
        expected_bytes = packed_table_bytes(expected_rows)
        tag1 = engram_mod._engram_packed_source_digest(w_path, 0, s_path, 0, expected_bytes)
        packed_file = os.path.join(packed_dir, f"engram-layer1-tp3-rank1-{tag1}.packed")
        assert os.path.exists(packed_file)
        assert not os.path.exists(legacy_file)
        assert os.path.getsize(packed_file) == expected_bytes

        offsets = geometry.offsets[0]
        primes = geometry.primes[0]
        ids = torch.zeros((2, 24), dtype=torch.int64, device="cuda")
        for c in range(24):
            ids[0, c] = offsets[c] + (c % primes[c])
            ids[1, c] = offsets[c] + ((c + 3) % primes[c])
        hashes = torch.full((4, 24), -1, dtype=torch.int64, device="cuda")
        hashes[:2].copy_(ids)
        num_tokens = torch.tensor([2], dtype=torch.int32, device="cuda")
        embed.share_hashes(hashes, num_tokens)
        embed.stage_rows(2, torch.cuda.current_stream(), early=ids.cpu().numpy())
        out_packed = torch.empty((2, 8 * 256), dtype=torch.bfloat16, device="cuda")
        embed.gather_rows(out_packed)
        torch.cuda.synchronize()
    finally:
        embed.close()

    monkeypatch.setattr(engram_mod, "ENGRAM_PACKED_DIR", "")
    embed_2p = ParallelEngramEmbedding(caps, geometry, table_memory="disk")
    embed_2p._disk_sources = [(w_path, 0, False), (s_path, 0, True)]
    embed_2p.open_disk_rows()
    try:
        embed_2p.share_hashes(hashes, num_tokens)
        embed_2p.stage_rows(2, torch.cuda.current_stream(), early=ids.cpu().numpy())
        out_2p = torch.empty((2, 8 * 256), dtype=torch.bfloat16, device="cuda")
        embed_2p.gather_rows(out_2p)
        torch.cuda.synchronize()
    finally:
        embed_2p.close()
        shutil.rmtree(packed_dir, ignore_errors=True)

    assert torch.equal(out_packed, out_2p)

    # Replacing weights with equal-sized new weights must invalidate the cache tag
    # and prune the previous packed table rather than silently reusing stale rows.
    weight_bytes_v2 = (weight_bytes + 1) % 120
    with open(w_path, "wb") as f:
        f.write(weight_bytes_v2.numpy().tobytes())
    tag2 = engram_mod._engram_packed_source_digest(w_path, 0, s_path, 0, expected_bytes)
    assert tag2 != tag1
    monkeypatch.setattr(engram_mod, "ENGRAM_PACKED_DIR", packed_dir)
    os.makedirs(packed_dir, exist_ok=True)
    stale_v1 = os.path.join(packed_dir, f"engram-layer1-tp3-rank1-{tag1}.packed")
    with open(stale_v1, "wb") as f:
        f.write(b"\0" * expected_bytes)
    embed_v2 = ParallelEngramEmbedding(caps, geometry, table_memory="disk")
    embed_v2._disk_sources = [(w_path, 0, False), (s_path, 0, True)]
    embed_v2.open_disk_rows()
    try:
        packed_file_v2 = os.path.join(packed_dir, f"engram-layer1-tp3-rank1-{tag2}.packed")
        assert os.path.exists(packed_file_v2)
        assert not os.path.exists(stale_v1)
        embed_v2.share_hashes(hashes, num_tokens)
        embed_v2.stage_rows(2, torch.cuda.current_stream(), early=ids.cpu().numpy())
        out_v2 = torch.empty((2, 8 * 256), dtype=torch.bfloat16, device="cuda")
        embed_v2.gather_rows(out_v2)
        torch.cuda.synchronize()
        assert not torch.equal(out_v2, out_packed)
    finally:
        embed_v2.close()
        shutil.rmtree(packed_dir, ignore_errors=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("tp_size,block_cols", [(3, 8544), (4, 6400)])
@torch.inference_mode()
def test_engram_projection_tp_gathers_dim0_into_blocked_gate(
    dist_init, monkeypatch, tp_size, block_cols
):
    """On non-SP steps with projection_tp=True, Engram all-gathers wkv's local
    product along dim=0 into engram_gate_blocked / engram_post_gate_blocked
    without launching concat_rank_shards along dim=-1."""
    import spark_ds41.model.engram as engram_module
    from spark_ds41.tilelang.engram_hash import IMAGE_SENTINEL

    device = torch.device("cuda", torch.cuda.current_device())
    capacity, hidden, streams = 9, HIDDEN, 4
    geometry = native.build_geometry(base_table_size=19, compressed_vocab_size=32)
    caps = native.Caps(
        device=device,
        max_tokens=capacity,
        max_seqs=2,
        max_requests=2,
        vocab_size=32,
        layer_id=1,
        tp_size=1,
        tp_rank=0,
    )
    layout = SimpleNamespace(
        caps=(caps,),
        geometry=geometry,
        table_memory="device",
        projection_tp=False,
    )
    config = SimpleNamespace(hidden_size=hidden, hc_mult=streams, rms_norm_eps=1e-3)
    old_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device(device):
            module = Engram(config, None, layout, 0, False, "engram_tp_blocked_test")
    finally:
        torch.set_default_dtype(old_dtype)
    module.q_weight.fill_(0.5)
    module.k_weight.fill_(0.25)
    module.wkv.weight.normal_(std=0.01)
    module.embed_tokens.weight.fill_(2)
    module.embed_tokens.weight_scale_inv.fill_(127)
    module.process_weights_after_loading()

    ids = torch.arange(24, device=device).expand(capacity, -1).contiguous()
    module.prepare_embeddings(ids)
    gen = torch.Generator(device=device).manual_seed(61 + tp_size)
    layer_out = torch.randn(
        (capacity, hidden), generator=gen, device=device, dtype=torch.bfloat16
    )
    residual = torch.randn(
        (capacity, streams, hidden), generator=gen, device=device, dtype=torch.bfloat16
    )
    post_mix = torch.rand(
        (capacity, streams), generator=gen, device=device, dtype=torch.float32
    )
    res_mix = torch.rand(
        (capacity, streams, streams), generator=gen, device=device, dtype=torch.float32
    )
    token_ids = torch.full((capacity,), 7, dtype=torch.int32, device=device)
    token_ids[4] = IMAGE_SENTINEL

    expected_plain = module(residual, ids, token_ids)
    expected_fused = module(
        residual,
        ids,
        token_ids,
        previous_output=layer_out,
        post_mix=post_mix,
        res_mix=res_mix,
    )

    orig_wkv = module.wkv
    width = (streams + 1) * hidden
    gather_dims = []

    def fake_local_product(rows):
        full_kv = orig_wkv(rows)
        if isinstance(full_kv, tuple):
            full_kv = full_kv[0]
        padded = torch.zeros(
            (rows.shape[0], tp_size * block_cols), dtype=full_kv.dtype, device=device
        )
        padded[:, :width] = full_kv
        return padded.view(rows.shape[0], tp_size, block_cols)

    def fake_all_gather(local_kv, dim=-1):
        gather_dims.append(dim)
        assert dim == 0
        # local_kv is [rows, tp_size, block_cols] in our single-process mock;
        # transpose to [tp_size, rows, block_cols] flattened along dim=0.
        return local_kv.transpose(0, 1).contiguous().view(tp_size * local_kv.shape[0], block_cols)

    class FakeWKV(engram_module._PaddedColumnParallelLinear):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.gather_output = True
            self.tp_size = tp_size
            self.output_size_per_partition = block_cols

        def local_product(self, r, *, out=None):
            return fake_local_product(r)

    module.wkv = FakeWKV()
    monkeypatch.setattr(
        engram_module, "tensor_model_parallel_all_gather", fake_all_gather
    )

    actual_plain = module(residual, ids, token_ids)
    actual_fused = module(
        residual,
        ids,
        token_ids,
        previous_output=layer_out,
        post_mix=post_mix,
        res_mix=res_mix,
    )
    assert gather_dims == [0, 0]
    assert torch.equal(actual_plain.view(torch.int16), expected_plain.view(torch.int16))
    assert torch.equal(actual_fused.view(torch.int16), expected_fused.view(torch.int16))


def test_disk_engram_prefetched_hit_defers_layer14_stage_and_chunk0_prefetches():
    geometry = native.build_geometry(
        layer_ids=(1, 14), base_table_size=19, compressed_vocab_size=32
    )
    prefetched = []

    class DummyDiskRows:
        check_early = False

        def prefetch(self, ids):
            prefetched.append(ids.copy())

    dummy_model = SimpleNamespace(
        start_layer=0,
        end_layer=2,
        layers=[
            SimpleNamespace(
                engram=SimpleNamespace(
                    layer_hash_index=0,
                    embed_tokens=SimpleNamespace(
                        column_mask=0xFFFFFF, disk_rows=DummyDiskRows()
                    ),
                )
            ),
            SimpleNamespace(
                engram=SimpleNamespace(
                    layer_hash_index=1,
                    embed_tokens=SimpleNamespace(
                        column_mask=0xFFFFFF, disk_rows=DummyDiskRows()
                    ),
                )
            ),
        ],
        engram_hash=SimpleNamespace(
            layout=SimpleNamespace(
                geometry=geometry,
                token_map=np.arange(32, dtype=np.int32),
            )
        ),
        engram_layout=SimpleNamespace(caps=(SimpleNamespace(max_tokens=2048),)),
    )
    state = DeepseekV41ModelState.__new__(DeepseekV41ModelState)
    state.disk_engram_models = (dummy_model,)
    state._prefill_tokens = {"r0": np.arange(2050, dtype=np.int32) % 32}
    state._host_engram_hash = None
    state._prefetched_engram_ids = None
    state.max_num_tokens = 2048

    state._prefetch_chunk0_engram(state._prefill_tokens["r0"], 0)
    assert len(prefetched) == 1 and prefetched[0].shape == (2048, 24)

    batch = SimpleNamespace(
        has_prefill=True,
        req_ids=["r0"],
        is_prefilling_np=np.array([True]),
        query_start_loc_np=np.array([0, 2048]),
        num_scheduled_tokens=np.array([2048]),
        num_computed_prefill_tokens_np=np.array([0]),
        num_draft_tokens_per_req=None,
        input_ids=SimpleNamespace(shape=(2048,)),
    )
    assert state._ensure_host_engram_hash(dummy_model) is not None
    state._host_engram_hash.step_ids(
        2048,
        ((0, 2048, state._prefill_tokens["r0"], np.arange(2048, dtype=np.int64)),),
    )
    cached_ids = np.arange(2048 * 2 * 24, dtype=np.int64).reshape(2048, 2, 24)
    key = (0xFFFFFF, 2048, (("r0", 0, 2048, 0, 2048),))
    state._prefetched_engram_ids = (key, cached_ids)
    early_0, early_1 = state._early_engram_ids(dummy_model, batch)
    assert np.array_equal(early_0, cached_ids[:, 0])
    assert np.array_equal(early_1, cached_ids[:, 1])
    # Segmented prefill (active_layers=(0,)) keeps Layer-14 staging deferred.
    state._prefetched_engram_ids = (key, cached_ids)
    early_0_seg, early_1_fn = state._early_engram_ids(
        dummy_model, batch, active_layers=(0,)
    )
    assert np.array_equal(early_0_seg, cached_ids[:, 0])
    assert callable(early_1_fn)
    assert np.array_equal(early_1_fn(), cached_ids[:, 1])


def test_device_engram_prepare_inputs_populates_lookback_without_disk_models(
    monkeypatch,
):
    """In-memory Engram shapes (table_memory='device', disk_engram_models=())
    must still run gather_lookback so cross-step n-gram history is populated."""
    import spark_ds41.tilelang.lookback as lookback_mod
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    gathered: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def fake_gather(window, idx_mapping, num_computed, all_token_ids):
        gathered.append((window, idx_mapping, num_computed, all_token_ids))
        window[0] = torch.tensor([11, 22, 33], dtype=window.dtype)

    monkeypatch.setattr(lookback_mod, "gather_lookback", fake_gather)
    monkeypatch.setattr(
        DefaultModelState, "prepare_inputs", lambda self, ib, rs: {"ok": None}
    )

    state = DeepseekV41ModelState.__new__(DeepseekV41ModelState)
    state.lookback_token_ids = torch.full((2, 3), -1, dtype=torch.int32)
    state.disk_engram_models = ()
    state.ced_state = None
    state.steering = None

    input_batch = SimpleNamespace(idx_mapping=torch.tensor([0], dtype=torch.int32))
    req_states = SimpleNamespace(
        num_computed_tokens=SimpleNamespace(gpu=torch.tensor([5], dtype=torch.int32)),
        all_token_ids=SimpleNamespace(gpu=torch.zeros((2, 8), dtype=torch.int32)),
    )

    out = state.prepare_inputs(input_batch, req_states)
    assert out["ok"] is None
    assert len(gathered) == 1
    assert state.lookback_token_ids[0].tolist() == [11, 22, 33]


@pytest.mark.parametrize(
    "offload,timeout,expected", [(False, 30, 30), (True, 30, 60), (True, 90, 90)]
)
def test_disk_rows_timeout_with_expert_offload(monkeypatch, offload, timeout, expected):
    from spark_ds41 import cluster_features

    class ReaderStarted(Exception):
        pass

    def capture_reader(**kwargs):
        assert kwargs["rows_timeout_s"] == expected
        assert kwargs["ids_timeout_s"] == engram_module.ENGRAM_IDS_TIMEOUT_S
        raise ReaderStarted

    monkeypatch.setattr(engram_module, "EngramDiskRows", capture_reader)
    monkeypatch.setattr(engram_module, "ENGRAM_ROWS_TIMEOUT_S", timeout)
    monkeypatch.setattr(
        cluster_features, "get_expert_offload_config",
        lambda: SimpleNamespace(enabled=offload),
    )
    embedding = SimpleNamespace(
        table_memory="disk", disk_rows=None, table_rows=8,
        _disk_sources=[("weight", 0, False), ("scale", 0, True)],
        caps=SimpleNamespace(device=torch.device("cpu")), _disk_shard=lambda: {},
    )
    with pytest.raises(ReaderStarted):
        ParallelEngramEmbedding.open_disk_rows(embedding)


def test_row_cache_is_the_largest_that_fits():
    def rows(headroom_gib):
        return engram_module._fitting_row_cache_rows(headroom_gib, tables=2)

    # 546.5 bytes a row over the model's two tables: 4,194,304 rows are 2.13 GiB.
    assert rows(8.0) == rows(2.14) == 4_194_304
    assert rows(2.13) == rows(1.07) == 2_097_152
    assert rows(1.06) == rows(0.54) == 1_048_576
    assert rows(0.5) == 524_288
    # The size every rank had before, whatever is left.
    assert rows(0.2) == rows(0.0) == rows(-6.0) == 262_144


@pytest.fixture
def row_cache_memory(monkeypatch):
    """Set the KV cache size, what the loader holds and the MemAvailable readings, one a
    call."""
    from spark_ds41.direct_io import direct_loader
    from spark_ds41.tilelang import prepare

    def set_memory(kv_gib, *readings, held_gib=0.0, expert_offload=False):
        engram_module._auto_row_cache_rows.cache_clear()
        monkeypatch.setattr(
            direct_loader, "held_sponge_bytes", lambda: int(held_gib * 2**30)
        )
        left = list(readings)
        monkeypatch.setattr(prepare, "available_memory_gib", lambda: left.pop(0))
        config = SimpleNamespace(
            additional_config={"expert_offload": {"slots": 108}} if expert_offload else {},
            cache_config=SimpleNamespace(
                kv_cache_memory_bytes=None if kv_gib is None else int(kv_gib * 2**30)
            ),
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(engram_layer_ids=[1, 14])
            ),
        )
        monkeypatch.setattr(
            "vllm.config.get_current_vllm_config_or_none", lambda: config
        )

    monkeypatch.setattr(engram_module, "ENGRAM_ROW_CACHE_ROWS", 262_144)
    yield set_memory
    engram_module._auto_row_cache_rows.cache_clear()


@pytest.mark.parametrize(
    "kv_gib, available_gib, held_gib, expected",
    [
        (16.5, 34.3, 5.9, 4_194_304),  # TP4
        (16.5, 30.0, 5.9, 1_048_576),  # a TP4 node with 4 GiB less to spare
        (16.5, 34.3, 0.0, 262_144),
        (3.75, 19.3, 0.6, 262_144),  # TP3
        (3.0, 15.0, 0.0, 262_144),  # TP2
        (1.5, 10.5, 0.0, 262_144),  # TP1
        (None, 39.0, 5.9, 262_144),  # a KV cache sized later, from what is left
        (3.75, None, 0.6, 262_144),
    ],
)
def test_row_cache_leaves_room_for_the_rest_of_the_boot(
    row_cache_memory, kv_gib, available_gib, held_gib, expected
):
    row_cache_memory(kv_gib, available_gib, held_gib=held_gib)
    assert engram_module._engram_row_cache_rows() == expected


def test_both_tables_get_the_size_the_first_one_chose(row_cache_memory):
    row_cache_memory(16.5, 39.0, 20.0)
    assert engram_module._engram_row_cache_rows() == 4_194_304
    assert engram_module._engram_row_cache_rows() == 4_194_304


def test_expert_offload_shapes_keep_default_row_cache_before_slot_pool_allocates(
    row_cache_memory,
):
    # On TP1/TP2, MemAvailable reads ~102 GiB when Layer 1 opens before
    # GlobalExpertSlotPool allocates its GPU expert slots.
    row_cache_memory(1.5, 102.2, held_gib=0.0, expert_offload=True)
    assert engram_module._engram_row_cache_rows() == 262_144


@pytest.mark.parametrize("rows", [0, 65_536, 8_388_608])
def test_a_set_row_cache_size_is_used_as_is(row_cache_memory, monkeypatch, rows):
    row_cache_memory(16.5, 39.0)
    monkeypatch.setattr(engram_module, "ENGRAM_ROW_CACHE_ROWS", rows)
    assert engram_module._engram_row_cache_rows() == rows


def _make_engram_sync_fixture(
    monkeypatch,
    *,
    table_memory: str,
    events: list[tuple[str, object]],
    open_exc: BaseException | None = None,
    peer_outcomes: list[str | None] | None = None,
):
    import torch.distributed as dist
    import vllm.distributed as vllm_dist

    cpu_group = object()
    monkeypatch.setattr(engram_module, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(
        engram_module, "get_tensor_model_parallel_world_size", lambda: 4
    )
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        vllm_dist,
        "get_tp_group",
        lambda: SimpleNamespace(world_size=4, cpu_group=cpu_group),
    )

    def fake_all_gather_object(out_list, obj, group=None):
        assert group is cpu_group
        events.append(("sync", obj))
        if peer_outcomes is not None:
            for idx, val in enumerate(peer_outcomes):
                out_list[idx] = val
        else:
            out_list[0] = obj

    monkeypatch.setattr(dist, "all_gather_object", fake_all_gather_object)

    engram = Engram.__new__(Engram)
    nn.Module.__init__(engram)
    engram.norm_weights = torch.zeros(4, dtype=torch.float32)
    engram.q_weight = torch.ones((1, 4), dtype=torch.float32)
    engram.k_weight = torch.ones((1, 4), dtype=torch.float32)
    engram.prefill_sp_min_rows = 1

    def open_disk_rows():
        events.append(("open_disk_rows", table_memory))
        if open_exc is not None:
            raise open_exc

    engram.embed_tokens = SimpleNamespace(
        table_memory=table_memory,
        caps=SimpleNamespace(max_tokens=16),
        open_disk_rows=open_disk_rows,
    )

    wkv = engram_module._PaddedColumnParallelLinear.__new__(
        engram_module._PaddedColumnParallelLinear
    )
    nn.Module.__init__(wkv)
    wkv.gather_sp_shards = lambda: events.append(("gather_sp_shards", None))
    engram.wkv = wkv
    return engram


def test_process_weights_after_loading_syncs_tp_between_disk_open_and_gather(
    monkeypatch,
):
    """Disk Engram setup must align TP ranks over Gloo after ``open_disk_rows``
    before ``gather_sp_shards`` enters RDMA collectives."""
    events: list[tuple[str, object]] = []
    engram = _make_engram_sync_fixture(
        monkeypatch, table_memory="disk", events=events
    )

    engram.process_weights_after_loading()
    assert events == [
        ("open_disk_rows", "disk"),
        ("sync", None),
        ("gather_sp_shards", None),
    ]


def test_process_weights_after_loading_propagates_disk_open_error_to_peers(
    monkeypatch,
):
    """Failures inside ``open_disk_rows`` must be exchanged on Gloo so peers
    fail fast instead of blocking indefinitely before ``gather_sp_shards``."""
    local_events: list[tuple[str, object]] = []
    failing = _make_engram_sync_fixture(
        monkeypatch,
        table_memory="disk",
        events=local_events,
        open_exc=OSError("disk full"),
    )
    with pytest.raises(OSError, match="disk full"):
        failing.process_weights_after_loading()
    assert local_events == [
        ("open_disk_rows", "disk"),
        ("sync", "OSError: disk full"),
    ]

    peer_events: list[tuple[str, object]] = []
    peer = _make_engram_sync_fixture(
        monkeypatch,
        table_memory="disk",
        events=peer_events,
        peer_outcomes=[None, None, "OSError: disk full", None],
    )
    with pytest.raises(RuntimeError, match="rank 2: OSError: disk full"):
        peer.process_weights_after_loading()
    assert peer_events == [
        ("open_disk_rows", "disk"),
        ("sync", None),
    ]


def test_process_weights_after_loading_skips_disk_sync_for_device_engram(
    monkeypatch,
):
    """In-memory Engram tables do not pack on disk and must skip the disk-open
    CPU barrier."""
    events: list[tuple[str, object]] = []
    engram = _make_engram_sync_fixture(
        monkeypatch, table_memory="device", events=events
    )

    engram.process_weights_after_loading()
    assert events == [
        ("open_disk_rows", "device"),
        ("gather_sp_shards", None),
    ]


def test_engram_detaches_non_4d_slab_previous_output_and_preserves_4d_barrier(
    monkeypatch,
):
    """Engram preserves 4D banded ``release_bands()`` when DirectMesh exposes
    the zero-byte barrier, detaches non-4D-barrier ``previous_output`` before
    Engram collectives reuse the slab, and tracks side-stream prefetch events."""
    from spark_ds41.model import sp_prefill
    from spark_ds41.tilelang import collectives
    from spark_ds41.tilelang import engram as tl_engram

    def _make_engram(events: list[str], *, clobber_slab: torch.Tensor | None = None):
        eng = Engram.__new__(Engram)
        nn.Module.__init__(eng)
        eng.norm_weights = torch.zeros(4, dtype=torch.float32)
        eng.eps = 1e-6
        eng.hc_mult = 4
        eng._disk_prepared = True
        eng._disk_prepared_tokens = 8
        eng.l2_prefetch_after_projection = None
        eng.staged_rows = torch.zeros((8, 4), dtype=torch.float32)

        def _gather_rows(dst):
            events.append("gather_rows")
            if clobber_slab is not None:
                clobber_slab.fill_(float("nan"))

        eng.embed_tokens = SimpleNamespace(
            table_memory="disk",
            columns=None,
            gather_rows=_gather_rows,
        )
        eng.wkv = lambda rows: rows
        return eng

    captured: list[object] = []

    def _fake_post_gate(prev, *args):
        captured.append(prev.clone() if isinstance(prev, torch.Tensor) else prev)

    monkeypatch.setattr(tl_engram, "engram_post_gate", _fake_post_gate)
    monkeypatch.setattr(tl_engram, "engram_post_gate_blocked", _fake_post_gate)
    monkeypatch.setattr(
        engram_module, "tensor_model_parallel_all_reduce", lambda x: x
    )

    hash_ids = torch.zeros((4, 24), dtype=torch.int64)
    hidden = torch.zeros((4, 4, 4), dtype=torch.float32)
    post_mix = torch.ones((4, 4), dtype=torch.float32)
    res_mix = torch.zeros((4, 4, 4), dtype=torch.float32)

    # Case A: 4D banded with DirectMesh exposing exchange_arena_base/exchange_async
    # keeps the release_bands() fast path untouched.
    events_a: list[str] = []
    mesh_barrier = SimpleNamespace(
        slab_tensor=torch.ones((2, 2, 2, 2), dtype=torch.float32),
        exchange_arena_base=0,
        exchange_async=lambda *args: (lambda: None),
    )
    monkeypatch.setattr(sp_prefill, "_tp_direct_mesh", lambda: mesh_barrier)
    sp_a = sp_prefill.SPRows(num_tokens=4, world_size=2, rank=0, unreduced=True)
    monkeypatch.setattr(
        sp_prefill.SPRows,
        "release_bands",
        lambda self, p: (events_a.append("release_bands"), p.sum())[1],
    )
    captured.clear()
    _make_engram(events_a).forward(
        hidden[:2],
        hash_ids,
        sp_rows=sp_a,
        previous_output=collectives.RankOrderParts(mesh_barrier.slab_tensor),
        post_mix=post_mix[:2],
        res_mix=res_mix[:2],
    )
    assert events_a == ["release_bands", "gather_rows"]

    # Case B: 4D banded WITHOUT a usable release barrier must NOT call
    # release_bands(), and must materialize via finish()+sum() before
    # gather_rows overwrites the slab. Covers missing attrs,
    # exchange_arena_base=None, and exchange_async=None.
    def _fail_release_bands(self, p):
        raise AssertionError("non-barrier path must not call release_bands")

    monkeypatch.setattr(sp_prefill.SPRows, "release_bands", _fail_release_bands)
    for label, make_mesh in (
        ("missing_attrs", lambda s: SimpleNamespace(slab_tensor=s)),
        (
            "arena_base_none",
            lambda s: SimpleNamespace(
                slab_tensor=s,
                exchange_arena_base=None,
                exchange_async=lambda *args: (lambda: None),
            ),
        ),
        (
            "exchange_async_none",
            lambda s: SimpleNamespace(
                slab_tensor=s,
                exchange_arena_base=0,
                exchange_async=None,
            ),
        ),
    ):
        events_b: list[str] = []
        slab_b = torch.full((2, 2, 2, 2), 3.0, dtype=torch.float32)
        mesh_no_barrier = make_mesh(slab_b)
        monkeypatch.setattr(sp_prefill, "_tp_direct_mesh", lambda m=mesh_no_barrier: m)
        sp_b = sp_prefill.SPRows(num_tokens=4, world_size=2, rank=0, unreduced=True)
        finished_b = [False]
        captured.clear()
        _make_engram(events_b, clobber_slab=slab_b).forward(
            hidden[:2],
            hash_ids,
            sp_rows=sp_b,
            previous_output=collectives.RankOrderParts(
                slab_b, finish_tail=lambda: finished_b.__setitem__(0, True)
            ),
            post_mix=post_mix[:2],
            res_mix=res_mix[:2],
        )
        assert finished_b[0] is True, label
        assert torch.equal(
            captured[0], torch.full((2, 4), 6.0, dtype=torch.float32)
        ), label

    # Case C: 3D RankOrderParts aliasing slab_tensor is detached before gather_rows,
    # and 3D RankOrderParts with addend materializes via sum() before clobber.
    events_c: list[str] = []
    slab_c = torch.full((2, 2, 4), 2.5, dtype=torch.float32)
    monkeypatch.setattr(
        sp_prefill, "_tp_direct_mesh", lambda: SimpleNamespace(slab_tensor=slab_c)
    )
    sp_c = sp_prefill.SPRows(num_tokens=4, world_size=2, rank=0, unreduced=True)
    finished_c = [False]
    captured.clear()
    _make_engram(events_c, clobber_slab=slab_c).forward(
        hidden[:2],
        hash_ids,
        sp_rows=sp_c,
        previous_output=collectives.RankOrderParts(
            slab_c, finish_tail=lambda: finished_c.__setitem__(0, True)
        ),
        post_mix=post_mix[:2],
        res_mix=res_mix[:2],
    )
    assert finished_c[0] is True
    assert torch.equal(captured[0], torch.full((2, 2, 4), 2.5, dtype=torch.float32))

    events_c2: list[str] = []
    slab_c2 = torch.full((2, 2, 4), 2.5, dtype=torch.float32)
    addend_c2 = torch.full((2, 4), 1.25, dtype=torch.float32)
    monkeypatch.setattr(
        sp_prefill, "_tp_direct_mesh", lambda: SimpleNamespace(slab_tensor=slab_c2)
    )
    sp_c2 = sp_prefill.SPRows(num_tokens=4, world_size=2, rank=0, unreduced=True)
    finished_c2 = [False]
    captured.clear()
    _make_engram(events_c2, clobber_slab=slab_c2).forward(
        hidden[:2],
        hash_ids,
        sp_rows=sp_c2,
        previous_output=collectives.RankOrderParts(
            slab_c2,
            addend=addend_c2,
            finish_tail=lambda: finished_c2.__setitem__(0, True),
        ),
        post_mix=post_mix[:2],
        res_mix=res_mix[:2],
    )
    assert finished_c2[0] is True
    assert torch.equal(captured[0], torch.full((2, 4), 6.25, dtype=torch.float32))

    # Case D: plain tensor aliasing slab_tensor is detached before gather_rows.
    events_d: list[str] = []
    slab_d = torch.full((2, 4), 4.0, dtype=torch.float32)
    monkeypatch.setattr(
        sp_prefill, "_tp_direct_mesh", lambda: SimpleNamespace(slab_tensor=slab_d)
    )
    sp_d = sp_prefill.SPRows(num_tokens=4, world_size=2, rank=0, unreduced=True)
    captured.clear()
    _make_engram(events_d, clobber_slab=slab_d).forward(
        hidden[:2],
        hash_ids,
        sp_rows=sp_d,
        previous_output=slab_d,
        post_mix=post_mix[:2],
        res_mix=res_mix[:2],
    )
    assert torch.equal(captured[0], torch.full((2, 4), 4.0, dtype=torch.float32))

    # Case E: prefetch_sp_rows_async registers the side-stream event, and
    # consuming that prefetch waits on and clears it without calling release_bands().
    dev = torch.device("cuda", 0)
    waited: list[object] = []
    recorded: list[object] = []

    class _FakeEvent:
        def __init__(self, tag: str):
            self.tag = tag

        def record(self, stream):
            recorded.append((self.tag, stream))

    class _FakeStream:
        def wait_event(self, e):
            waited.append(e)

    @contextmanager
    def _fake_stream_ctx(s):
        yield s

    sp_prefill._PENDING_SIDE_MESH_EVENTS.clear()
    try:
        ev_in = _FakeEvent("in")
        ev_done = _FakeEvent("done")
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)
        monkeypatch.setattr(
            torch.cuda, "current_stream", lambda device=None: _FakeStream()
        )
        events_e: list[str] = []
        eng_e = _make_engram(events_e)
        pf_rows = SimpleNamespace(
            device=dev,
            shape=(2, 4),
            dtype=torch.float32,
            record_stream=lambda s: None,
        )

        class _CudaDeviceTensor:
            device = dev

            def __getitem__(self, item):
                return self

        eng_e.staged_rows = _CudaDeviceTensor()
        eng_e.embed_tokens = SimpleNamespace(
            table_memory="disk", columns=object(), gather_rows=lambda d: None
        )
        wkv_e = engram_module._PaddedColumnParallelLinear.__new__(
            engram_module._PaddedColumnParallelLinear
        )
        nn.Module.__init__(wkv_e)
        wkv_e.sp_shards = (object(),)
        wkv_e.local_sp_product = lambda rows, cap: torch.zeros((2, 2, 4))
        eng_e.wkv = wkv_e
        eng_e._pf_ev_in = ev_in
        eng_e._pf_ev_done = ev_done
        monkeypatch.setattr(
            engram_module, "interleaved_sp_rows", lambda rows, sp: pf_rows
        )
        sp_e = sp_prefill.SPRows(num_tokens=4, world_size=2, rank=0, unreduced=True)
        eng_e.prefetch_sp_rows_async(sp_e, 4, _FakeStream(), _FakeStream())
        assert sp_prefill._PENDING_SIDE_MESH_EVENTS.get(dev) is ev_done
        assert waited == [ev_in]
        waited.clear()

        monkeypatch.setattr(
            sp_prefill.SPRows,
            "release_bands",
            lambda self, p: (_ for _ in ()).throw(
                AssertionError("prefetch path must not call release_bands")
            ),
        )
        eng_e.forward(
            hidden[:2],
            hash_ids,
            sp_rows=sp_e,
            previous_output=collectives.RankOrderParts(
                torch.ones((2, 2, 2, 2), dtype=torch.float32)
            ),
            post_mix=post_mix[:2],
            res_mix=res_mix[:2],
        )
        assert waited == [ev_done]
        assert dev not in sp_prefill._PENDING_SIDE_MESH_EVENTS

        # Discarded prefetch (sp_rows=None) also waits on and clears its event.
        waited.clear()
        ev_stale = _FakeEvent("stale")
        eng_e._pf_ev_done = ev_stale
        eng_e.prefetch_sp_rows_async(sp_e, 4, _FakeStream(), _FakeStream())
        assert sp_prefill._PENDING_SIDE_MESH_EVENTS.get(dev) is ev_stale
        waited.clear()
        monkeypatch.setattr(tl_engram, "engram_gate", lambda *args: None)
        monkeypatch.setattr(tl_engram, "engram_gate_blocked", lambda *args: None)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        eng_e._disk_prepared_tokens = 8
        eng_e.staged_rows = torch.zeros((8, 4), dtype=torch.float32)
        eng_e.wkv = nn.Identity()
        eng_e.embed_tokens = SimpleNamespace(
            table_memory="disk", columns=None, gather_rows=lambda d: None
        )
        eng_e.forward(
            hidden[:2],
            hash_ids,
            sp_rows=None,
            previous_output=None,
        )
        assert waited == [ev_stale]
        assert dev not in sp_prefill._PENDING_SIDE_MESH_EVENTS
    finally:
        sp_prefill._PENDING_SIDE_MESH_EVENTS.clear()
