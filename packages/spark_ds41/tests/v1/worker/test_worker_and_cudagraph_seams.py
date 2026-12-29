# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker, InputBatch, GPUModelRunner, CudaGraphManager, DFlash CUDAGraph, warmup, and Workspace seams."""

from __future__ import annotations

import contextlib
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock, patch
from weakref import ref

import numpy as np
import pytest
import torch

import spark_ds41.runner.mixin as spark_runner_mixin
import spark_ds41.worker.mixin as spark_worker_mixin
import vllm.v1.worker.gpu.cudagraph_utils as gpu_cudagraph_utils
import vllm.v1.worker.gpu.kv_connector as kv_connector_module
import vllm.v1.worker.gpu.model_runner as model_runner_module
import vllm.v1.worker.workspace as workspace
from tests.v1.core.utils import new_kv_cache_group
from vllm.config import (
    CompilationConfig,
    CUDAGraphMode,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.distributed.device_communicators import pynccl_allocator
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.utils.mem_constants import GiB_bytes
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.worker import gpu_worker
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import (
    InputBatch,
    InputBuffers,
    assign_dummy_blocks,
    set_dummy_context,
)
from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector
from vllm.v1.worker.gpu.model_runner import GPUModelRunner


@pytest.fixture(autouse=True)
def _reset_graph_pool_id():
    pynccl_allocator._graph_pool_id = None
    yield
    pynccl_allocator._graph_pool_id = None


# ============================================================================
# InputBatch & TileLang token_counts seams
# ============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("requests", [1, 8, 16, 127, 128, 129, 257])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("dead_rows", [False, True])
def test_token_counts_preserve_commits_and_rejections(
    requests, index_dtype, dead_rows
):
    """DS41F's five drafts, prefill chunks and dead rows commit the same tokens."""
    from vllm.v1.worker.gpu.input_batch import (
        _get_num_sampled_and_rejected_kernel,
        get_num_sampled_and_rejected,
    )

    torch.manual_seed(41 + requests)
    capacity = requests + 19
    idx = torch.randperm(capacity, device="cuda")[:requests].to(index_dtype)
    prefill = torch.randint(1, 1048577, (capacity,), device="cuda", dtype=torch.int32)
    seq = (
        prefill[idx.long()]
        + torch.arange(requests, device="cuda", dtype=torch.int32) % 3
        - 1
    )
    widths = torch.arange(requests, device="cuda", dtype=torch.int32) % 6 + 1
    cu = torch.cat((widths.new_zeros(1), widths.cumsum(0).int())) + 13
    sampled = torch.arange(requests, device="cuda", dtype=torch.int32) % (widths + 1)
    cut = widths - 2 if dead_rows else None
    read_only = [seq, cu, idx, prefill] + ([] if cut is None else [cut])
    before = [x.clone() for x in read_only]
    original = sampled.clone()

    reference = None
    rejected_ref = None
    if not dead_rows:
        reference = sampled.clone()
        rejected_ref = torch.empty_like(reference)
        _get_num_sampled_and_rejected_kernel[(requests,)](
            reference,
            rejected_ref,
            seq,
            cu,
            idx,
            prefill,
        )

    actual, actual_rejected = get_num_sampled_and_rejected(
        sampled, seq, cu, idx, prefill, cut
    )
    live = seq >= prefill[idx.long()]
    expected = original if cut is None else torch.minimum(original, cut + 1)
    expected = torch.where(live, expected, 0)
    expected_rejected = torch.where(live, widths - expected, 0)
    assert actual.data_ptr() == sampled.data_ptr()
    assert torch.equal(actual, expected)
    assert torch.equal(actual_rejected, expected_rejected)
    if reference is not None and rejected_ref is not None:
        assert torch.equal(actual, reference)
        assert torch.equal(actual_rejected, rejected_ref)
    for x, saved in zip(read_only, before):
        assert torch.equal(x, saved)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_token_counts_graph_replay_uses_current_prefill_and_dead_cuts():
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected

    def t(x):
        return torch.tensor(x, dtype=torch.int32, device="cuda")

    sampled, seq, cu, idx, prefill, cut = (
        t([6, 6, 1]),
        t([100, 19, 20]),
        t([0, 6, 12, 13]),
        t([2, 0, 3]),
        t([20, 80, 100, 20]),
        t([2, 4, 0]),
    )
    get_num_sampled_and_rejected(sampled, seq, cu, idx, prefill, cut)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side), torch.cuda.graph(graph):
        output, rejected = get_num_sampled_and_rejected(
            sampled, seq, cu, idx, prefill, cut
        )
    torch.cuda.current_stream().wait_stream(side)
    sampled.copy_(t([6, 6, 1]))
    cut.copy_(t([4, -1, 0]))
    seq.copy_(t([99, 20, 20]))
    graph.replay()
    assert output.tolist() == [0, 0, 1]
    assert rejected.tolist() == [0, 6, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_token_counts_empty_batch():
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected

    empty = torch.empty(0, device="cuda", dtype=torch.int32)
    actual, rejected = get_num_sampled_and_rejected(empty, empty, empty, empty, empty)
    assert actual is empty
    assert rejected.numel() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_token_counts_unpadded_length_when_num_sampled_is_none():
    """Under CUDAGraphMode.FULL, seq_lens is padded (e.g. 8) while idx_mapping
    has length num_reqs (e.g. 7); num_sampled=None must allocate num_reqs."""
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected

    seq_lens = torch.tensor(
        [25, 30, 10, 40, 50, 60, 70, 0], device="cuda", dtype=torch.int32
    )
    cu_num_logits = torch.arange(8, device="cuda", dtype=torch.int32)
    idx_mapping = torch.arange(7, device="cuda", dtype=torch.int32)
    prefill_len = torch.tensor(
        [20, 20, 20, 20, 20, 20, 20, 20], device="cuda", dtype=torch.int32
    )
    actual, rejected = get_num_sampled_and_rejected(
        None, seq_lens, cu_num_logits, idx_mapping, prefill_len
    )
    assert actual.shape == (7,)
    assert rejected.shape == (7,)
    assert actual.tolist() == [1, 1, 0, 1, 1, 1, 1]
    assert rejected.tolist() == [0, 0, 0, 0, 0, 0, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_token_counts_preserve_capacity_tail_and_accept_full_dead_cut_buffer():
    from spark_ds41.sampling.tilelang_token_counts import count_tokens

    def t(x):
        return torch.tensor(x, dtype=torch.int32, device="cuda")

    sampled, rejected = t([6, 3, 99, 99]), t([-1, -1, 77, 77])
    seq, cu, idx = t([80, 20, 90, 90]), t([0, 6, 12, 999]), t([2, 0])
    prefill, cut = t([20, 40, 80, 80]), t([3, 0, 999, 999])
    count_tokens(sampled, rejected, seq, cu, idx, prefill, cut)
    assert sampled.tolist() == [4, 1, 99, 99]
    assert rejected.tolist() == [2, 5, 77, 77]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_token_counts_owner_declares_both_index_and_dead_row_variants():
    from spark_ds41.runner.step_kernels import register_input_batch_warmups
    from spark_ds41.sampling.tilelang_token_counts import count_tokens, counts_kernel
    from spark_ds41.tilelang import prepare

    registry = JitWarmupRegistry(None)
    with registry.activate():
        register_input_batch_warmups(dead_rows=True)
    calls = [c for c in prepare.declared_calls(registry) if c[0] is counts_kernel]
    assert {(args[0], args[1], args[3]) for _, args, _ in calls} == {
        (dead, index, one)
        for dead, one in ((False, False), (True, False), (False, True))
        for index in ("int32", "int64")
    }
    prepare.prepare_declared(registry)
    for dead_rows, one in ((False, False), (True, False), (False, True)):
        for dtype in (torch.int32, torch.int64):
            ones = torch.ones(1, device="cuda", dtype=torch.int32)
            sampled = torch.full_like(ones, -5) if one else ones
            rejected = torch.empty_like(ones)
            idx = torch.zeros(1, device="cuda", dtype=dtype)
            cu = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
            count_tokens(
                sampled,
                rejected,
                ones,
                cu,
                idx,
                ones,
                ones if dead_rows else None,
                one,
            )
            assert sampled.item() == 1
            assert rejected.item() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("requests", [1, 8, 16, 127, 128, 129, 257])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_one_sampled_token_counts_without_a_fill(requests, index_dtype):
    from vllm.v1.worker.gpu.input_batch import (
        _get_num_sampled_and_rejected_kernel,
        get_num_sampled_and_rejected,
    )

    torch.manual_seed(97 + requests)
    capacity = requests + 19
    idx = torch.randperm(capacity, device="cuda")[:requests].to(index_dtype)
    prefill = torch.randint(1, 1048577, (capacity,), device="cuda", dtype=torch.int32)
    seq = (
        prefill[idx.long()]
        + torch.arange(requests, device="cuda", dtype=torch.int32) % 3
        - 1
    )
    cu = torch.arange(requests + 1, device="cuda", dtype=torch.int32) + 7
    read_only = [seq, cu, idx, prefill]
    before = [x.clone() for x in read_only]

    expected, expected_rejected = get_num_sampled_and_rejected(
        seq.new_ones(requests), seq, cu, idx, prefill
    )
    triton_sampled = seq.new_ones(requests)
    triton_rejected = torch.empty_like(triton_sampled)
    _get_num_sampled_and_rejected_kernel[(requests,)](
        triton_sampled, triton_rejected, seq, cu, idx, prefill
    )
    actual, rejected = get_num_sampled_and_rejected(None, seq, cu, idx, prefill)
    assert actual.dtype == rejected.dtype == torch.int32
    assert actual.shape == rejected.shape == (requests,)
    assert torch.equal(actual, expected)
    assert torch.equal(rejected, expected_rejected)
    assert torch.equal(actual, triton_sampled)
    assert torch.equal(rejected, triton_rejected)
    assert torch.equal(actual, (seq >= prefill[idx.long()]).int())
    assert not rejected.any()
    for x, saved in zip(read_only, before):
        assert torch.equal(x, saved)


# ============================================================================
# GPUModelRunner capture, connector metadata, & DS4.1 profiling seams
# ============================================================================


def _make_capture_runner(captured: bool) -> GPUModelRunner:
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.vllm_config = SimpleNamespace()
    runner.model_state = SimpleNamespace(supports_mm_inputs=False)
    runner.cudagraph_manager = SimpleNamespace(
        needs_capture=lambda: captured,
        capture=lambda *args, **kwargs: None,
        capture_stream=None,
    )
    runner.lora_config = None
    runner.maybe_setup_dummy_loras = lambda _cfg: contextlib.nullcontext()
    runner.draft_context = contextlib.nullcontext
    runner.encoder_cudagraph_manager = None
    runner.speculator = None
    runner.adaptive_verification = None
    runner.model = None
    runner.input_buffers = None
    runner.pcp_manager = None
    runner.pp_handler = None
    runner.intermediate_tensors = None
    runner.block_tables = None
    runner.attn_groups = None
    runner.kv_cache_config = None
    runner.use_aux_hidden_state_outputs = False
    runner.kv_connector = model_runner_module.NO_OP_KV_CONNECTOR
    return runner


@pytest.mark.parametrize("profile_only", [False, True])
def test_capture_model_excludes_adaptive_verification_warmup_in_profile_only(
    monkeypatch, profile_only
):
    from spark_ds41.worker import display_carveout

    runner = _make_capture_runner(captured=True)
    monkeypatch.setattr(
        runner.cudagraph_manager,
        "captured_token_counts",
        lambda: [1, 2],
        raising=False,
    )
    total, cached = 16 << 30, [0]
    calls: list[tuple[str, object]] = []

    def _warm_tail_shapes(dummy_run, token_counts):
        cached[0] = 2 << 30
        calls.append(("warm_tail_shapes", list(token_counts)))

    runner.adaptive_verification = SimpleNamespace(
        warm_tail_shapes=_warm_tail_shapes,
        load_draft_budget_kernels=lambda: calls.append(
            ("load_draft_budget_kernels", None)
        ),
    )
    monkeypatch.setattr(
        model_runner_module, "freeze_gc_for_cudagraph_capture", contextlib.nullcontext
    )
    monkeypatch.setattr(
        torch.accelerator, "empty_cache", lambda: cached.__setitem__(0, 0)
    )
    monkeypatch.setattr(
        torch.accelerator, "get_memory_info", lambda: (total - cached[0], total)
    )
    monkeypatch.setattr(model_runner_module, "lock_workspace", lambda: None)
    monkeypatch.setattr(display_carveout, "start_checks", lambda: None)

    assert runner.capture_model(profile_only=profile_only) == 0
    assert calls == (
        []
        if profile_only
        else [
            ("warm_tail_shapes", [1, 2]),
            ("load_draft_budget_kernels", None),
        ]
    )


def test_capture_model_flushes_around_speculator_and_unfreezes_gc_before_tail_warmup(
    monkeypatch,
):
    from spark_ds41.worker import display_carveout

    runner = _make_capture_runner(captured=True)
    runner._draft_workspace_lane = 1
    monkeypatch.setattr(
        runner.cudagraph_manager,
        "captured_token_counts",
        lambda: [1, 2],
        raising=False,
    )
    events: list[str] = []

    @contextlib.contextmanager
    def _freeze_gc():
        events.append("gc_freeze_enter")
        yield
        events.append("gc_freeze_exit")

    runner.cudagraph_manager.capture = lambda *a, **kw: events.append("target_capture")
    runner.speculator = SimpleNamespace(
        capture=lambda: events.append("speculator_capture")
    )
    runner.adaptive_verification = SimpleNamespace(
        warm_tail_shapes=lambda *a: events.append("warm_tail_shapes"),
        load_draft_budget_kernels=lambda: events.append("load_draft_budget_kernels"),
    )
    monkeypatch.setattr(
        model_runner_module, "freeze_gc_for_cudagraph_capture", _freeze_gc
    )
    monkeypatch.setattr(
        torch.accelerator, "empty_cache", lambda: events.append("empty_cache")
    )
    monkeypatch.setattr(
        torch.accelerator, "get_memory_info", lambda: (16 << 30, 16 << 30)
    )
    monkeypatch.setattr(model_runner_module, "lock_workspace", lambda: None)
    monkeypatch.setattr(display_carveout, "start_checks", lambda: None)

    assert runner.capture_model(profile_only=False) == 0
    assert events == [
        "gc_freeze_enter",
        "empty_cache",
        "target_capture",
        "empty_cache",
        "speculator_capture",
        "empty_cache",
        "gc_freeze_exit",
        "warm_tail_shapes",
        "load_draft_budget_kernels",
        "empty_cache",
    ]


class _StopAfterAttention(Exception):
    pass


@pytest.mark.parametrize("has_kv_transfer_group", [False, True])
def test_full_cudagraph_decode_attn_prep_follows_kv_connector(
    monkeypatch: pytest.MonkeyPatch, has_kv_transfer_group: bool
):
    monkeypatch.setattr(
        kv_connector_module, "has_kv_transfer_group", lambda: has_kv_transfer_group
    )
    monkeypatch.setattr(
        kv_connector_module,
        "get_kv_transfer_group",
        lambda: Mock(skips_attn_metadata_for_full_cg=False),
    )
    connector = model_runner_module.get_kv_connector(
        SimpleNamespace(
            model_config=None,
            parallel_config=SimpleNamespace(pipeline_parallel_size=1),
            kv_transfer_config=None,
        ),
        SimpleNamespace(),
        {},
        Mock(),
    )
    if has_kv_transfer_group:
        assert isinstance(connector, ActiveKVConnector)
    else:
        assert connector is model_runner_module.NO_OP_KV_CONNECTOR

    events: list[tuple] = []
    input_batch = SimpleNamespace(
        num_reqs=1,
        num_reqs_after_padding=1,
        num_tokens=6,
        req_ids=["decode-request"],
        idx_mapping=torch.zeros(1, dtype=torch.int32),
        seq_lens=torch.ones(1, dtype=torch.int32),
        input_ids=torch.zeros(6, dtype=torch.int32),
        positions=torch.zeros(6, dtype=torch.int64),
    )
    block_tables, slot_mappings = object(), object()

    def stop_before_model_inputs(*args):
        raise _StopAfterAttention

    model_state = SimpleNamespace(
        max_cudagraph_query_len=None,
        requires_eager_execution=lambda *args: False,
        preprocess_state=lambda *args: None,
        stage_full_cudagraph_attn=lambda batch: events.append(("stage", batch)),
        prepare_attn=lambda *args, **kwargs: events.append(
            ("prepare_attn", args, kwargs)
        ),
        prepare_inputs=stop_before_model_inputs,
    )
    scheduler_output = SimpleNamespace(
        scheduled_new_reqs=[],
        total_num_scheduled_tokens=6,
        num_scheduled_tokens={"decode-request": 6},
        skip_drafts=False,
        kv_connector_metadata=object(),
        has_pending_kv_transfers=False,
        has_sync_kv_loads=False,
    )
    runner = SimpleNamespace(
        **{
            name: lambda *args: None
            for name in (
                "update_pp_decode_requests",
                "finish_requests",
                "free_states",
                "add_requests",
                "update_requests",
                "_spark_try_reuse_segment_prep",
                "_spark_invalidate_segment_prep_cache",
            )
        },
        draft_tokens_handler=SimpleNamespace(begin_step=lambda *a: None),
        block_tables=SimpleNamespace(apply_staged_writes=lambda: None),
        kv_connector=connector,
        adaptive_verification=None,
        speculator=SimpleNamespace(uses_target_attn_metadata=False),
        model_state=model_state,
        lora_config=None,
        is_encoder_decoder=False,
        dp_size=1,
        dp_rank=0,
        dcp_size=1,
        dcp_rank=0,
        cp_interleave=1,
        pcp_manager=None,
        ubatch_runner=None,
        parallel_config=SimpleNamespace(),
        observability_config=SimpleNamespace(cudagraph_metrics=False),
        decode_query_len=6,
        uniform_decode_query_len=6,
        cudagraph_manager=SimpleNamespace(
            captures_full_attn_metadata=True, use_breakable_cg=False
        ),
        gather_batch_req_state=lambda *args: (SimpleNamespace(num_tokens=6), 6),
        prepare_inputs=lambda *args: input_batch,
        prepare_attn=lambda batch: (block_tables, slot_mappings),
        req_states=SimpleNamespace(
            draft_tokens=None, num_computed_tokens=SimpleNamespace(gpu=None)
        ),
        input_buffers=SimpleNamespace(dcp_local_seq_lens=None),
        kv_cache_config=SimpleNamespace(),
        attn_groups=[[]],
        uses_inputs_embeds=False,
    )
    batch_desc = SimpleNamespace(
        num_tokens=6, cg_mode=CUDAGraphMode.FULL, num_ubatches=1
    )
    monkeypatch.setattr(
        model_runner_module,
        "dispatch_cg_and_sync_dp",
        lambda *args, **kwargs: (batch_desc, None),
    )
    monkeypatch.setattr(
        model_runner_module,
        "build_slot_mappings_by_layer",
        lambda slots, config: events.append(("slot_mappings_by_layer", slots)) or {},
    )

    with pytest.raises(_StopAfterAttention):
        GPUModelRunner.execute_model(runner, scheduler_output)

    if has_kv_transfer_group:
        assert events == [
            ("slot_mappings_by_layer", slot_mappings),
            (
                "prepare_attn",
                (
                    input_batch,
                    CUDAGraphMode.FULL,
                    block_tables,
                    slot_mappings,
                    runner.attn_groups,
                    runner.kv_cache_config,
                ),
                {"for_capture": False},
            ),
        ]
    else:
        assert events == [("stage", input_batch)]


@pytest.mark.parametrize(
    "architecture",
    [
        "DeepseekV4ForCausalLM",
        "DeepseekV4ForConditionalGeneration",
        "DeepseekV41ForCausalLM",
    ],
)
@pytest.mark.parametrize(
    ("init_fails", "dummy_run_fails"),
    [(False, False), (False, True), (True, False)],
)
def test_deepseek_v4_attention_profile_uses_reachable_prefill_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
    architecture: str,
    init_fails: bool,
    dummy_run_fails: bool,
):
    from vllm.v1.core import kv_cache_planning

    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.model_config = SimpleNamespace(architecture=architecture)
    runner.max_num_tokens = 4096
    runner.vllm_config = vllm_config = object()
    layer_configs = {"l0": object()}
    runner.get_kv_cache_layer_configs = lambda: layer_configs
    groups = [object(), object()]
    group_calls: list[object] = []
    monkeypatch.setattr(
        kv_cache_planning,
        "get_global_kv_cache_groups",
        lambda config, specs: group_calls.append((config, specs)) or groups,
    )
    events: list[object] = []

    def init_kv(_, *, num_blocks=None):
        events.append(("init-kv", num_blocks))
        if init_fails:
            raise RuntimeError("expected DeepSeek V4 KV initialization failure")

    for mod in (model_runner_module, spark_runner_mixin):
        monkeypatch.setattr(
            mod, "_init_minimal_kv_cache_for_profiling", init_kv, raising=False
        )
        monkeypatch.setattr(
            mod,
            "_teardown_profiling_state",
            lambda _: events.append("cleanup"),
            raising=False,
        )

    def dummy_run(*args, **kwargs):
        events.append(("dummy-run", args, kwargs))
        if dummy_run_fails:
            raise RuntimeError("expected DeepSeek V4 profile failure")
        return torch.empty(1), torch.empty(1)

    runner._dummy_run = dummy_run
    monkeypatch.setattr(
        torch.accelerator, "synchronize", lambda: events.append("sync")
    )

    prepare = lambda: events.append("prepare")

    if init_fails:
        with pytest.raises(
            RuntimeError, match="expected DeepSeek V4 KV initialization failure"
        ):
            runner._profile_deepseek_v4_attention(prepare)
    elif dummy_run_fails:
        with pytest.raises(RuntimeError, match="expected DeepSeek V4 profile failure"):
            runner._profile_deepseek_v4_attention(prepare)
    else:
        runner._profile_deepseek_v4_attention(prepare)

    assert group_calls == [(vllm_config, [layer_configs])]
    assert events[0] == ("init-kv", 1 + len(groups))
    if init_fails:
        assert events == [("init-kv", 1 + len(groups)), "cleanup"]
    else:
        assert events[1] == "prepare"
        assert events[2] == (
            "dummy-run",
            (4096,),
            {
                "skip_eplb": True,
                "is_profile": True,
                "single_request_prefill": True,
                "profile_all_kv_cache_groups": True,
            },
        )
    assert events[-1] == "cleanup"
    if not init_fails and not dummy_run_fails:
        assert events[-2] == "sync"


def test_deepseek_v4_attention_profile_skips_other_architectures(monkeypatch):
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.model_config = SimpleNamespace(architecture="OtherArchitecture")
    initialized = False

    def record_initialization(*args, **kwargs):
        nonlocal initialized
        initialized = True

    for mod in (model_runner_module, spark_runner_mixin):
        monkeypatch.setattr(
            mod,
            "_init_minimal_kv_cache_for_profiling",
            record_initialization,
            raising=False,
        )

    runner._profile_deepseek_v4_attention()
    assert not initialized


def test_profile_run_releases_generic_outputs_before_deepseek_profile(monkeypatch):
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.model_state = SimpleNamespace(supports_mm_inputs=False)
    runner.supports_mm_inputs = False
    runner.max_num_tokens = 4096
    runner.is_last_pp_rank = False
    runner.model = torch.nn.Module()
    runner.speculator = None
    runner._draft_workspace_lane = 1
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    events: list[object] = []
    output_refs: list[ref] = []

    class ProfileOutput:
        pass

    def dummy_run(*args, **kwargs):
        events.append(("dummy-run", args, kwargs))
        outputs = (ProfileOutput(), ProfileOutput())
        output_refs.extend(ref(output) for output in outputs)
        return outputs

    def profile_attention(prepare_profile_state=None):
        assert all(output_ref() is None for output_ref in output_refs)
        events.append("profile-attention")

    runner._dummy_run = dummy_run
    runner._profile_deepseek_v4_attention = profile_attention
    runner.reset_encoder_cache = lambda: events.append("reset-encoder-cache")
    monkeypatch.setattr(
        torch.accelerator, "synchronize", lambda: events.append("sync")
    )

    runner.profile_run()
    assert "profile-attention" in events


def test_add_requests_skips_sampler_apply_staged_writes_when_no_new_reqs():
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.sampler = SimpleNamespace(apply_staged_writes=Mock())
    scheduler_output = SimpleNamespace(scheduled_new_reqs=[])

    runner.add_requests(scheduler_output)

    runner.sampler.apply_staged_writes.assert_not_called()


# ============================================================================
# CudaGraphManager, DFlash CUDAGraph, & CUDAGraph memory profiling seams
# ============================================================================


def _create_vllm_config() -> MagicMock:
    compilation_config = CompilationConfig(
        cudagraph_mode="FULL",
        cudagraph_capture_sizes=[4],
    )
    compilation_config.max_cudagraph_capture_size = 4
    compilation_config.post_init_cudagraph_sizes()

    vllm_config = MagicMock(spec=VllmConfig)
    vllm_config.compilation_config = compilation_config
    vllm_config.scheduler_config = SchedulerConfig.default_factory(max_num_seqs=4)
    vllm_config.parallel_config = ParallelConfig()
    vllm_config.speculative_config = None
    vllm_config.num_speculative_tokens = 0
    vllm_config.model_config = SimpleNamespace(
        max_model_len=8192,
        supports_multimodal_inputs=False,
        enable_prompt_embeds=False,
    )
    return vllm_config


def _create_decode_vllm_config(
    capture_sizes: list[int],
    num_speculative_tokens: int = 0,
    max_num_seqs: int = 8,
) -> MagicMock:
    compilation_config = CompilationConfig(
        cudagraph_mode="FULL_AND_PIECEWISE",
        cudagraph_capture_sizes=capture_sizes,
    )
    compilation_config.max_cudagraph_capture_size = capture_sizes[-1]
    compilation_config.post_init_cudagraph_sizes()

    vllm_config = MagicMock(spec=VllmConfig)
    vllm_config.compilation_config = compilation_config
    vllm_config.scheduler_config = SchedulerConfig.default_factory(
        max_num_seqs=max_num_seqs
    )
    vllm_config.parallel_config = ParallelConfig()
    vllm_config.model_config = SimpleNamespace(max_model_len=1048576)
    vllm_config.num_speculative_tokens = num_speculative_tokens
    vllm_config.uniform_decode_query_len = 1 + num_speculative_tokens
    if num_speculative_tokens == 0:
        vllm_config.speculative_config = None
    else:
        speculative_config = MagicMock()
        speculative_config.uses_dynamic_speculative_decoding.return_value = False
        speculative_config.uses_batch_size_dynamic_speculative_decoding.return_value = (
            False
        )
        speculative_config.uses_acceptance_length_adaptation.return_value = False
        speculative_config.num_speculative_tokens_per_batch_size = None
        vllm_config.speculative_config = speculative_config
    return vllm_config


def _make_spec_decode_manager(
    monkeypatch,
    decode_query_len: int,
    capture_sizes: list[int] | None = None,
    num_speculative_tokens: int = 0,
    max_num_seqs: int = 8,
    varlen_decode: bool = False,
) -> gpu_cudagraph_utils.CudaGraphManager:
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils.current_platform,
        "get_global_graph_pool",
        lambda: object(),
    )
    manager = gpu_cudagraph_utils.CudaGraphManager(
        vllm_config=_create_decode_vllm_config(
            capture_sizes or [1, 2, 4, 8, 16, 24],
            num_speculative_tokens=num_speculative_tokens,
            max_num_seqs=max_num_seqs,
        ),
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        decode_query_len=decode_query_len,
        varlen_decode=varlen_decode,
    )
    manager._graphs_captured = True
    return manager


@pytest.mark.parametrize("mode", [CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE])
@pytest.mark.parametrize("enabled", [False, True])
def test_dflash_metadata_refresh_precedes_query_and_keeps_live_inputs(
    monkeypatch, mode, enabled
):
    from spark_ds41.spec_decode import dflash_cudagraph as cudagraph

    inputs = SimpleNamespace(
        query_start_loc=torch.arange(5, dtype=torch.int32) * 5,
        seq_lens=torch.tensor([11, 21, 0, 0], dtype=torch.int32),
    )
    tables = SimpleNamespace(
        input_block_tables=[torch.ones(4, 2, dtype=torch.int32)],
        slot_mappings=torch.ones(1, 20, dtype=torch.int64),
    )
    events: list[object] = []

    def refresh(starts, seq, table, slots, nr, nt):
        assert (nr, nt) == (2, 10)
        assert starts.shape == (3,) and seq.shape == (2,)
        assert table.shape == (2, 2) and slots.shape == (10,)
        events.append(("refresh", seq[1].item(), table[1, 0].item(), slots[5].item()))

    group = SimpleNamespace(
        get_metadata_builder=lambda: SimpleNamespace(prepare_cudagraph_replay=refresh)
    )
    monkeypatch.setattr(
        cudagraph, "_prepare_dflash_inputs_to_capture", lambda *a, **kw: ({}, {})
    )

    def capture(self, create_forward, progress_bar_desc):
        desc = BatchExecutionDescriptor(mode, 10, 2, 5)
        forward = create_forward(desc)
        forward(mode)
        inputs.seq_lens[1] = 7
        tables.input_block_tables[0][1, 0] = 3
        tables.slot_mappings[0, 5] = 17
        forward(mode)

    monkeypatch.setattr(cudagraph.CudaGraphManager, "capture", capture)
    manager = cudagraph.DFlashCudaGraphManager.__new__(cudagraph.DFlashCudaGraphManager)
    manager.max_num_reqs, manager.dp_size = 4, 1
    manager.capture(
        lambda *a: events.append("query"),
        inputs,
        tables,
        [[group]],
        None,
        1024,
        causal=False,
        capture_attn_metadata=enabled,
    )
    assert events == (
        [("refresh", 21, 1, 1), "query", ("refresh", 7, 3, 17), "query"]
        if enabled and mode == CUDAGraphMode.FULL
        else ["query", "query"]
    )


@pytest.mark.parametrize("guard", [None, "draft_cp", "table_cp", "model", "builder"])
def test_dflash_metadata_replay_retains_eager_fallback_guards(guard):
    from spark_ds41.spec_decode.dflash import DFlashSpeculator
    from vllm.v1.worker.gpu.model_states.interface import ModelState

    class Model:
        prepare_draft_attn_metadata = ModelState.prepare_draft_attn_metadata

    if guard == "model":
        Model.prepare_draft_attn_metadata = lambda *a, **kw: {}
    builder = SimpleNamespace(prepare_cudagraph_replay=lambda *a: None)
    groups = [[SimpleNamespace(get_metadata_builder=lambda: builder)]]
    if guard == "builder":
        groups[0].append(SimpleNamespace(get_metadata_builder=lambda: object()))
    speculator = SimpleNamespace(
        draft_cp_size=2 if guard == "draft_cp" else 1,
        block_tables=SimpleNamespace(cp_size=2 if guard == "table_cp" else 1),
        model_state=Model(),
        attn_groups=groups,
    )
    assert DFlashSpeculator._compute_full_cg_needs_attn_metadata_build(speculator) == (
        guard is not None
    )


def test_exact_single_request_prefill_descriptor_does_not_pad_other_batches(
    monkeypatch,
):
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils.current_platform, "get_global_graph_pool", lambda: object()
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils, "is_breakable_cudagraph_enabled", lambda: True
    )
    config = _create_vllm_config()
    manager = gpu_cudagraph_utils.ModelCudaGraphManager(
        config,
        torch.device("cpu"),
        CUDAGraphMode.FULL_AND_PIECEWISE,
        decode_query_len=1,
        single_request_prefill_tokens=4096,
    )
    manager._graphs_captured = True
    desc = manager.dispatch(1, 4096, None, 0, max_query_len=4096)
    assert desc.cg_mode == CUDAGraphMode.PIECEWISE
    assert desc.num_reqs == 1 and desc.exact_num_tokens
    for requests, tokens in ((1, 2048), (2, 4096), (1, 4095)):
        desc = manager.dispatch(requests, tokens, None, 0, max_query_len=tokens)
        assert desc.cg_mode == CUDAGraphMode.NONE
    assert manager.dispatch(4, 4, 1, 0, max_query_len=1).cg_mode == CUDAGraphMode.FULL


def test_capture_synchronizes_auxiliary_warmup_streams(monkeypatch):
    lifecycle: list[str] = []
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils.current_platform,
        "get_global_graph_pool",
        lambda: object(),
    )

    manager = gpu_cudagraph_utils.CudaGraphManager(
        vllm_config=_create_vllm_config(),
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL,
        decode_query_len=1,
    )
    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL,
        num_tokens=4,
        num_reqs=4,
        uniform_token_count=1,
    )
    manager._capture_descs[CUDAGraphMode.FULL] = [desc]

    def create_forward_fn(_desc, warmup):
        def forward_fn(_mode):
            lifecycle.append("warmup-forward" if warmup else "capture-forward")

        return forward_fn

    @contextmanager
    def fake_graph_capture(*args, **kwargs):
        yield SimpleNamespace(stream=MagicMock())

    @contextmanager
    def fake_cuda_graph(*args, **kwargs):
        lifecycle.append("capture-begin")
        yield

    fake_offloader = MagicMock()
    with (
        patch.object(gpu_cudagraph_utils, "graph_capture", fake_graph_capture),
        patch.object(gpu_cudagraph_utils, "get_offloader", lambda: fake_offloader),
        patch.object(gpu_cudagraph_utils.torch.cuda, "CUDAGraph"),
        patch.object(gpu_cudagraph_utils.torch.cuda, "graph", fake_cuda_graph),
        patch.object(
            gpu_cudagraph_utils.torch.accelerator,
            "synchronize",
            side_effect=lambda: lifecycle.append("warmup-synchronize"),
        ),
    ):
        manager.capture(create_forward_fn)

    assert lifecycle == [
        "warmup-forward",
        "warmup-synchronize",
        "capture-begin",
        "capture-forward",
    ]


def test_full_mode_prefers_decode_specialization_and_captures_mixed_batches(
    monkeypatch,
):
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils.current_platform, "get_global_graph_pool", lambda: object()
    )
    manager = gpu_cudagraph_utils.CudaGraphManager(
        vllm_config=_create_vllm_config(),
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL,
        decode_query_len=1,
        specialize_full_decode=True,
    )
    manager._graphs_captured = True
    decode = manager.dispatch(2, 2, 1, 0, max_query_len=1)
    prefill = manager.dispatch(1, 4, None, 0, max_query_len=4)
    assert decode.cg_mode == prefill.cg_mode == CUDAGraphMode.FULL
    assert decode.uniform_token_count == 1
    assert prefill.uniform_token_count is None
    assert decode != prefill
    assert {decode, prefill} <= set(manager._capture_descs[CUDAGraphMode.FULL])


def test_varlen_decode_captures_dense_low_concurrency_product(monkeypatch):
    decode_query_len = 8
    manager = _make_spec_decode_manager(
        monkeypatch,
        decode_query_len=decode_query_len,
        capture_sizes=[1, 2, 4, 8, 16, 24, 32],
        num_speculative_tokens=7,
        varlen_decode=True,
    )

    full_descs = manager._capture_descs[CUDAGraphMode.FULL]
    expected_tokens = {
        *range(1, 2 * decode_query_len + 1),
        *(num_reqs * decode_query_len for num_reqs in (3, 4)),
    }
    assert len(full_descs) == len(expected_tokens)
    assert {desc.num_tokens for desc in full_descs} == expected_tokens
    assert all(
        desc.num_reqs == min(desc.num_tokens, 8) for desc in full_descs
    )

    dense_shapes = {
        *(
            (num_reqs, num_tokens)
            for num_reqs in (1, 2)
            for num_tokens in range(num_reqs, num_reqs * decode_query_len + 1)
        ),
        *((num_reqs, num_reqs * decode_query_len) for num_reqs in (3, 4)),
    }

    for num_reqs, num_tokens in dense_shapes:
        desc = manager.dispatch(
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            uniform_token_count=None,
            num_active_loras=0,
            max_query_len=decode_query_len,
        )
        assert desc.cg_mode == CUDAGraphMode.FULL
        assert desc.num_tokens == num_tokens
        assert desc.num_reqs == min(num_tokens, 8)
        assert desc.num_reqs >= num_reqs

    assert any(desc.num_reqs == 8 and desc.num_tokens == 8 for desc in full_descs)


def test_varlen_decode_covers_odd_c2_and_non_divisor_uniform_batches(monkeypatch):
    decode_query_len = 6
    capture_sizes = [1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 28, 32, 40, 48]
    manager = _make_spec_decode_manager(
        monkeypatch,
        decode_query_len=decode_query_len,
        capture_sizes=capture_sizes,
        num_speculative_tokens=5,
        max_num_seqs=8,
        varlen_decode=True,
    )

    for num_reqs in (1, 2):
        for num_tokens in range(num_reqs, num_reqs * decode_query_len + 1):
            desc = manager.dispatch(
                num_reqs=num_reqs,
                num_tokens=num_tokens,
                uniform_token_count=None,
                num_active_loras=0,
                max_query_len=decode_query_len,
            )
            assert desc.cg_mode == CUDAGraphMode.FULL
            assert desc.num_tokens == num_tokens
            assert desc.num_reqs >= num_reqs

    for num_reqs in range(1, 9):
        num_tokens = num_reqs * decode_query_len
        desc = manager.dispatch(
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            uniform_token_count=decode_query_len,
            num_active_loras=0,
            max_query_len=decode_query_len,
        )
        assert desc.cg_mode == CUDAGraphMode.FULL
        assert desc.num_tokens == num_tokens
        assert desc.num_reqs >= num_reqs


@pytest.mark.parametrize("max_num_seqs", [8, 16])
def test_copy_verification_keeps_native_full_depth_captures(monkeypatch, max_num_seqs):
    """Copy lookahead must not replace the ordinary six-row DSpark shapes."""
    cap = max_num_seqs * 6 + 11
    sizes = [1, 2, 3, 4, 6, 8, *range(12, 33, 4), *range(40, cap, 8), cap]
    manager = _make_spec_decode_manager(
        monkeypatch,
        decode_query_len=17,
        capture_sizes=sizes,
        num_speculative_tokens=5,
        max_num_seqs=max_num_seqs,
        varlen_decode=True,
    )
    for reqs in range(1, max_num_seqs + 1):
        for width in (6, 17):
            rows = reqs * width
            if rows > cap:
                continue
            desc = manager.dispatch(reqs, rows, None, 0, max_query_len=width)
            assert desc.cg_mode == CUDAGraphMode.FULL
            assert desc.num_tokens == rows and desc.num_reqs >= reqs
    for reqs in (1, 2):
        for rows in range(reqs, reqs * 17 + 1):
            desc = manager.dispatch(reqs, rows, None, 0, max_query_len=17)
            assert desc.cg_mode == CUDAGraphMode.FULL
            assert desc.num_tokens == rows and desc.num_reqs >= reqs
    mixed_depth = manager.dispatch(7, 36, None, 0, max_query_len=17)
    assert mixed_depth.cg_mode == CUDAGraphMode.FULL
    assert mixed_depth.num_tokens == 36
    mixed = manager.dispatch(3, 36, None, 0, max_query_len=18)
    assert mixed.cg_mode == CUDAGraphMode.PIECEWISE
    assert all(
        d.num_tokens <= cap for d in manager._capture_descs[CUDAGraphMode.FULL]
    )


@pytest.mark.parametrize(
    ("num_reqs", "num_tokens", "expected_shape"),
    [
        (3, 3, (3, 3)),
        (3, 6, (6, 6)),
        (5, 24, (8, 24)),
    ],
)
def test_varlen_dense_rejection_keeps_larger_full_fallback(
    monkeypatch, num_reqs, num_tokens, expected_shape
):
    manager = _make_spec_decode_manager(
        monkeypatch,
        decode_query_len=8,
        capture_sizes=[1, 2, 4, 8, 16, 24, 32],
        num_speculative_tokens=7,
        varlen_decode=True,
    )

    desc = manager.dispatch(
        num_reqs=num_reqs,
        num_tokens=num_tokens,
        uniform_token_count=None,
        num_active_loras=0,
        max_query_len=2,
    )

    assert desc.cg_mode == CUDAGraphMode.FULL
    assert (desc.num_reqs, desc.num_tokens) == expected_shape


@pytest.mark.parametrize("mode", [CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE])
def test_target_model_full_cudagraph_metadata_and_state_replay(monkeypatch, mode):
    inputs = SimpleNamespace(
        input_ids=torch.zeros(20, dtype=torch.int32),
        positions=torch.zeros(20, dtype=torch.int64),
        query_start_loc=torch.arange(5, dtype=torch.int32) * 5,
        seq_lens=torch.tensor([11, 21, 0, 0], dtype=torch.int32),
        is_padding=torch.ones(20, dtype=torch.bool),
    )
    tables = SimpleNamespace(
        cp_size=1,
        input_block_tables=[torch.ones(4, 2, dtype=torch.int32)],
        slot_mappings=torch.ones(1, 20, dtype=torch.int64),
    )
    events: list[object] = []

    class State:
        supports_captured_full_attn_metadata = True

        def prepare_dummy_inputs(self, nr, nt):
            return {}

        def finalize_cudagraph_inputs(self, model_inputs, cg_mode):
            return None

        def prepare_cudagraph_replay(self, buf, nr, nt):
            events.append(("state_replay", buf.seq_lens[1].item(), nr, nt))

    def refresh(starts, seq, table, slots, nr, nt):
        events.append(
            ("attn_replay", seq[1].item(), table[1, 0].item(), slots[5].item())
        )

    group = SimpleNamespace(
        get_metadata_builder=lambda: SimpleNamespace(prepare_cudagraph_replay=refresh)
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils, "prepare_inputs_to_capture", lambda *a, **kw: ({}, {})
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "set_forward_context",
        contextmanager(lambda *a, **kw: (yield)),
    )

    def capture(self, create_forward, progress_bar_desc):
        desc = BatchExecutionDescriptor(mode, 10, 2, 5)
        forward = create_forward(desc)
        forward(mode)
        inputs.seq_lens[1] = 7
        tables.input_block_tables[0][1, 0] = 3
        tables.slot_mappings[0, 5] = 17
        forward(mode)

    monkeypatch.setattr(gpu_cudagraph_utils.CudaGraphManager, "capture", capture)
    manager = gpu_cudagraph_utils.ModelCudaGraphManager.__new__(
        gpu_cudagraph_utils.ModelCudaGraphManager
    )
    manager.max_num_reqs, manager.dp_size = 4, 1
    manager.is_first_pp_rank = manager.is_last_pp_rank = True
    manager.use_breakable_cg = False
    manager.cudagraph_mode = mode
    manager.vllm_config = _create_vllm_config()
    manager.hidden_states = None
    manager.aux_hidden_states = []
    manager.intermediate_tensors = None
    manager.run_pw_graph = lambda model, model_inputs: model(**model_inputs)

    class Model(torch.nn.Module):
        def forward(self, **kwargs):
            events.append("model")
            return torch.zeros((10, 4))

    with patch.object(
        gpu_cudagraph_utils, "has_compiled_submodule", return_value=True
    ):
        manager.capture(
            Model(),
            State(),
            inputs,
            None,
            tables,
            [[group]],
            None,
        )
    assert manager.captures_full_attn_metadata
    assert events == (
        [
            ("state_replay", 21, 2, 10),
            ("attn_replay", 21, 1, 1),
            "model",
            ("state_replay", 7, 2, 10),
            ("attn_replay", 7, 3, 17),
            "model",
        ]
        if mode == CUDAGraphMode.FULL
        else ["model", "model"]
    )


GLOBAL_POOL = "global-pool"
THROWAWAY_POOL = "throwaway-pool"


class _FakeCudaGraphManager(gpu_cudagraph_utils.CudaGraphManager):
    def __init__(self, needs_capture: bool, num_full_descs: int) -> None:
        self._needs_capture = needs_capture
        self.pool: Any = GLOBAL_POOL
        descs = [
            BatchExecutionDescriptor(CUDAGraphMode.FULL, n, n)
            for n in range(num_full_descs, 0, -1)
        ]
        self._capture_descs = {CUDAGraphMode.FULL: descs} if needs_capture else {}
        self._max_full_descs_to_capture = None
        self._capture_mem_samples: list[Any] | None = None
        self.use_breakable_cg = False
        self.graphs: dict[Any, Any] = {}
        self.graph_capture_resources: dict[Any, list[Any]] = {}
        self._graphs_captured = False

    def needs_capture(self) -> bool:
        return self._needs_capture


class _RecordingGraph:
    def __init__(self, lifecycle: list[str], name: str) -> None:
        self.lifecycle = lifecycle
        self.name = name

    def reset(self) -> None:
        self.lifecycle.append(f"reset-{self.name}")


class _FakePlatform:
    _global_graph_pool: Any = GLOBAL_POOL

    @staticmethod
    def graph_pool_handle() -> Any:
        return THROWAWAY_POOL

    def get_global_graph_pool(self) -> Any:
        return type(self)._global_graph_pool


def _patch_profiling_module(monkeypatch) -> None:
    @contextlib.contextmanager
    def _fake_set_current_vllm_config(_cfg):
        yield

    monkeypatch.setattr(
        gpu_cudagraph_utils, "set_current_vllm_config", _fake_set_current_vllm_config
    )
    _FakePlatform._global_graph_pool = GLOBAL_POOL
    monkeypatch.setattr(gpu_cudagraph_utils, "current_platform", _FakePlatform())
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "_init_minimal_kv_cache_for_profiling",
        lambda r: r.events.append("init"),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "_teardown_profiling_state",
        lambda r: r.events.append("teardown"),
    )
    monkeypatch.setattr(gpu_cudagraph_utils.torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(gpu_cudagraph_utils.torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(
        gpu_cudagraph_utils.torch.accelerator,
        "get_memory_info",
        lambda: (1 << 30, 1 << 30),
    )


def test_profile_cudagraph_memory_tears_down_on_partial_init_error(monkeypatch):
    real_teardown = gpu_cudagraph_utils._teardown_profiling_state
    _patch_profiling_module(monkeypatch)
    runner: Any = GPUModelRunner.__new__(GPUModelRunner)
    runner.events = []
    runner.compilation_config = SimpleNamespace(
        cudagraph_mode=CUDAGraphMode.FULL, static_forward_context={}
    )
    runner.cudagraph_manager = _FakeCudaGraphManager(True, 2)
    runner.vllm_config = SimpleNamespace()
    runner.speculator = None
    runner.model_state = SimpleNamespace(supports_mm_inputs=False)
    runner.cache_config = SimpleNamespace(num_gpu_blocks=1)
    runner.lora_config = None
    runner.encoder_cudagraph_manager = None
    runner.ubatch_runner = None
    runner.pcp_manager = None
    runner.maybe_remove_all_loras = lambda _: runner.events.append("teardown")

    def _partial_init(r) -> None:
        r.events.append("init")
        r.kv_caches = [object()]
        r.attn_groups = [[object()]]
        r.kv_cache_config = object()
        raise RuntimeError("minimal cache initialization failed")

    monkeypatch.setattr(
        gpu_cudagraph_utils, "_init_minimal_kv_cache_for_profiling", _partial_init
    )
    monkeypatch.setattr(gpu_cudagraph_utils, "_teardown_profiling_state", real_teardown)

    with pytest.raises(RuntimeError, match="minimal cache initialization failed"):
        gpu_cudagraph_utils.profile_cudagraph_memory(runner)

    assert runner.events == ["init", "teardown"]
    assert runner.kv_caches == []
    assert runner.attn_groups == []
    assert not hasattr(runner, "kv_cache_config")
    assert runner.cudagraph_manager is None
    assert runner.cache_config.num_gpu_blocks is None
    assert gpu_cudagraph_utils.current_platform.get_global_graph_pool() == GLOBAL_POOL


def test_profile_cudagraph_memory_redirects_speculator_managers(monkeypatch):
    _patch_profiling_module(monkeypatch)
    runner: Any = GPUModelRunner.__new__(GPUModelRunner)
    runner.events = []
    runner.compilation_config = SimpleNamespace(
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE
    )
    runner.cudagraph_manager = _FakeCudaGraphManager(True, 2)
    runner.vllm_config = SimpleNamespace()
    runner.needs_cudagraph_capture = lambda: True
    prefill_manager = _FakeCudaGraphManager(True, 2)
    decode_manager = _FakeCudaGraphManager(True, 2)
    runner.speculator = SimpleNamespace(
        prefill_cudagraph_manager=prefill_manager,
        decode_cudagraph_manager=decode_manager,
    )

    pools_during_capture: tuple[Any, Any] | None = None

    def _capture_model(*, profile_only: bool = False) -> int:
        nonlocal pools_during_capture
        assert profile_only
        pools_during_capture = (prefill_manager.pool, decode_manager.pool)
        lifecycle: list[str] = []
        prefill_manager.graphs["profile"] = _RecordingGraph(lifecycle, "prefill")
        decode_manager.graphs["profile"] = _RecordingGraph(lifecycle, "decode")
        prefill_manager._graphs_captured = True
        decode_manager._graphs_captured = True
        return 1 << 20

    runner.capture_model = _capture_model
    gpu_cudagraph_utils.profile_cudagraph_memory(runner)

    assert pools_during_capture == (THROWAWAY_POOL, THROWAWAY_POOL)
    assert prefill_manager.pool == GLOBAL_POOL
    assert decode_manager.pool == GLOBAL_POOL
    assert not prefill_manager.graphs
    assert not decode_manager.graphs
    assert not prefill_manager._graphs_captured
    assert not decode_manager._graphs_captured


def test_v2_profiling_teardown_runs_cache_lifecycle_hooks(monkeypatch):
    from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

    events: list[str] = []

    class _Layer:
        def __init__(self) -> None:
            self.kv_cache = object()

        def unbind_kv_cache(self) -> None:
            events.append("layer")
            self.kv_cache = None

    class _ModelState:
        supports_mm_inputs = False

        def reset_kv_cache_state(self) -> None:
            events.append("model-state")

    class _Speculator:
        def reset_attn(self) -> None:
            events.append("speculator")
            DraftModelSpeculator.reset_attn(self)

    class _UBatchRunner:
        def abort_pending_run(self):
            events.append("ubatch")

    layer = _Layer()
    runner = SimpleNamespace(
        kv_caches=[object()],
        attn_groups=[[object()]],
        kv_cache_config=object(),
        cudagraph_manager=object(),
        encoder_cudagraph_manager=None,
        block_tables=object(),
        pcp_manager=object(),
        adaptive_verification=object(),
        ubatch_runner=_UBatchRunner(),
        model_state=_ModelState(),
        speculator=_Speculator(),
        compilation_config=SimpleNamespace(static_forward_context={"layer": layer}),
        cache_config=SimpleNamespace(num_gpu_blocks=1),
        lora_config=None,
        maybe_remove_all_loras=lambda _config: events.append("loras"),
    )
    runner.speculator.pcp_manager = torch.empty(1)
    pcp_ref = ref(runner.speculator.pcp_manager)
    ubatch_ref = ref(runner.ubatch_runner)

    def empty_cache():
        assert pcp_ref() is None
        assert ubatch_ref() is None

    monkeypatch.setattr(gpu_cudagraph_utils.torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(gpu_cudagraph_utils.torch.accelerator, "empty_cache", empty_cache)

    gpu_cudagraph_utils._teardown_profiling_state(runner)

    assert "layer" in events
    assert "model-state" in events
    assert "speculator" in events
    assert "loras" in events
    assert layer.kv_cache is None
    assert runner.kv_caches == []
    assert runner.attn_groups == []
    assert runner.cudagraph_manager is None
    assert not hasattr(runner, "block_tables")
    assert runner.pcp_manager is None
    assert runner.adaptive_verification is None
    assert runner.ubatch_runner is None
    assert not hasattr(runner, "kv_cache_config")
    assert runner.cache_config.num_gpu_blocks is None


def test_cuda_graph_wrappers_reset_executables_without_releasing_resources():
    lifecycle: list[str] = []
    piecewise = object.__new__(gpu_cudagraph_utils.CUDAGraphWrapper)
    piecewise_entry = SimpleNamespace(
        cudagraph=_RecordingGraph(lifecycle, "piecewise"),
        output=object(),
    )
    piecewise.concrete_cudagraph_entries = {"profile": piecewise_entry}

    class _RecordingCapture:
        def reset(self) -> None:
            lifecycle.append("reset-breakable")

    breakable = object.__new__(gpu_cudagraph_utils.BreakableCUDAGraphWrapper)
    breakable_entry = SimpleNamespace(
        capture=_RecordingCapture(),
        resources=[object()],
    )
    breakable.entries = {"profile": breakable_entry}

    piecewise.reset_graphs()
    breakable.reset_graphs()

    assert lifecycle == ["reset-piecewise", "reset-breakable"]
    assert piecewise_entry.cudagraph is None
    assert piecewise_entry.output is not None
    assert piecewise.concrete_cudagraph_entries == {"profile": piecewise_entry}
    assert breakable_entry.capture is None
    assert breakable_entry.resources
    assert breakable.entries == {"profile": breakable_entry}


def test_full_capture_warms_once_per_descriptor_family(monkeypatch):
    manager = _FakeCudaGraphManager(True, 0)
    manager.device = torch.device("cpu")
    manager.ubatch_runner = None
    manager.vllm_config = _create_vllm_config()
    manager._capture_descs = {
        CUDAGraphMode.FULL: [
            BatchExecutionDescriptor(CUDAGraphMode.FULL, n, n)
            for n in (128, 64, 32, 1)
        ]
    }
    manager._capture_stream = lambda _desc: None

    monkeypatch.setattr(gpu_cudagraph_utils.torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(
        gpu_cudagraph_utils.torch.accelerator,
        "get_memory_info",
        lambda: (16 << 30, 16 << 30),
    )
    monkeypatch.setattr(gpu_cudagraph_utils.torch.cuda, "CUDAGraph", MagicMock)
    monkeypatch.setattr(
        gpu_cudagraph_utils.torch.cuda, "graph", lambda *a, **kw: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils, "graph_capture", lambda **_: contextlib.nullcontext()
    )
    monkeypatch.setattr(gpu_cudagraph_utils, "get_offloader", MagicMock)
    monkeypatch.setattr(gpu_cudagraph_utils, "is_global_first_rank", lambda: False)

    calls: list[tuple[int, bool]] = []

    def create_forward_fn(desc, warmup):
        calls.append((desc.num_tokens, warmup))
        return lambda _mode: None

    manager.capture(create_forward_fn)

    warmup_tokens = [tokens for tokens, warmup in calls if warmup]
    capture_tokens = [tokens for tokens, warmup in calls if not warmup]
    assert warmup_tokens == [128]
    assert capture_tokens == [128, 64, 32, 1]
    assert len(manager.graphs) == 4


# ============================================================================
# Dummy KV block assignment & post-capture warmup seams
# ============================================================================


def test_dummy_context_gives_each_group_and_request_its_own_blocks():
    tables = (
        torch.full((3, 8), -1, dtype=torch.int32),
        torch.full((3, 8), -1, dtype=torch.int32),
    )
    block_tables = SimpleNamespace(
        input_block_tables=tables,
        block_sizes=(4, 2),
    )
    input_batch = InputBatch.make_dummy(
        num_reqs=3,
        num_tokens=3,
        input_buffers=InputBuffers(3, 8, torch.device("cpu")),
        max_query_len=1,
    )

    set_dummy_context(
        input_batch,
        block_tables,
        context_len=10,
        num_kv_blocks=64,
        max_model_len=32,
    )

    owners = {}
    for group, table in enumerate(tables):
        num_blocks = 3 if group == 0 else 6
        spans = table[:3, :num_blocks]
        assert torch.all(spans > 0), "the null block is never handed out"
        assert torch.all(table[:3, num_blocks:] == -1)
        for request in range(3):
            row = spans[request]
            assert torch.equal(
                row, row[0] + torch.arange(num_blocks, dtype=row.dtype)
            )
            for kv_block in set(row.tolist()):
                assert owners.setdefault(kv_block, (group, request)) == (group, request)


def test_dummy_blocks_give_each_group_its_own_block_in_a_minimal_pool():
    tables = tuple(torch.full((1, 16), -1, dtype=torch.int32) for _ in range(3))
    block_tables = SimpleNamespace(
        input_block_tables=tables,
        block_sizes=(256, 64, 128),
    )
    assign_dummy_blocks(
        block_tables, tables, num_reqs=1, seq_len=4096, num_kv_blocks=4
    )
    owners = {}
    for group, table in enumerate(tables):
        row = table[0]
        assert torch.all(row > 0)
        kv_blocks = set(row.tolist())
        assert len(kv_blocks) == 1, "a group's request stays inside its one block"
        for kv_block in kv_blocks:
            assert owners.setdefault(kv_block, group) == group
    assert sorted(owners) == [1, 2, 3]


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="warmup synchronizes on the accelerator"
)
def test_post_capture_warmup_skips_non_graph_steps(monkeypatch):
    from vllm.v1.worker.gpu import warmup
    from vllm.v1.worker.gpu.warmup import warmup_kernels

    block_size = 16
    max_model_len = 1024
    num_spec_steps = 3
    group = new_kv_cache_group(
        ["layer"],
        AttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
        ),
    )
    runner = SimpleNamespace(
        num_speculative_steps=num_spec_steps,
        speculative_config=SimpleNamespace(num_speculative_tokens=num_spec_steps),
        speculator=None,
        adaptive_verification=None,
        rejection_sampler=None,
        decode_query_len=num_spec_steps + 1,
        uniform_decode_query_len=num_spec_steps + 1,
        is_pooling_model=False,
        is_encoder_decoder=False,
        is_last_pp_rank=True,
        device=torch.device(current_platform.device_type),
        max_num_reqs=4,
        max_model_len=max_model_len,
        model_config=SimpleNamespace(get_vocab_size=lambda: 64, use_fp64_gumbel=False),
        model_state=SimpleNamespace(max_encoder_len=0),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=2048),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[group], num_blocks=1024, block_pool_ids=[0]
        ),
        vllm_config=SimpleNamespace(
            num_lookahead_tokens=num_spec_steps, is_mm_encoder_only=False
        ),
        kv_block_zeroer=None,
        block_tables=SimpleNamespace(redirect_writes_to_null_block=False),
        kv_connector=SimpleNamespace(set_disabled=lambda disabled: None),
        sink=None,
    )

    zeroer_calls = 0

    def warmup_zeroer(num_blocks: int) -> None:
        nonlocal zeroer_calls
        zeroer_calls += 1

    runner.kv_block_zeroer = SimpleNamespace(warmup=warmup_zeroer)
    gumbel_calls = 0
    dead_row_calls = 0

    def fake_gumbel(*args, **kwargs) -> None:
        nonlocal gumbel_calls
        gumbel_calls += 1

    def fake_dead_row(*args, **kwargs) -> None:
        nonlocal dead_row_calls
        dead_row_calls += 1

    monkeypatch.setattr(warmup, "warmup_processed_gumbel", fake_gumbel, raising=False)
    monkeypatch.setattr(
        warmup, "_warmup_dead_row_kernels", fake_dead_row, raising=False
    )

    held: dict[str, list[int]] = {}
    steps: list[tuple[list[int], int, int]] = []
    grammar_outputs: list[object] = []
    forward_steps = 0

    def execute(scheduled):
        nonlocal forward_steps
        for req_id in scheduled.finished_req_ids:
            del held[req_id]
        for new_req in scheduled.scheduled_new_reqs:
            held[new_req.req_id] = [len(ids) for ids in new_req.block_ids]
            steps.append(
                (
                    list(held[new_req.req_id]),
                    new_req.num_computed_tokens,
                    scheduled.num_scheduled_tokens[new_req.req_id],
                )
            )
        cached = scheduled.scheduled_cached_reqs
        for i, req_id in enumerate(cached.req_ids):
            new_block_ids = cached.new_block_ids[i]
            if new_block_ids is not None:
                held[req_id] = [
                    h + len(ids) for h, ids in zip(held[req_id], new_block_ids)
                ]
            steps.append(
                (
                    list(held[req_id]),
                    cached.num_computed_tokens[i],
                    scheduled.num_scheduled_tokens[req_id],
                )
            )
        if scheduled.total_num_scheduled_tokens:
            forward_steps += 1

    def sample(grammar_output=None):
        grammar_outputs.append(grammar_output)

    warmup_kernels(runner, execute, sample, post_capture=True)

    assert zeroer_calls == 0
    assert gumbel_calls == 0
    assert dead_row_calls == 0
    assert all(g is None for g in grammar_outputs)
    assert forward_steps == 4
    assert not held
    for num_blocks, num_computed, num_scheduled in steps:
        num_tokens = min(num_computed + num_scheduled + num_spec_steps, max_model_len)
        assert num_blocks[0] >= cdiv(num_tokens, block_size)


# ============================================================================
# Worker startup memory breakdown & GC/cache flush seams
# ============================================================================


def test_serving_kv_allocation_collects_temporary_cycles(monkeypatch):
    class _Temporary:
        def __init__(self):
            self.cycle = self

    temporary = _Temporary()
    temporary_ref = ref(temporary)
    del temporary
    events: list[str] = []

    def allocate(*args, **kwargs):
        assert temporary_ref() is None
        assert events == ["sync", "empty_cache"]
        events.append("allocate")

    worker = SimpleNamespace(
        cache_config=SimpleNamespace(),
        vllm_config=object(),
        model_config=SimpleNamespace(enable_return_routed_experts=False),
        model_runner=SimpleNamespace(initialize_kv_cache=allocate),
        _maybe_get_memory_pool_context=lambda **kw: nullcontext(),
    )
    monkeypatch.setattr(gpu_worker, "set_current_vllm_config", lambda _: nullcontext())
    monkeypatch.setattr(
        gpu_worker, "ensure_kv_transfer_initialized", lambda *args: None
    )
    monkeypatch.setattr(
        gpu_worker.torch.accelerator, "synchronize", lambda: events.append("sync")
    )
    monkeypatch.setattr(
        gpu_worker.torch.accelerator,
        "empty_cache",
        lambda: events.append("empty_cache"),
    )

    gpu_worker.Worker.initialize_from_config(
        worker,
        SimpleNamespace(
            num_blocks=32, kv_cache_layout=None, needs_kv_cache_zeroing=False
        ),
    )
    assert events[-1] == "allocate"


def test_v2_kernel_warmup_flushes_allocator_cache(monkeypatch):
    events: list[str] = []
    compilation = SimpleNamespace(
        mode=gpu_worker.CompilationMode.NONE,
        cudagraph_mode=gpu_worker.CUDAGraphMode.FULL_AND_PIECEWISE,
        compilation_time=0.0,
        encoder_compilation_time=0.0,
    )
    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(compilation_config=compilation),
        compilation_config=compilation,
        model_runner=SimpleNamespace(
            lora_config=None,
            maybe_remove_all_loras=lambda config: None,
            capture_model=lambda: events.append("capture_model") or 0,
            eplb=SimpleNamespace(suppress=nullcontext),
        ),
        execute_model=None,
        sample_tokens=None,
        model_config=SimpleNamespace(enforce_eager=False, seed=0),
        cache_config=SimpleNamespace(
            kv_cache_memory_bytes=1, enable_extensible_kv_cache=False
        ),
        observability_config=SimpleNamespace(
            jit_monitor_mode="off", jit_monitor_verbose=False
        ),
        _startup_rendezvous=lambda stage: events.append(f"rendezvous:{stage}"),
        _startup_heartbeat=None,
        _get_cudagraph_capture_context=nullcontext,
    )
    monkeypatch.setattr(
        gpu_worker, "get_pp_group", lambda: SimpleNamespace(is_last_rank=False)
    )
    for name in (
        "set_random_seed",
        "freeze_gc_heap",
        "maybe_attach_gc_debug_callback",
        "enable_gpu_sync_check",
        "set_torch_threads_for_runtime",
    ):
        monkeypatch.setattr(gpu_worker, name, lambda *args: None, raising=False)
    monkeypatch.setattr(
        gpu_worker, "kernel_warmup", lambda *args: events.append("kernel_warmup")
    )
    monkeypatch.setattr(
        gpu_worker,
        "warmup_kernels",
        lambda *args, **kwargs: events.append(
            "warmup_kernels_post" if kwargs.get("post_capture") else "warmup_kernels"
        ),
    )
    monkeypatch.setattr(
        gpu_worker.torch.accelerator,
        "synchronize",
        lambda: events.append("synchronize"),
    )
    monkeypatch.setattr(
        gpu_worker.torch.accelerator,
        "empty_cache",
        lambda: events.append("empty_cache"),
    )
    monkeypatch.setattr("vllm.utils.jit_monitor.activate", lambda **kwargs: None)

    gpu_worker.Worker._compile_or_warm_up_model(worker)

    assert "warmup_kernels" in events
    assert "capture_model" in events
    assert "warmup_kernels_post" in events
    assert events.count("synchronize") >= 2
    assert events.count("empty_cache") >= 2


def test_compile_or_warm_up_logs_startup_memory_breakdown(monkeypatch):
    compilation = SimpleNamespace(
        mode=gpu_worker.CompilationMode.NONE,
        cudagraph_mode=gpu_worker.CUDAGraphMode.NONE,
        compilation_time=0.0,
        encoder_compilation_time=0.0,
    )
    worker = SimpleNamespace(
        rank=2,
        device="cuda:0",
        vllm_config=SimpleNamespace(compilation_config=compilation),
        compilation_config=compilation,
        model_runner=SimpleNamespace(
            lora_config=None,
            maybe_remove_all_loras=lambda config: None,
            capture_model=lambda: 2 * GiB_bytes,
            model_memory_usage=31 * GiB_bytes,
            eplb=SimpleNamespace(suppress=nullcontext),
        ),
        execute_model=None,
        sample_tokens=None,
        model_config=SimpleNamespace(enforce_eager=False, seed=0),
        cache_config=SimpleNamespace(
            kv_cache_memory_bytes=20 * GiB_bytes, enable_extensible_kv_cache=False
        ),
        available_kv_cache_memory_bytes=20 * GiB_bytes,
        peak_activation_memory=3 * GiB_bytes,
        observability_config=SimpleNamespace(
            jit_monitor_mode="off", jit_monitor_verbose=False
        ),
        _roce_failure=lambda: None,
        _startup_rendezvous=lambda stage: None,
        _startup_heartbeat=None,
        _get_cudagraph_capture_context=nullcontext,
    )
    worker._compile_or_warm_up_model = lambda: (
        gpu_worker.Worker._compile_or_warm_up_model(worker)
    )
    monkeypatch.setattr(
        gpu_worker, "get_pp_group", lambda: SimpleNamespace(is_last_rank=False)
    )
    for name in (
        "kernel_warmup",
        "warmup_kernels",
        "set_random_seed",
        "freeze_gc_heap",
        "maybe_attach_gc_debug_callback",
        "enable_gpu_sync_check",
        "set_torch_threads_for_runtime",
    ):
        monkeypatch.setattr(gpu_worker, name, lambda *args, **kw: None, raising=False)
    monkeypatch.setattr("vllm.utils.jit_monitor.activate", lambda **kwargs: None)

    ws_tensor = torch.empty((256 * 1024 * 1024,), dtype=torch.uint8)
    monkeypatch.setattr(
        workspace,
        "_manager",
        SimpleNamespace(
            _current_workspaces=[ws_tensor],
            _moe_output_bytes=128 * 1024 * 1024,
        ),
    )
    monkeypatch.setattr(
        spark_worker_mixin,
        "MemorySnapshot",
        lambda device=None: SimpleNamespace(
            torch_allocated=53 * GiB_bytes,
            torch_memory=54 * GiB_bytes,
            non_torch_memory=4 * GiB_bytes,
            free_memory=6 * GiB_bytes,
        ),
    )

    logged_messages: list[str] = []
    monkeypatch.setattr(
        spark_worker_mixin.logger,
        "info",
        lambda msg, *args: logged_messages.append(msg % args if args else str(msg)),
    )

    gpu_worker.Worker.compile_or_warm_up_model(worker)

    expected_workspace = (256 + 128) * 1024 * 1024
    expected_other = (
        53 * GiB_bytes - 31 * GiB_bytes - 20 * GiB_bytes - expected_workspace
    )
    assert worker.startup_memory_breakdown == {
        "weights_bytes": 31 * GiB_bytes,
        "kv_cache_bytes": 20 * GiB_bytes,
        "workspace_bytes": expected_workspace,
        "other_torch_allocated_bytes": expected_other,
        "torch_allocated_bytes": 53 * GiB_bytes,
        "torch_reserved_bytes": 54 * GiB_bytes,
        "torch_allocator_slack_bytes": 1 * GiB_bytes,
        "peak_activation_bytes": 3 * GiB_bytes,
        "cudagraph_bytes": 2 * GiB_bytes,
        "non_torch_cuda_bytes": 4 * GiB_bytes,
        "free_memory_bytes": 6 * GiB_bytes,
    }
    breakdown_logs = [m for m in logged_messages if m.startswith("[memory_breakdown]")]
    assert len(breakdown_logs) == 1
    assert "rank=2" in breakdown_logs[0]
    assert "weights=31.0 GiB" in breakdown_logs[0]
    assert "kv_cache=20.0 GiB" in breakdown_logs[0]
    assert "workspace=0.38 GiB" in breakdown_logs[0]
    assert "cudagraph=2.0 GiB" in breakdown_logs[0]


# ============================================================================
# Workspace lanes, preallocated views, CUDAGraph capture resources, & DS4.1 scratch
# ============================================================================


def test_preallocated_workspace_view_restores_context() -> None:
    outer = torch.empty(512, dtype=torch.uint8)
    inner = torch.empty(256, dtype=torch.uint8)

    assert workspace.current_preallocated_workspace() is None
    with workspace.use_preallocated_workspace(outer):
        assert workspace.current_preallocated_workspace() is outer
        with workspace.use_preallocated_workspace(inner):
            assert workspace.current_preallocated_workspace() is inner
        assert workspace.current_preallocated_workspace() is outer
    assert workspace.current_preallocated_workspace() is None


def test_workspace_reservation_covers_every_execution_slot(monkeypatch) -> None:
    active_ubatch = [0]
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: active_ubatch[0])
    manager = workspace.WorkspaceManager(
        torch.device("cpu"), num_ubatches=2, num_lanes=2
    )

    manager.reserve_all(((257,), torch.uint8), ((1,), torch.float32))

    assert [
        buffer.numel() if buffer is not None else 0
        for buffer in manager._current_workspaces
    ] == [768, 768, 768, 768]
    for ubatch_id in range(2):
        active_ubatch[0] = ubatch_id
        for lane in range(2):
            workspace_id = ubatch_id * 2 + lane
            with workspace.use_workspace_lane(lane):
                (view,) = manager.get_simultaneous(((8,), torch.uint8))
            reserved = manager._current_workspaces[workspace_id]
            assert reserved is not None
            assert view.data_ptr() == reserved.data_ptr()

    manager.lock()
    with pytest.raises(AssertionError, match="Workspace is locked"):
        manager.reserve_all(((1024,), torch.uint8))


def test_workspace_reservation_preserves_independent_lane_capacities(monkeypatch):
    active_ubatch = [0]
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: active_ubatch[0])
    manager = workspace.WorkspaceManager(
        torch.device("cpu"), num_ubatches=2, num_lanes=2
    )
    manager.get_simultaneous(((1024,), torch.uint8))
    active_ubatch[0] = 1
    with workspace.use_workspace_lane(1):
        manager.get_simultaneous(((256,), torch.uint8))
    manager.reserve_by_lane()
    assert [buffer.numel() for buffer in manager._current_workspaces] == [
        1024,
        256,
        1024,
        256,
    ]
    pointers = [buffer.data_ptr() for buffer in manager._current_workspaces]
    assert len(set(pointers)) == 4
    manager.lock()
    manager.reserve_by_lane()
    with workspace.use_workspace_lane(1):
        manager.get_simultaneous(((256,), torch.uint8))
        with pytest.raises(AssertionError, match="Workspace is locked"):
            manager.get_simultaneous(((512,), torch.uint8))
    assert pointers == [buffer.data_ptr() for buffer in manager._current_workspaces]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_lane_reservation_replays_graphs_with_independent_changed_inputs(monkeypatch):
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: 0)
    manager = workspace.WorkspaceManager(torch.device("cuda"), num_lanes=2)
    manager.get_simultaneous(((1024,), torch.float32))
    with workspace.use_workspace_lane(1):
        manager.get_simultaneous(((64,), torch.float32))
    manager.reserve_by_lane()
    manager.lock()
    assert [buffer.numel() for buffer in manager._current_workspaces] == [4096, 256]
    source = torch.ones(64, device="cuda")
    output = torch.empty_like(source)

    def run():
        (target,) = manager.get_simultaneous(((1024,), torch.float32))
        target[:64].copy_(source)
        with workspace.use_workspace_lane(1):
            (draft,) = manager.get_simultaneous(((64,), torch.float32))
            torch.mul(source, 3, out=draft)
        torch.add(target[:64], draft, out=output)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    pointers = [buffer.data_ptr() for buffer in manager._current_workspaces]
    for _ in range(3):
        source.normal_()
        graph.replay()
        torch.testing.assert_close(output, source + source * 3, rtol=0, atol=0)
    assert pointers == [buffer.data_ptr() for buffer in manager._current_workspaces]


def test_profile_reserves_model_lanes_without_replicating_target_capacity(
    monkeypatch,
) -> None:
    active_ubatch = [0]
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: active_ubatch[0])
    manager = workspace.WorkspaceManager(
        torch.device("cpu"), num_ubatches=2, num_lanes=2
    )
    monkeypatch.setattr(workspace, "_manager", manager)
    calls: list[tuple[int, int]] = []

    class ScratchOwner(torch.nn.Module):
        def __init__(self, size):
            super().__init__()
            self.size = size

        def reserve_profile_scratch(self):
            calls.append((self.size, workspace._workspace_lane.get()))
            manager.get_simultaneous(((self.size,), torch.uint8))

    target = ScratchOwner(4096)
    draft = ScratchOwner(512)
    shared = ScratchOwner(256)
    target.add_module("shared", shared)
    draft.add_module("shared", shared)
    runner = SimpleNamespace(
        get_model=lambda: target,
        get_draft_model=lambda: draft,
        _draft_workspace_lane=1,
        max_num_tokens=4096,
        compilation_config=SimpleNamespace(
            static_forward_context={
                "target": target,
                "alias": target,
                "draft": draft,
                "shared": shared,
            }
        ),
    )
    GPUModelRunner._reserve_profile_scratch(runner)

    assert calls == [(4096, 0), (512, 1), (256, 0), (256, 1)]
    buffers = [buffer for buffer in manager._current_workspaces if buffer is not None]
    assert [buffer.numel() for buffer in buffers] == [4096, 512, 4096, 512]
    pointers = [buffer.data_ptr() for buffer in buffers]
    assert len(set(pointers)) == 4
    manager.lock()
    manager.reserve_by_lane()
    for ubatch in range(2):
        active_ubatch[0] = ubatch
        for lane, size in enumerate((4096, 512)):
            with workspace.use_workspace_lane(lane):
                (view,) = manager.get_simultaneous(((size,), torch.uint8))
            assert view.data_ptr() == pointers[ubatch * 2 + lane]


def test_lane_reservation_rejects_unreserved_microbatch_when_locked(monkeypatch):
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: 0)
    manager = workspace.WorkspaceManager(
        torch.device("cpu"), num_ubatches=2, num_lanes=2
    )
    manager.get_simultaneous(((256,), torch.uint8))
    manager.lock()
    with pytest.raises(AssertionError, match="reserve_by_lane"):
        manager.reserve_by_lane()


def test_cuda_graph_capture_resources_are_scoped_to_collector() -> None:
    outside = object()
    first = object()
    nested = object()
    second = object()

    assert not workspace.retain_cuda_graph_capture_resource(outside)
    with workspace.collect_cuda_graph_capture_resources() as resources:
        assert workspace.retain_cuda_graph_capture_resource(first)
        with workspace.collect_cuda_graph_capture_resources() as nested_resources:
            assert workspace.retain_cuda_graph_capture_resource(nested)
        assert workspace.retain_cuda_graph_capture_resource(second)

    assert resources == [first, second]
    assert nested_resources == [nested]
    assert not workspace.retain_cuda_graph_capture_resource(outside)


def test_suspended_graph_resources_restore_collector_after_failure() -> None:
    owner = object()
    with workspace.collect_cuda_graph_capture_resources() as resources:
        with (
            pytest.raises(ValueError),
            workspace.suspend_cuda_graph_capture_resources(),
        ):
            assert not workspace.retain_cuda_graph_capture_resource(object())
            raise ValueError("eager operation failed")
        assert workspace.retain_cuda_graph_capture_resource(owner)
    assert resources == [owner]


def test_v41_tilelang_attention_reserves_scratch_in_its_model_lane(monkeypatch):
    pytest.importorskip("tilelang")
    from spark_ds41.tilelang import attention as tl_attention

    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: 0)
    manager = workspace.WorkspaceManager(
        torch.device("cpu"), num_ubatches=1, num_lanes=2
    )
    monkeypatch.setattr(workspace, "_manager", manager)
    monkeypatch.setattr(tl_attention, "current_workspace_manager", lambda: manager)

    class IndexPlan:
        def __init__(self, width):
            self.width = width

        def scratch_specs(self, rows):
            return (((rows, self.width), torch.bfloat16),)

    mla = SimpleNamespace(
        decode_max_rows=64, scratch_specs=lambda rows: (((rows, 4), torch.uint8),)
    )
    monkeypatch.setattr(tl_attention, "_mla_plan", lambda *args: mla)
    monkeypatch.setattr(tl_attention, "_index_plan", IndexPlan)

    def layer(index_width, metadata_rows):
        module = tl_attention.DeepseekV41TileLangAttention.__new__(
            tl_attention.DeepseekV41TileLangAttention
        )
        torch.nn.Module.__init__(module)
        module.capacity = 1024
        index = {"prefill": (index_width,)} if index_width else {}
        module._plan_args = lambda: ((), index, {"prefill": 256})
        module._attention_workspace_specs = {
            "extend": (((metadata_rows, 4), torch.int32),)
        }
        module.compressor = SimpleNamespace() if index_width else None
        module.indexer = (
            SimpleNamespace(wk=None, wq_b=None, weights_proj=None)
            if index_width
            else None
        )
        module._build_tilelang_plans()
        return module

    target = layer(4096, 512)
    draft = layer(0, 128)
    assert all(slot is None for slot in manager._current_workspaces)
    runner = SimpleNamespace(
        get_model=lambda: target,
        get_draft_model=lambda: draft,
        _draft_workspace_lane=1,
        max_num_tokens=4096,
        compilation_config=SimpleNamespace(
            static_forward_context={"layers.20.attn": target, "layers.40.attn": draft}
        ),
    )
    GPUModelRunner._reserve_profile_scratch(runner)

    sizes = [manager._workspace_size_bytes(s) for s in manager._current_workspaces]
    assert sizes == [256 * 4096 * 2, 128 * 4 * 4 + 256]


def test_make_dummy_preserves_profile_num_reqs_with_padded_buffers():
    """InputBatch.make_dummy keeps actual num_reqs while padding graph buffers."""
    buffers = InputBuffers(
        max_num_reqs=16,
        max_num_tokens=96,
        device=torch.device("cpu"),
    )
    batch = InputBatch.make_dummy(
        num_reqs=4,
        num_tokens=24,
        input_buffers=buffers,
        max_query_len=6,
        num_reqs_after_padding=16,
    )
    assert batch.num_reqs == 4
    assert batch.num_reqs_after_padding == 16
    assert batch.num_tokens == 24
    assert batch.logits_indices.shape == (4,)
    assert batch.logits_indices.dtype == torch.int64
    assert batch.logits_indices.tolist() == [5, 11, 17, 23]
    assert batch.seq_lens.shape == (16,)
    assert batch.seq_lens[:4].tolist() == [6, 6, 6, 6]
    assert batch.seq_lens[4:].tolist() == [0] * 12
    assert batch.query_start_loc.shape == (17,)
    assert batch.query_start_loc[:5].tolist() == [0, 6, 12, 18, 24]
    assert batch.query_start_loc[5:].tolist() == [24] * 12
    assert batch.seq_lens_cpu_upper_bound.shape == (16,)
    assert batch.seq_lens_cpu_upper_bound[:4].tolist() == [6, 6, 6, 6]
    assert batch.seq_lens_cpu_upper_bound[4:].tolist() == [0] * 12


def test_breakable_slot_cache_completes_direct_roce_during_capture(monkeypatch):
    """During BreakableCUDAGraphCapture, _run_breakable_slot_cache runs Stage A for real
    while Stage B (mhc.project_streams_roce) is only recorded; it must materialize and
    close its own direct_roce send 1-to-1 during capture (and leave it open for Stage B
    during live graph replay), so post-capture collectives need no Speculator drain."""
    from spark_ds41.spec_decode import dflash
    from spark_ds41.tilelang import moe_experts, roce_direct

    state = {"in_flight": 0, "prepared": 0, "materialized": 0}
    handle = SimpleNamespace(part_tiles=0)
    comm = SimpleNamespace()

    class SlotCache:
        def run(self, plan, x_mxfp8, *args, **kwargs):
            if kwargs.get("direct_roce") is not None:
                state["in_flight"] += 1

    class FakePending:
        @classmethod
        def staged(cls, *, handle, rows, hidden, device, comm=None, **kwargs):
            assert rows == 3 and hidden == 16
            return cls()

        def materialize(self, out=None):
            assert state["in_flight"] == 1
            state["in_flight"] -= 1
            state["materialized"] += 1
            return torch.zeros((3, 16), dtype=torch.bfloat16, device="cuda" if torch.cuda.is_available() else "cpu")

    monkeypatch.setattr(
        roce_direct,
        "prepare_direct_roce",
        lambda rows, hidden: (state.__setitem__("prepared", state["prepared"] + 1) or (comm, handle)),
    )
    monkeypatch.setattr(roce_direct, "DirectRocePending", FakePending)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows_t = torch.zeros((3, 16), dtype=torch.bfloat16, device=dev)
    vals = torch.zeros((3, 16), dtype=torch.uint8, device=dev)
    scales = torch.zeros((3, 1), dtype=torch.uint8, device=dev)
    topk_ids = torch.zeros((3, 2), dtype=torch.int32, device=dev)
    topk_w = torch.ones((3, 2), dtype=torch.float32, device=dev)
    out = torch.zeros((3, 16), dtype=torch.bfloat16, device=dev)
    ws = torch.zeros(64, dtype=torch.uint8, device=dev)
    la_h = torch.zeros((3, 16), dtype=torch.bfloat16, device=dev)
    slot_cache = SlotCache()
    plan = SimpleNamespace()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        cap_stream = torch.cuda.Stream()
        cap = moe_experts.BreakableCUDAGraphCapture()
        with torch.cuda.stream(cap_stream), cap:
            out.zero_()
            moe_experts._run_breakable_slot_cache(
                slot_cache,
                plan,
                (rows_t, vals, scales),
                topk_ids,
                topk_w,
                out,
                ws,
                None,
                None,
                None,
                la_h,
                0,
                0,
                handle,
            )
            out.add_(1)
        torch.cuda.synchronize()
        assert cap.num_graphs == 2
        assert state == {"in_flight": 0, "prepared": 1, "materialized": 1}

        # Live replay of the captured breakable graph must NOT materialize inside the break;
        # the recorded post-break consumer (mhc.project_streams_roce) consumes it at replay.
        cap.replay()
        torch.cuda.synchronize()
        assert state == {"in_flight": 1, "prepared": 1, "materialized": 1}
        state["in_flight"] = 0
    else:
        raw_fn = getattr(moe_experts._run_breakable_slot_cache, "__wrapped__")
        monkeypatch.setattr(
            moe_experts.BreakableCUDAGraphCapture,
            "is_active",
            classmethod(lambda cls: True),
        )
        raw_fn(
            slot_cache, plan, (rows_t, vals, scales), topk_ids, topk_w, out, ws,
            None, None, None, la_h, 0, 0, handle,
        )
        assert state == {"in_flight": 0, "prepared": 1, "materialized": 1}
        monkeypatch.setattr(
            moe_experts.BreakableCUDAGraphCapture,
            "is_active",
            classmethod(lambda cls: False),
        )
        raw_fn(
            slot_cache, plan, (rows_t, vals, scales), topk_ids, topk_w, out, ws,
            None, None, None, la_h, 0, 0, handle,
        )
        assert state == {"in_flight": 1, "prepared": 1, "materialized": 1}
        state["in_flight"] = 0

    # With in_flight == 0 after target capture, DFlashSpeculator.capture()'s
    # cache_mask_embed receives the peer's real contribution without any drain.
    made = []
    speculator = dflash.DFlashSpeculator.__new__(dflash.DFlashSpeculator)
    speculator.device = torch.device("cpu")
    speculator.sample_indices = torch.ones(2, dtype=torch.int64)
    speculator.sample_pos = torch.ones(2, dtype=torch.int64)
    speculator.sample_idx_mapping = torch.ones(2, dtype=torch.int64)
    speculator.model = SimpleNamespace(
        cache_mask_embed=lambda tid: made.append(
            (tid, torch.zeros(4) + (0.0 if state["in_flight"] else 3.0))
        )
    )
    speculator.parallel_drafting_token_id = 7
    speculator.query_cudagraph_manager = SimpleNamespace(needs_capture=lambda: False)
    speculator.capture()
    assert [t for t, _ in made] == [7]
    assert made[0][1].tolist() == [3.0] * 4


def test_dspark_can_replay_truncated_graph_policy():
    """Greedy DSpark without logit-reading estimator retains FULL graph replay when K < max."""
    from spark_ds41.spec_decode.dflash import DFlashSpeculator
    from spark_ds41.spec_decode.dspark import DSparkSpeculator

    dflash = DFlashSpeculator.__new__(DFlashSpeculator)
    assert dflash._can_replay_truncated_graph() is False

    dspark = DSparkSpeculator.__new__(DSparkSpeculator)
    dspark.draft_logits = None
    dspark.acceptance_estimator = object()
    dspark.use_confidence_head = True
    assert dspark._can_replay_truncated_graph() is True

    dspark.draft_logits = torch.empty((1, 5, 16))
    assert dspark._can_replay_truncated_graph() is False

    dspark.draft_logits = None
    dspark.use_confidence_head = False
    assert dspark._can_replay_truncated_graph() is False


def test_post_prefill_cache_flush_only_in_sample_tokens_not_last_pp_execute_model():
    """Last-PP execute_model must not call reclaim_uma_memory ahead of layer_progress.reply()."""
    import inspect

    exec_src = inspect.getsource(GPUModelRunner.execute_model)
    samp_fn = getattr(
        GPUModelRunner.sample_tokens, "__wrapped__", GPUModelRunner.sample_tokens
    )
    samp_src = inspect.getsource(samp_fn)

    # Flush trigger must guard on eager NONE mode + large prefill or encoder inputs.
    assert "batch_desc.cg_mode == CUDAGraphMode.NONE" in exec_src
    assert "self._spark_post_prefill_flush_due(" in exec_src
    # Last-PP flush lives at the end of sample_tokens(), not between PP return and layer_progress.reply().
    assert "reclaim_uma_memory" in samp_src
    after_pp = exec_src.split("return relayed", 1)[1]
    assert "reclaim_uma_memory" not in after_pp


def test_post_prefill_flush_waits_for_the_last_chunk_of_a_large_prefill(monkeypatch):
    import spark_ds41.worker.mem_utils as mem_utils

    runner = GPUModelRunner.__new__(GPUModelRunner)

    def step(computed, scheduled, prompt, req_id="req-long"):
        state = SimpleNamespace(
            req_ids=[req_id],
            num_computed_prefill_tokens_np=np.array([computed]),
            num_scheduled_tokens=np.array([scheduled], dtype=np.int32),
            prefill_len_np=np.array([prompt]),
        )
        return runner._spark_post_prefill_flush_due(state, scheduled, 192)

    prompt, chunk = 131072, 18432
    due = []
    for idx, c in enumerate(range(0, prompt, chunk)):
        due.append(step(c, min(chunk, prompt - c), prompt, req_id="req-131k"))
        if idx == 2:
            # An interleaved 500-token short arrival under prefill_yield="short"
            # while req-131k is paused between chunks must NOT flush mid-prefill.
            assert step(0, 500, 500, req_id="req-short-probe") is False
    assert due == [False] * 7 + [True]  # the last chunk is only 2,048 tokens
    assert step(0, 2048, 2048, req_id="req-turn") is False  # peak was reset
    assert step(0, 8192, 8192, req_id="req-8k") is True

    # Aborted chunked prefill beside an active decode request arms pending flush
    # for the next FULL decode step and resets peak so later short turns stay fast.
    runner.req_states = SimpleNamespace(
        req_id_to_index={"req-abort": 0, "req-decode": 1}
    )
    runner._pending_post_prefill_cache_flush = False
    assert step(0, chunk, prompt, req_id="req-abort") is False
    runner._spark_clear_paused_prefill({"req-abort"})
    assert runner._pending_post_prefill_cache_flush is True
    assert runner._prefill_peak_tokens == 0
    assert step(0, 1024, 1024, req_id="req-after-abort") is False

    # Aborted chunked prefill with no remaining active requests reclaims UMA
    # memory immediately rather than leaving blocks cached on an idle server.
    reclaimed = []
    monkeypatch.setattr(
        mem_utils,
        "reclaim_uma_memory",
        lambda dev, synchronize=False: reclaimed.append((dev, synchronize)),
    )
    runner.device = torch.device("cpu")
    runner.req_states = SimpleNamespace(req_id_to_index={"req-idle-abort": 0})
    runner._pending_post_prefill_cache_flush = False
    assert step(0, chunk, prompt, req_id="req-idle-abort") is False
    runner._spark_clear_paused_prefill({"req-idle-abort"})
    assert runner._pending_post_prefill_cache_flush is False
    assert runner._prefill_peak_tokens == 0
    assert reclaimed == [(torch.device("cpu"), False)]


def test_set_dummy_context_with_padded_num_reqs():
    """set_dummy_context updates only real requests when num_reqs_after_padding > num_reqs."""
    from vllm.v1.worker.gpu.input_batch import set_dummy_context

    buffers = InputBuffers(
        max_num_reqs=16,
        max_num_tokens=96,
        device=torch.device("cpu"),
    )
    batch = InputBatch.make_dummy(
        num_reqs=4,
        num_tokens=24,
        input_buffers=buffers,
        max_query_len=6,
        num_reqs_after_padding=16,
    )
    block_tables = SimpleNamespace(block_sizes=[256])
    bt = torch.zeros((16, 64), dtype=torch.int32)
    set_dummy_context(
        batch,
        context_len=4096,
        max_model_len=1048576,
        block_tables=block_tables,
        num_kv_blocks=1024,
        input_block_tables=[bt],
    )
    assert batch.seq_lens[:4].tolist() == [4102, 4102, 4102, 4102]
    assert batch.seq_lens[4:].tolist() == [0] * 12
    assert batch.seq_lens_cpu_upper_bound[:4].tolist() == [4102, 4102, 4102, 4102]
    assert batch.seq_lens_cpu_upper_bound[4:].tolist() == [0] * 12
    assert batch.positions[:6].tolist() == [4096, 4097, 4098, 4099, 4100, 4101]
    assert batch.positions[18:24].tolist() == [4096, 4097, 4098, 4099, 4100, 4101]


def test_aux_stream_uses_high_priority(monkeypatch):
    """aux_stream() creates a high-priority CUDA stream matching 1126."""
    from vllm.utils import torch_utils

    created: list[dict] = []

    class FakeStream:
        @staticmethod
        def priority_range():
            return (0, -1)

        def __init__(self, **kwargs):
            created.append(kwargs)

    monkeypatch.setattr(torch_utils, "_aux_stream", None)
    monkeypatch.setattr(torch.cuda, "Stream", FakeStream)
    stream = torch_utils.aux_stream()
    assert isinstance(stream, FakeStream)
    assert created == [{"priority": -1}]
