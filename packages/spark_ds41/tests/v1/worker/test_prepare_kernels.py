# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Where the GPU worker registers a step's JIT kernels while preparing.

A step's Triton kernels specialize on the KV cache groups' block tables, whose
packing reads the KV cache layout the engine core sets before memory profiling.
The worker asks the runner for them in ``_prepare_kernels`` (inside memory
profiling, so after the layout is set), while the registry collects, and only
then compiles the registry.
"""

import contextlib
from types import SimpleNamespace

import vllm.v1.worker.gpu_worker as gpu_worker_module
from vllm.v1.worker.gpu_worker import Worker


class _Registry:
    def __init__(self, trace: list[str]) -> None:
        self._trace = trace

    @contextlib.contextmanager
    def activate(self):
        self._trace.append("collect")
        yield
        self._trace.append("collected")

    def warmup(self) -> None:
        self._trace.append("compile")


def _worker(monkeypatch, runner) -> Worker:
    worker = Worker.__new__(Worker)  # no GPU, no init: only preparation is used
    worker.model_runner = runner
    worker.vllm_config = None
    worker._startup_heartbeat = None
    worker.observability_config = SimpleNamespace(
        jit_monitor_mode="warn", jit_monitor_verbose=False
    )
    monkeypatch.setattr(
        gpu_worker_module, "set_current_vllm_config", lambda _: contextlib.nullcontext()
    )
    return worker


def _record_preparation(monkeypatch, trace: list[str], registry, calls: int = 0):
    """The TileLang preparation steps, recorded; ``calls`` declared calls."""
    from spark_ds41.tilelang import prepare
    from vllm.utils import jit_monitor

    def declare_modules(model, draft):
        trace.append("declare")

    def prepare_declared(active):
        assert active is registry
        trace.append("prepare")
        return calls

    record = lambda name: lambda *args, **kwargs: trace.append(name)  # noqa: E731
    monkeypatch.setattr(prepare, "declare_modules", declare_modules)
    monkeypatch.setattr(prepare, "prepare_declared", prepare_declared)
    monkeypatch.setattr(prepare, "warm_declared", record("warm"))
    monkeypatch.setattr(prepare, "release_host_memory", record("release"))
    monkeypatch.setattr(prepare, "freeze", record("freeze"))
    monkeypatch.setattr(prepare, "bind_declared", record("bind"))
    monkeypatch.setattr(
        prepare,
        "purge_compile_state",
        lambda *args, **kwargs: (trace.append("purge"), 0)[1],
    )
    monkeypatch.setattr(jit_monitor, "activate", record("monitor"))


def test_step_kernels_register_while_collecting_before_the_registry_compiles(
    monkeypatch,
):
    trace: list[str] = []
    registry = _Registry(trace)
    runner = SimpleNamespace(
        jit_warmup_registry=registry,
        model=object(),
        declare_step_kernels=lambda: trace.append("step kernels"),
    )
    _record_preparation(monkeypatch, trace, registry)
    _worker(monkeypatch, runner)._prepare_kernels()
    assert trace == [
        "collect", "declare", "collected", "prepare", "warm",
        "collect", "step kernels", "collected", "compile",
    ]  # fmt: skip


def test_a_runner_without_step_kernels_still_compiles_its_registry(monkeypatch):
    trace: list[str] = []
    registry = _Registry(trace)
    runner = SimpleNamespace(jit_warmup_registry=registry, model=object())
    _record_preparation(monkeypatch, trace, registry)
    _worker(monkeypatch, runner)._prepare_kernels()
    assert trace == ["collect", "declare", "collected", "prepare", "warm", "compile"]


def test_tilelang_kernels_compile_and_freeze_before_binding(monkeypatch):
    """Declare from the loaded model, compile, warm, add the step's kernels, compile
    the registry, return the compile heap, freeze, bind, and only then watch for
    compiles."""
    from spark_ds41.tilelang import prepare

    trace: list[str] = []
    registry = _Registry(trace)
    target, drafter = object(), object()
    _record_preparation(monkeypatch, trace, registry, calls=3)

    def declare_modules(model, draft):
        assert (model, draft) == (target, drafter)
        trace.append("declare")

    monkeypatch.setattr(prepare, "declare_modules", declare_modules)
    runner = SimpleNamespace(
        jit_warmup_registry=registry,
        model=target,
        speculator=SimpleNamespace(model=drafter),
        declare_step_kernels=lambda: trace.append("step kernels"),
    )
    _worker(monkeypatch, runner)._prepare_kernels()
    assert trace == [
        "collect", "declare", "collected", "prepare", "release", "warm", "release",
        "collect", "step kernels", "collected", "compile",
        "release", "freeze", "bind", "purge", "monitor",
    ]  # fmt: skip


def test_adaptive_verification_kernels_are_declared_before_the_manager_exists(
    monkeypatch,
):
    """Preparation runs inside memory profiling, before ``initialize_kv_cache``
    builds the adaptive verification manager: the speculator's flag, not the
    manager, decides that its kernels (the draft budget among them) are declared."""
    import torch

    import spark_ds41.runner.mixin as runner_module
    import vllm.v1.core.kv_cache_planning as kv_cache_planning
    import vllm.v1.worker.gpu.model_runner as gpu_runner_module
    from spark_ds41.sampling import tilelang_inputs

    declared: list = []
    monkeypatch.setattr(kv_cache_planning, "get_global_kv_cache_groups", lambda *_: [])
    for name in (
        "add_kv_sharing_layers_to_kv_cache_groups",
        "get_shared_kv_cache_layers",
        "select_kernel_block_sizes",
        "declare_input_batch_kernels",
    ):
        monkeypatch.setattr(runner_module, name, lambda *_, **__: None)
    monkeypatch.setattr(runner_module.envs, "VLLM_MOE_SKIP_PADDING", False)
    monkeypatch.setattr(tilelang_inputs, "declare", declared.append)
    monkeypatch.setattr(tilelang_inputs, "_call", lambda factory, *key: (factory, key))
    for steps, expected_widths in ((5, (5,)), (7, (5, 7))):
        declared.clear()
        runner = SimpleNamespace(
            vllm_config=SimpleNamespace(use_request_boundary_checkpoints=False),
            get_kv_cache_layer_configs=dict,
            _register_kv_cache_warmups=lambda *_: None,
            speculator=SimpleNamespace(enable_adaptive_verification=True),
            speculative_config=SimpleNamespace(enable_adaptive_verification=True),
            adaptive_verification=None,
            copy_drafter=None,
            batch_sharder=None,
            num_draft_steps=steps,
            num_speculative_steps=steps,
            draft_tokens_handler=SimpleNamespace(track_consumed_drafts=False),
            req_states=SimpleNamespace(
                next_prefill_tokens=torch.zeros(4, dtype=torch.int32),
                draft_tokens=torch.zeros(16, steps, dtype=torch.int32),
                register_warmups=lambda: None,
            ),
            model_state=SimpleNamespace(num_new_sampled_tokens_per_step=1),
            is_pooling_model=True,  # ends before the sampler's kernels
        )
        gpu_runner_module.GPUModelRunner.declare_step_kernels(runner)
        calls = [call for calls in declared for call in calls()]
        for w in expected_widths:
            assert (tilelang_inputs.assign_draft_budget_kernel, (w, "int64")) in calls
        assert (tilelang_inputs.fill_rows_kernel, ("int64", "float32")) in calls


def test_sink_declares_ranks_for_dense_alternate_rows(monkeypatch):
    """The sink ranks its alternates in dense copies of their rows: at TP3 the
    logits' padded row stride (129408) is not the vocabulary (129280), so the
    dense stride needs its own declaration."""
    import torch

    from spark_ds41.sampling import tilelang_logprob, tilelang_sampling
    from spark_ds41.sampling.gpu_sink import SinkSampler

    declared: list = []
    monkeypatch.setattr(tilelang_sampling, "declare", lambda calls: None)
    monkeypatch.setattr(
        tilelang_logprob,
        "register_ranks",
        lambda logits, vocab_size: declared.append((list(logits), vocab_size)),
    )
    vocab, padded = 129280, 129408
    SinkSampler.register_warmups(
        SimpleNamespace(num_alternates=4),
        logits=((torch.bfloat16, padded),),
        processed_logits_strides=(vocab, padded),
        sampled_widths=(1, 6),
        bin_counts_stride=vocab,
        vocab_size=vocab,
    )
    assert declared == [([(torch.bfloat16, vocab), (torch.float32, vocab)], vocab)]


def test_dead_row_caps_are_declared_before_the_manager_exists(monkeypatch):
    """Verification caps its counts at the dead-row cut inside the resampled-token
    insertion; whether a step can have dead rows comes from the speculator's flag
    and the environment, so the capped insertion is declared during preparation,
    before ``initialize_kv_cache`` builds the adaptive verification manager."""
    import torch

    import spark_ds41.runner.mixin as runner_module
    import vllm.v1.core.kv_cache_planning as kv_cache_planning
    import vllm.v1.worker.gpu.model_runner as gpu_runner_module
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )
    from spark_ds41.sampling import tilelang_inputs
    from spark_ds41.sampling.sampler import Sampler
    from spark_ds41.sampling.rejection_sampler import RejectionSampler

    monkeypatch.setattr(kv_cache_planning, "get_global_kv_cache_groups", lambda *_: [])
    for name in (
        "add_kv_sharing_layers_to_kv_cache_groups",
        "get_shared_kv_cache_layers",
        "select_kernel_block_sizes",
        "declare_input_batch_kernels",
        "register_input_batch_warmups",
    ):
        monkeypatch.setattr(runner_module, name, lambda *_, **__: None)
    monkeypatch.setattr(runner_module.envs, "VLLM_MOE_SKIP_PADDING", False)
    monkeypatch.setattr(tilelang_inputs, "declare", lambda calls: None)
    monkeypatch.setattr(Sampler, "register_warmups", lambda self, **_: None)
    declared: list[dict] = []
    monkeypatch.setattr(
        RejectionSampler,
        "register_warmups",
        lambda self, **kwargs: declared.append(kwargs),
    )
    head = VocabParallelEmbedding.__new__(VocabParallelEmbedding)
    head.num_embeddings_padded = 129408
    processor = LogitsProcessor.__new__(LogitsProcessor)
    processor.org_vocab_size = 129280
    processor.head_dtype = torch.bfloat16
    language_model = SimpleNamespace(lm_head=head, logits_processor=processor)
    steps = 5
    for enabled in (True, False):
        runner = SimpleNamespace(
            vllm_config=SimpleNamespace(use_request_boundary_checkpoints=False),
            get_kv_cache_layer_configs=dict,
            _register_kv_cache_warmups=lambda *_: None,
            speculator=SimpleNamespace(
                enable_adaptive_verification=enabled, draft_logits=None
            ),
            adaptive_verification=None,  # built later, by initialize_kv_cache
            copy_drafter=None,
            batch_sharder=None,
            num_speculative_steps=steps,
            draft_tokens_handler=SimpleNamespace(track_consumed_drafts=False),
            req_states=SimpleNamespace(
                next_prefill_tokens=torch.zeros(4, dtype=torch.int32),
                draft_tokens=torch.zeros(16, steps, dtype=torch.int32),
                register_warmups=lambda: None,
            ),
            model_state=SimpleNamespace(num_new_sampled_tokens_per_step=1),
            is_pooling_model=False,
            sampler=Sampler.__new__(Sampler),
            rejection_sampler=RejectionSampler.__new__(RejectionSampler),
            model_config=SimpleNamespace(get_hidden_size=lambda: 4096),
            dtype=torch.bfloat16,
            _language_model=lambda: language_model,
            prompt_logprobs_worker=None,
            structured_outputs_worker=None,
            sink=None,
            _greedy_verification_available=lambda: False,
        )
        gpu_runner_module.GPUModelRunner.declare_step_kernels(runner)
        assert declared.pop()["dead_rows"] is enabled
    assert not declared


def test_bounded_moe_and_router_declarations_omit_unreachable_cold_boot_kernels():
    """Target and drafter MoE plans, router gates, and Markov heads declare only the
    tile heights, dispatch parts, and index dtypes their row bounds can reach."""
    import torch

    from spark_ds41.tilelang import gemm, linear, moe, vocab

    assert gemm.BF16_SPLIT_ROWS[(128, 5120)] == 256

    drafter = moe.MoeExpertsV41Plan(
        128,
        3,
        5120,
        576,
        swiglu_limit=10.0,
        out_dtype=torch.float32,
        idx_dtypes=(torch.int64,),
        max_rows=80,
    )
    assert not drafter._has_prefill_tiles()
    assert set(drafter.kernels()) == {
        "gate_up",
        "down",
        "swiglu",
        "late_gate_up",
        "late_down",
        "decode_mega_1bit",
        "decode_w13_1bit",
        "decode_w13_1bit_m1",
        "decode_w2_1bit",
    }
    drafter_dispatches = drafter._dispatches()
    assert len(drafter_dispatches) == 1
    drafter_dispatch_kernels = drafter_dispatches[0].kernels()
    assert set(drafter_dispatch_kernels) == {
        "fused",
        "combine_kernels",
        "fold_kernels",
        "accum_kernels",
    }
    assert not drafter_dispatch_kernels["accum_kernels"]
    assert set(drafter_dispatch_kernels["combine_kernels"]) == {
        (False, False),
        (True, False),
    }
    assert set(drafter_dispatch_kernels["fold_kernels"]) == {False}

    target = moe.MoeExpertsV41Plan(
        384,
        6,
        5120,
        576,
        swiglu_limit=10.0,
        out_dtype=torch.float32,
        idx_dtypes=(torch.int64,),
        max_rows=4096,
    )
    assert target._has_mid_tiles()
    assert target._has_prefill_tiles()
    target_dispatches = target._dispatches()
    assert len(target_dispatches) == 3
    expected0 = {
        "fused",
        "count",
        "layout",
        "scatter",
        "combine_kernels",
        "fold_kernels",
        "accum_kernels",
    }
    if target_dispatches[0].dual_scatter:
        expected0.add("scatter_rank")
    assert set(target_dispatches[0].kernels()) == expected0
    assert not target_dispatches[0].kernels()["accum_kernels"]
    for disp in target_dispatches[1:]:
        expected = {
            "count",
            "layout",
            "scatter",
            "combine_kernels",
            "fold_kernels",
            "accum_kernels",
        }
        if disp.dual_scatter:
            expected.add("scatter_rank")
        assert set(disp.kernels()) == expected
        assert not disp.kernels()["accum_kernels"]

    drafter_gate = SimpleNamespace(
        weight=torch.empty((128, 5120), dtype=torch.bfloat16),
        out_dtype=torch.float32,
        tilelang_router=SimpleNamespace(
            max_rows=80, _gates_every_row=lambda: False
        ),
    )
    assert set(linear._bf16_kernels(drafter_gate)) == {"partials"}

    target_gate = SimpleNamespace(
        weight=torch.empty((384, 5120), dtype=torch.bfloat16),
        out_dtype=torch.float32,
        tilelang_router=SimpleNamespace(
            max_rows=4096, _gates_every_row=lambda: True
        ),
    )
    assert set(linear._bf16_kernels(target_gate)) == {"gemm", "partials"}

    markov_head = SimpleNamespace(
        weight=torch.empty((32320, 256), dtype=torch.bfloat16),
        tilelang_max_rows=16,
    )
    assert set(vocab._bf16_head_kernels(markov_head, torch.bfloat16)) == {16}


def test_tilelang_backend_initializes_logits_processor_and_sp_prefill(
    monkeypatch,
):
    """TileLang backend initializes LogitsProcessor and sp_prefill cleanly."""
    import importlib.util

    import spark_ds41.model.sp_prefill as sp_prefill
    from vllm.model_executor.layers import logits_processor as lp_mod

    assert importlib.util.find_spec("spark_ds41.model.mxfp4_csf") is None

    cfg = SimpleNamespace(
        model_config=SimpleNamespace(head_dtype=None),
        kernel_config=SimpleNamespace(linear_backend="tilelang", moe_backend="tilelang"),
    )
    monkeypatch.setattr(lp_mod, "get_current_vllm_config", lambda: cfg)
    lp = lp_mod.LogitsProcessor(32768)
    assert lp.use_tilelang_vocab_projection is True

    monkeypatch.setattr(sp_prefill, "model_parallel_is_initialized", lambda: True)
    dev_comm = SimpleNamespace(all_reduce_capacity_bytes=1048576)
    monkeypatch.setattr(
        sp_prefill, "get_tp_group", lambda: SimpleNamespace(device_communicator=dev_comm)
    )
    assert sp_prefill._prefill_sp_capacity_bytes() == 1048576
    dev_comm_roce = SimpleNamespace(
        roce_ar_comm=SimpleNamespace(all_reduce_capacity_bytes=2097152)
    )
    monkeypatch.setattr(
        sp_prefill,
        "get_tp_group",
        lambda: SimpleNamespace(device_communicator=dev_comm_roce),
    )
    assert sp_prefill._prefill_sp_capacity_bytes() == 2097152


def test_purge_compile_state_strips_dead_ir_and_preserves_bound_callable(monkeypatch):
    """purge_compile_state strips dead IR/source attrs and preserves torch_function."""
    import sys
    import threading
    from types import ModuleType

    from spark_ds41.tilelang import prepare

    called: list[int] = []

    def runtime_fn(x: int) -> int:
        called.append(x)
        return x + 1

    adapter = SimpleNamespace(
        ir_module="fake-ir-module",
        wrapped_source="/* wrapped */",
        kernel_global_source="/* global */",
        host_kernel_source="/* host */",
        device_kernel_source="/* device */",
    )
    kernel = SimpleNamespace(
        prim_func="fake-prim-func",
        adapter=adapter,
        torch_function=runtime_fn,
    )
    unbound_kernel = SimpleNamespace(
        prim_func="keep-prim-func",
        adapter=SimpleNamespace(ir_module="keep-ir"),
        torch_function=None,
    )
    fake_kc = SimpleNamespace(
        _lock=threading.Lock(),
        _memory_cache={"k1": kernel, "k2": unbound_kernel},
    )
    fake_tl_cache = ModuleType("tilelang.cache")
    fake_tl_cache._dispatch_map = {"cuda": fake_kc}
    fake_tl = ModuleType("tilelang")
    fake_tl.cache = fake_tl_cache

    released: list[bool] = []
    monkeypatch.setitem(sys.modules, "tilelang", fake_tl)
    monkeypatch.setitem(sys.modules, "tilelang.cache", fake_tl_cache)
    monkeypatch.setattr(prepare, "release_host_memory", lambda: released.append(True))

    stripped = prepare.purge_compile_state()
    assert stripped == 1
    assert released == [True]
    assert fake_kc._memory_cache["k1"] is kernel
    assert fake_kc._memory_cache["k2"] is unbound_kernel
    assert kernel.prim_func is None
    assert adapter.ir_module is None
    assert adapter.wrapped_source is None
    assert adapter.kernel_global_source is None
    assert adapter.host_kernel_source is None
    assert adapter.device_kernel_source is None
    assert unbound_kernel.prim_func == "keep-prim-func"
    assert unbound_kernel.adapter.ir_module == "keep-ir"
    assert kernel.torch_function(41) == 42
    assert called == [41]
