# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the canonical vllm-project/vllm + spark_ds41 rebase."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch


def test_import_spark_ds41_and_deepseek_v41_does_not_initialize_cuda() -> None:
    """EngineCoreProc switches spawn -> fork only when libcudart is uninitialized."""
    code = (
        "import torch\n"
        "import spark_ds41\n"
        "import spark_ds41.plugin\n"
        "spark_ds41.plugin.register()\n"
        "import vllm.models.deepseek_v41\n"
        "assert not torch.cuda.is_initialized(), 'CUDA initialized on import'\n"
        "assert spark_ds41.is_sm120_family() is True\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_vl_model_first_import_has_no_circular_import_and_parser_imports() -> None:
    """ModelRegistry imports spark_ds41.model.vl_model before vllm.models.deepseek_v41."""
    code = (
        "from spark_ds41.model.vl_model import DeepseekV41ForCausalLM as Cls1\n"
        "from vllm.models.deepseek_v41 import DeepseekV41ForCausalLM as Cls2\n"
        "assert Cls1 is Cls2\n"
        "import vllm.parser.deepseek_v41 as parser_mod\n"
        "assert hasattr(parser_mod, 'DeepSeekV41ServingParser')\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_tilelang_runner_gate_matches_sm120_family(monkeypatch: pytest.MonkeyPatch) -> None:
    import spark_ds41

    assert spark_ds41.use_tilelang_runner_kernels() == spark_ds41.is_sm120_family()
    monkeypatch.setattr(spark_ds41, "is_sm120_family", lambda: True)
    assert spark_ds41.use_tilelang_runner_kernels() is True
    monkeypatch.setattr(spark_ds41, "is_sm120_family", lambda: False)
    assert spark_ds41.use_tilelang_runner_kernels() is False


def test_kv_cache_config_zeroing_skip_and_poison_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from spark_ds41.model.compressor import CompressorRingManager
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheConfig,
        KVCacheGroup,
        MLAAttentionSpec,
    )

    mla = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=576,
        dtype=torch.uint8,
        cache_dtype_str="fp8_ds_mla",
        uses_only_written_slots=True,
    )
    ring = AttentionSpec(
        block_size=8,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=1024,
        head_size_v=0,
        dtype=torch.float32,
        dcp_sharded=False,
        uses_only_written_slots=True,
    )

    cfg = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup(
                kv_cache_specs={"mla.0": mla},
                manager_config=FullAttentionManager.layer_config(mla),
                block_size=64,
            ),
            KVCacheGroup(
                kv_cache_specs={"ring.0": ring},
                manager_config=CompressorRingManager.layer_config(ring),
                block_size=8,
            ),
        ],
    )
    monkeypatch.setenv("VLLM_KV_CACHE_POISON", "0")
    assert cfg.attention_uses_only_written_slots is True
    assert cfg.needs_kv_cache_zeroing is False

    # Dynamic poison override via property
    monkeypatch.setenv("VLLM_KV_CACHE_POISON", "1")
    assert cfg.needs_kv_cache_zeroing is True

    # Setter compatibility with kv_cache_planning.py
    monkeypatch.setenv("VLLM_KV_CACHE_POISON", "0")
    cfg.needs_kv_cache_zeroing = True
    assert cfg.needs_kv_cache_zeroing is True
    cfg.needs_kv_cache_zeroing = False
    assert cfg.needs_kv_cache_zeroing is False


def test_compressor_ring_slot_mapping_wraps_and_guards_null_block() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from spark_ds41.model.compressor import CompressorRingManager
    from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
    from vllm.v1.worker.gpu.block_table import BlockTables

    assert issubclass(CompressorRingManager, CircularBufferManager)
    assert CompressorRingManager.uses_slot_mapping is True

    device = torch.device("cuda")
    bt = BlockTables(
        block_sizes=[8],
        max_num_reqs=4,
        max_num_batched_tokens=32,
        max_num_blocks_per_group=[1],
        device=device,
        slot_mapping_enabled=[True],
        slot_mapping_circular=[True],
        dcp_sharded=[False],
    )
    # Request 0 owns physical ring block 5; request 1 has null block 0.
    bt.append_block_ids(0, ([5],), overwrite=True)
    bt.append_block_ids(1, ([0],), overwrite=True)
    bt.apply_staged_writes()

    # Positions 7, 8, 9, 10 for req 0 (wraps around ring capacity 8),
    # positions 0, 1 for req 1 (null block -> -1), and idx_mapping == -1 padding req.
    idx = torch.tensor([0, 1, -1], dtype=torch.int64, device=device)
    q_starts = torch.tensor([0, 4, 6, 8], dtype=torch.int32, device=device)
    pos = torch.tensor([7, 8, 9, 10, 0, 1, 3, 4], dtype=torch.int64, device=device)

    slots = bt.compute_slot_mappings(idx, q_starts, pos, num_tokens_padded=10)[0]
    expected = torch.tensor(
        [5 * 8 + 7, 5 * 8 + 0, 5 * 8 + 1, 5 * 8 + 2, -1, -1, -1, -1, -1, -1],
        dtype=torch.int64,
        device=device,
    )
    assert torch.equal(slots, expected)


def test_dspark_prepare_propose_observes_verification_once() -> None:
    """Guard against double-counting verification counts in OnlineAcceptanceEstimator."""
    from spark_ds41.spec_decode.dspark import DSparkSpeculator
    from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

    calls: list[tuple] = []

    class DummyEstimator:
        def step(self, *args, **kwargs):
            calls.append((args, kwargs))

    spec = object.__new__(DSparkSpeculator)
    spec._dspark_use_acceptance_estimator = True
    spec.acceptance_estimator = DummyEstimator()

    orig_prepare = DraftModelSpeculator.prepare_propose

    def stub_super_prepare(self, input_batch, num_sampled, num_rejected, sampler):
        # Canonical DraftModelSpeculator.prepare_propose calls self.observe_verification
        if self.acceptance_estimator is not None:
            self.observe_verification(input_batch.idx_mapping, num_sampled, num_rejected)

    DraftModelSpeculator.prepare_propose = stub_super_prepare
    try:
        batch = SimpleNamespace(idx_mapping="idx")
        spec.prepare_propose(
            batch,
            "sampled",
            "rejected",
            "sampler",
            dead_row_cut="cut",
            copy_int_state="copy_state",
        )
    finally:
        DraftModelSpeculator.prepare_propose = orig_prepare

    assert len(calls) == 1
    assert calls[0][1] == {
        "dead_row_cut": "cut",
        "copy_int_state": "copy_state",
        "sink_events": None,
    }


def test_base_serving_glp_steering_marks_and_reports_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm.envs as envs
    from spark_ds41.direct_io import weightless
    from vllm.entrypoints.serve.engine.serving import BaseServing
    from vllm.sampling_params import SamplingParams

    monkeypatch.setenv("WEIGHTLESS_STEER_MODEL", "deepseek-v4.1-flash-weightless")
    monkeypatch.setenv("WEIGHTLESS_STEER_GENERATION_DEFAULTS", '{"temperature": 0.4}')
    assert envs.WEIGHTLESS_STEER_MODEL == "deepseek-v4.1-flash-weightless"

    serving = object.__new__(BaseServing)
    serving.serves_steered_model = True
    serving.default_sampling_params = {"temperature": 1.0, "top_p": 0.95}
    serving.models = SimpleNamespace(model_name=lambda lora: "deepseek-v4.1-flash")

    steered_req = SimpleNamespace(model="deepseek-v4.1-flash-weightless")
    base_req = SimpleNamespace(model="deepseek-v4.1-flash")

    assert serving._default_sampling_params_for(steered_req)["temperature"] == 0.4
    assert serving._default_sampling_params_for(base_req)["temperature"] == 1.0
    assert serving._served_model_name(steered_req, None) == "deepseek-v4.1-flash-weightless"
    assert serving._served_model_name(base_req, None) == "deepseek-v4.1-flash"

    sp_steered = SamplingParams()
    serving._mark_steering(steered_req, sp_steered)
    assert weightless.is_marked(sp_steered) is True

    # Caller spoof on unsteered model must be stripped
    sp_spoofed = SamplingParams(extra_args={weightless.EXTRA_ARGS_KEY: True, "keep": 1})
    serving._mark_steering(base_req, sp_spoofed)
    assert weightless.is_marked(sp_spoofed) is False
    assert sp_spoofed.extra_args == {"keep": 1}


def test_engram_compute_hash_and_image_media_downscale_and_warmup_decorator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from io import BytesIO

    from PIL import Image

    import vllm.envs as envs
    from vllm.config.engram import EngramConfig
    from vllm.multimodal.media.base import MediaDecodedBudget
    from vllm.multimodal.media.image import ImageMediaIO, _LazyPILImage
    from vllm.v1.worker.gpu import warmup as warmup_mod

    h1 = EngramConfig(table_memory="disk", projection_tp=True).compute_hash()
    h2 = EngramConfig(table_memory="device", projection_tp=True).compute_hash()
    assert isinstance(h1, str) and len(h1) > 0 and h1 != h2

    # warmup_kernels must remain decorated with @torch.inference_mode()
    assert hasattr(warmup_mod.warmup_kernels, "__wrapped__")

    # ImageMediaIO transparently downscales oversized images and caches repeat loads
    monkeypatch.setattr(envs, "VLLM_MAX_IMAGE_PIXELS", 64 * 64)
    buf = BytesIO()
    Image.new("RGB", (256, 128), color=(12, 34, 56)).save(buf, format="PNG")
    raw = buf.getvalue()
    budget = MediaDecodedBudget()
    media_io = ImageMediaIO("RGB", decoded_budget=budget)
    first = media_io.load_bytes(raw)
    assert first.media.size[0] * first.media.size[1] <= 64 * 64
    assert first.io_config == {"max_pixels": 64 * 64}
    second = media_io.load_bytes(raw)
    assert isinstance(second.media, _LazyPILImage)
    assert not second.media.is_materialized


def test_async_scheduler_check_aligned_prefill_chunks() -> None:
    from vllm.config.vllm import VllmConfig
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler

    # Verify _fit_copy_decode_rows widens max_num_scheduled_tokens alongside max_num_batched_tokens
    vcfg = SimpleNamespace(
        uniform_decode_query_len=6,
        max_decode_rows=107,
        scheduler_config=SimpleNamespace(
            max_num_seqs=16,
            long_prefill_token_threshold=6048,
            max_num_batched_tokens=6144,
            max_num_scheduled_tokens=6144,
            max_num_encoder_input_tokens=6144,
            encoder_cache_size=6144,
            align_prefill_chunks=True,
        ),
    )
    VllmConfig._fit_copy_decode_rows(vcfg)
    assert vcfg.scheduler_config.max_num_batched_tokens == 6155
    assert vcfg.scheduler_config.max_num_scheduled_tokens == 6155

    sched = object.__new__(AsyncScheduler)
    sched.scheduler_config = vcfg.scheduler_config
    sched.max_decode_rows = 107
    sched.max_num_scheduled_tokens = vcfg.scheduler_config.max_num_scheduled_tokens
    sched._check_aligned_prefill_chunks()

    sched.max_num_scheduled_tokens = 6144
    with pytest.raises(ValueError, match="aligned prefill chunks"):
        sched._check_aligned_prefill_chunks()


def test_legacy_cudagraph_flag_survives_replace_and_sonar_prom_compat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    import prometheus_client

    from vllm.config.compilation import CUDAGraphMode, CompilationConfig
    from vllm.v1.spec_decode.metrics import SpecDecodingProm, SpecDecodingStats

    cc = CompilationConfig(
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        cudagraph_capture_sizes=[1, 2, 4, 8, 16],
    )
    cc.uses_legacy_cudagraph_sizes = True
    assert replace(cc).uses_legacy_cudagraph_sizes is True

    reg = prometheus_client.CollectorRegistry()
    spec_cfg = SimpleNamespace(num_speculative_tokens=3)
    prom = SpecDecodingProm(
        spec_cfg, ["engine"], {0: ["0"]}, registry=reg
    )
    stats = SpecDecodingStats.new(3)
    stats.observe_draft_stats_per_req(
        num_draft_tokens=3, num_accepted_tokens=1, num_verified_tokens=2
    )
    prom.observe(stats, 0)
    samples = {
        (s.name, s.labels.get("position")): s.value
        for m in reg.collect()
        for s in m.samples
    }
    assert samples[("vllm:spec_decode_num_verified_tokens_per_pos_total", "0")] == 1.0
    assert samples[("vllm:spec_decode_num_verified_tokens_per_pos_total", "1")] == 1.0
    assert samples[("vllm:spec_decode_num_verified_tokens_per_pos_total", "2")] == 0.0
    assert samples[("vllm:spec_decode_num_draft_tokens_per_pos_total", "0")] == 1.0
    assert samples[("vllm:spec_decode_num_draft_tokens_per_pos_total", "1")] == 1.0
    assert samples[("vllm:spec_decode_num_draft_tokens_per_pos_total", "2")] == 0.0


def test_prompt_logprob_chunking_releases_logits_and_renderer_lazy_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inspect

    import psutil
    import torch

    from spark_ds41.sampling import prompt_logprob as plp_mod
    from vllm.renderers.base import BaseRenderer

    # BaseRenderer must use lazy copies=0 when pool_workers > 1
    src = inspect.getsource(BaseRenderer.__init__)
    assert "0 if pool_workers > 1 else 1" in src

    # compute_prompt_logprobs_with_chunking must not hold two chunks' logits alive simultaneously
    live_logits = 0
    peak_live_logits = 0

    class TrackedLogits:
        def __init__(self, t: torch.Tensor):
            nonlocal live_logits, peak_live_logits
            self.t = t
            live_logits += 1
            peak_live_logits = max(peak_live_logits, live_logits)

        def __del__(self):
            nonlocal live_logits
            live_logits -= 1

    monkeypatch.setattr(
        plp_mod.tilelang_topk_ids,
        "logprob_token_ids",
        lambda logits, k, sampled, out: out.zero_(),
    )
    monkeypatch.setattr(
        plp_mod.tilelang_logprob,
        "prompt_scores_and_ranks",
        lambda logits, selected, scores, ranks, logits_mode=False: (
            scores.zero_(),
            ranks.zero_(),
        ),
    )
    emptied: list[bool] = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(True))
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=5 * (1024**3)),
    )

    rows = 2500
    prompt_ids = torch.zeros(rows, dtype=torch.int64)
    hidden = torch.zeros((rows, 8), dtype=torch.bfloat16)
    plp_mod.compute_prompt_logprobs_with_chunking(
        prompt_ids,
        hidden,
        lambda h: TrackedLogits(torch.zeros((h.shape[0], 16), dtype=torch.float32)),
        num_prompt_logprobs=5,
    )
    assert peak_live_logits == 1
    assert live_logits == 0


def test_attention_and_moe_experts_symbol_regressions() -> None:
    """Guard against missing imports and stale symbol references in spark_ds41."""
    import ast
    from pathlib import Path

    from spark_ds41.model import attention as attn_mod

    assert callable(attn_mod.current_preallocated_workspace)

    # _alloc_attn_out must return a (v, s) tuple when wo.accepts_mxfp8 is True
    # (regression for stale _Mxfp8AttnOut reference).
    fake = SimpleNamespace(
        _mqa_emits_mxfp8=False,
        _lora_needs_bf16_wo_a=True,
        _wo_projection_weights=SimpleNamespace(accepts_mxfp8=True),
    )
    q = torch.empty((2, 4, 64), dtype=torch.bfloat16)
    out = attn_mod.DeepseekV4Attention._alloc_attn_out(fake, q, zeros=True)
    assert isinstance(out, tuple) and len(out) == 2
    v, s = out
    assert v.shape == (2, 4, 64) and v.dtype == torch.float8_e4m3fn
    assert s.shape == (2, 4, 2) and s.dtype == torch.uint8

    # moe_experts.py must not reference undefined `bands_s`.
    moe_path = (
        Path(attn_mod.__file__).resolve().parent.parent
        / "tilelang"
        / "moe_experts.py"
    )
    tree = ast.parse(moe_path.read_text(encoding="utf-8"))
    bad_names = [
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id == "bands_s"
    ]
    assert bad_names == []
