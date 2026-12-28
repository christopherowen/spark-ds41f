# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the zero-copy ``pin_memory`` + ``io_uring`` (``READ_FIXED``) MoE expert slot cache."""

import gc
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from spark_ds41.expert_slots import (
    DEFAULT_PIN_ALIGN,
    MIN_FREE_DISK_BYTES,
    PACK_HEADER_BYTES,
    ExpertDiskCache,
    ExpertPackMeta,
    GlobalExpertSlotPool,
    RouterLookaheadPredictor,
    alloc_pinned_aligned,
    cleanup_stale_tmp_files,
    compute_uma_slot_budget,
    pack_layer_experts,
    plan_layer_slot_budgets,
    rank_experts_by_router_bias,
    select_spot_check_experts,
    verify_spot_experts,
    write_layer_expert_file,
)
from spark_ds41.tilelang import linear, prepare
from spark_ds41.tilelang.moe import MoeExpertsV41Plan

pytestmark = pytest.mark.usefixtures("slot_memory")


def _make_random_weights(
    num_experts: int, hidden: int, intermediate: int, *, seed: int = 17
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w13 = torch.randint(
        -128,
        127,
        (num_experts, 2 * intermediate, hidden // 2),
        dtype=torch.int8,
        generator=gen,
    ).cuda()
    s13_base = torch.randint(
        118, 124, (num_experts, 2 * intermediate, 1), dtype=torch.uint8, generator=gen
    )
    s13_delta = torch.randint(
        0,
        7,
        (num_experts, 2 * intermediate, hidden // 32),
        dtype=torch.uint8,
        generator=gen,
    )
    s13 = (s13_base + s13_delta).cuda()

    w2 = torch.randint(
        -128,
        127,
        (num_experts, hidden, intermediate // 2),
        dtype=torch.int8,
        generator=gen,
    ).cuda()
    s2_base = torch.randint(
        118, 124, (num_experts, hidden, 1), dtype=torch.uint8, generator=gen
    )
    s2_delta = torch.randint(
        0,
        7,
        (num_experts, hidden, intermediate // 32),
        dtype=torch.uint8,
        generator=gen,
    )
    s2 = (s2_base + s2_delta).cuda()
    return w13, s13, w2, s2


def _pool(meta: ExpertPackMeta, total_slots: int, **settings) -> GlobalExpertSlotPool:
    return GlobalExpertSlotPool(
        meta,
        total_slots=total_slots,
        half_life_steps=16.0,
        prefill_protect_rows=8,
        **settings,
    )


def test_zero_copy_pinned_allocation_and_alignment():
    host, cuda = alloc_pinned_aligned((1024, 128), torch.uint16)
    assert host.data_ptr() == cuda.data_ptr()
    assert host.data_ptr() % DEFAULT_PIN_ALIGN == 0
    assert cuda.is_cuda

    host.fill_(0x1234)
    doubled = (cuda.to(torch.int32) * 2).cpu()
    assert torch.all(doubled == 0x2468)


@pytest.mark.parametrize("huge", [True, False])
def test_staging_is_in_huge_pages_or_else_pinned(monkeypatch, huge):
    from spark_ds41.expert_slots import cache

    if not huge:
        def refuse(nbytes):
            raise RuntimeError("none left")

        monkeypatch.setattr(cache, "_HugeStaging", refuse)
    nbytes = (5 << 20) + 12345
    staging = cache.alloc_staging(nbytes, device=torch.device("cuda", 0))
    assert staging.numel() == nbytes and staging.is_pinned()
    if huge:
        assert staging.data_ptr() % (2 << 20) == 0
    expected = torch.randint(0, 256, (nbytes,), dtype=torch.uint8)
    staging.copy_(expected)
    gc.collect()  # the memory lives as long as a tensor that views it
    part = staging[1 << 20 :]
    del staging
    gc.collect()
    on_gpu = part.to("cuda", non_blocking=True)
    torch.cuda.synchronize()
    assert torch.equal(on_gpu.cpu(), expected[1 << 20 :])


def test_tilelang_experts_layer_integration_with_slot_cache(tmp_path: Path):
    from spark_ds41.tilelang import moe_experts as tl_moe
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    num_experts = 12
    num_slots = 10
    topk = 3
    hidden = 256
    intermediate = 128

    w13, s13, w2, s2 = _make_random_weights(
        num_experts, hidden, intermediate, seed=303
    )

    def _build_experts(slot_cfg):
        layer = SimpleNamespace(
            apply_router_weight_on_input=False,
            w13_weight=w13.clone(),
            w13_weight_scale=s13.clone(),
            w2_weight=w2.clone(),
            w2_weight_scale=s2.clone(),
            slot_cache_config=slot_cfg,
        )
        ex = tl_moe.TileLangExperts.__new__(tl_moe.TileLangExperts)
        ex.quant_config = SimpleNamespace(
            gemm1_clamp_limit=None,
            _w1=SimpleNamespace(scale=None),
            _w2=SimpleNamespace(scale=None),
        )
        ex.moe_config = SimpleNamespace(
            experts_per_token=topk,
            swiglu_limit=7.0,
            in_dtype=torch.bfloat16,
        )
        ex.fold_shared = False
        ex.defer_combine = False
        ex._slot_cache = None
        ex._next_lookahead = None
        ex.process_weights_after_loading(layer)
        ex.quant_config.w1_scale = ex.quant_config._w1.scale
        ex.quant_config.w2_scale = ex.quant_config._w2.scale
        ex.declare_kernels()
        return ex, layer

    pool = _pool(
        ExpertPackMeta.from_plan(
            MoeExpertsV41Plan(
                num_experts,
                topk,
                hidden,
                intermediate,
                swiglu_limit=7.0,
                out_dtype=torch.float32,
                num_slots=num_slots,
                slot_map=True,
            )
        ),
        num_slots,
    )
    ref_ex, ref_layer = _build_experts(None)
    slot_ex, slot_layer = _build_experts(
        {
            "global_pool": pool,
            "pack_path": tmp_path / "tl_experts.pack",
            "initial_experts": range(5),
        }
    )
    try:
        rows = 4
        x_bf16 = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
        topk_ids = torch.tensor(
            [[0, 6, 11], [1, 7, 10], [2, 8, 9], [5, 10, 11]],
            dtype=torch.int64,
            device="cuda",
        )
        topk_w = torch.softmax(
            torch.randn(rows, topk, dtype=torch.float32, device="cuda"), dim=-1
        )
        ws_shape = ref_ex.workspace_shapes(
            rows, 2 * intermediate, hidden, topk, num_experts, num_experts, None, MoEActivation.SILU
        )[1]
        ws = torch.empty(
            ws_shape,
            dtype=ref_ex.workspace_dtype(ref_ex.output_dtype),
            device="cuda",
        )

        out_ref = torch.empty(rows, hidden, dtype=torch.float32, device="cuda")
        out_slot = torch.empty(rows, hidden, dtype=torch.float32, device="cuda")

        with linear.provide_mxfp8(linear.cast_mxfp8(x_bf16)):
            ref_ex.apply(
                out_ref,
                x_bf16,
                ref_layer.w13_weight,
                ref_layer.w2_weight,
                topk_w,
                topk_ids,
                MoEActivation.SILU,
                num_experts,
                None,
                None,
                None,
                None,
                ws,
                None,
                False,
            )
            slot_ex.apply(
                out_slot,
                x_bf16,
                slot_layer.w13_weight,
                slot_layer.w2_weight,
                topk_w,
                topk_ids,
                MoEActivation.SILU,
                num_experts,
                None,
                None,
                None,
                None,
                ws,
                None,
                False,
            )
        torch.cuda.synchronize()
        assert torch.equal(out_ref, out_slot)
    finally:
        pool.close()



def test_router_bias_ranking_and_layer_slot_budget_planner():
    num_experts = 16

    # Construct router bias where tail experts 12..15 have the highest prior bias.
    bias = torch.linspace(-1.0, 1.0, steps=num_experts, dtype=torch.float32)
    bias[12:] += 5.0
    ranked = rank_experts_by_router_bias(bias)
    assert set(ranked[:4]) == {12, 13, 14, 15}
    assert ranked[0] == 15

    # Empirical hotlist_counts boosts expert 7 to the top even with lower bias.
    hotlist = torch.zeros(num_experts, dtype=torch.float32)
    hotlist[7] = 10000.0
    ranked_hot = rank_experts_by_router_bias(bias, hotlist_counts=hotlist)
    assert ranked_hot[0] == 7

    # Verify layer-adaptive slot budget planner across concentrated vs diffuse layers.
    peaked_bias = torch.zeros(384, dtype=torch.float32)
    peaked_bias[:8] = 10.0  # Very low routing entropy (concentrated on 8 experts)
    diffuse_bias = torch.zeros(384, dtype=torch.float32)  # Maximum routing entropy
    moderate_bias = torch.linspace(-0.5, 0.5, steps=384, dtype=torch.float32)

    budgets = plan_layer_slot_budgets(
        [peaked_bias, moderate_bias, diffuse_bias],
        total_slot_budget=3 * 256,
        min_slots_per_layer=96,
        max_slots_per_layer=360,
        dynamic_slots_per_layer=48,
    )
    assert len(budgets) == 3
    assert sum(b[0] for b in budgets) == 3 * 256
    for total_s, static_s in budgets:
        assert 96 <= total_s <= 360
        assert static_s == total_s - 48
    # Diffuse (high-entropy) layer gets strictly more slots than peaked layer.
    assert budgets[2][0] >= budgets[1][0] > budgets[0][0]


def test_compute_uma_slot_budget():
    # 115 GiB available, 8 GiB system, 12 GiB KV, 24 GiB non-routed -> 71 GiB for MoE.
    gib = 1 << 30
    slots_40 = compute_uma_slot_budget(
        num_layers=40,
        expert_bytes=9_134_080,
        non_routed_bytes=24 * gib,
        kv_reserve_bytes=12 * gib,
        system_reserve_bytes=8 * gib,
        available_bytes=115 * gib,
    )
    expected = (71 * gib // 40) // 9_134_080
    assert slots_40 == expected
    assert 64 <= slots_40 <= 384
    # The default is DS4.1 Flash's 40 MoE layers.
    assert (
        compute_uma_slot_budget(
            expert_bytes=9_134_080,
            non_routed_bytes=24 * gib,
            kv_reserve_bytes=12 * gib,
            system_reserve_bytes=8 * gib,
            available_bytes=115 * gib,
        )
        == slots_40
    )

    # Clamp to min_slots when available memory is tight, and max_slots when abundant.
    assert (
        compute_uma_slot_budget(
            num_layers=40,
            expert_bytes=9_134_080,
            available_bytes=10 * gib,
            system_reserve_bytes=8 * gib,
            min_slots=64,
            max_slots=384,
        )
        == 64
    )
    assert (
        compute_uma_slot_budget(
            num_layers=40,
            expert_bytes=9_134_080,
            available_bytes=256 * gib,
            system_reserve_bytes=8 * gib,
            min_slots=64,
            max_slots=384,
        )
        == 384
    )
    # Also verify live /proc/meminfo fallback returns a valid clamped slot count.
    live_slots = compute_uma_slot_budget(expert_bytes=9_134_080)
    assert 64 <= live_slots <= 384


def test_boot1_background_write_and_boot2_cached_start_skips_380_experts(
    tmp_path: Path,
):
    num_experts = 384
    num_slots = 64
    resident = list(range(num_experts - 1, num_experts - 49, -1))
    topk = 4
    hidden = 256
    intermediate = 128

    w13, s13, w2, s2 = _make_random_weights(
        num_experts, hidden, intermediate, seed=811
    )

    ref_plan = MoeExpertsV41Plan(
        num_experts,
        topk,
        hidden,
        intermediate,
        swiglu_limit=7.0,
        out_dtype=torch.bfloat16,
    )
    ref_plan.declare_kernels()
    ref_weights = ref_plan.prepare_weights(w13, s13, w2, s2)

    slot_plan = MoeExpertsV41Plan(
        num_experts,
        topk,
        hidden,
        intermediate,
        swiglu_limit=7.0,
        out_dtype=torch.bfloat16,
        num_slots=num_slots,
        narrow_codes=False,
        slot_map=True,
    )
    slot_plan.declare_kernels()
    meta = ExpertPackMeta.from_plan(slot_plan)
    ckpt_key = "dsv41-layer0-test-sha256"

    # Boot 1: prepare in small chunks, straight into the pool and the layer's file.
    disk_boot1 = ExpertDiskCache(tmp_path, chunk_experts=64)
    pool_boot1 = _pool(meta, num_slots)
    disk_boot1.build_or_load_pooled_layer(
        pool_boot1,
        "layer_00",
        meta,
        slot_plan,
        w13,
        s13,
        w2,
        s2,
        initial_experts=resident,
        checkpoint_key=ckpt_key,
    )
    try:
        stats_boot1 = disk_boot1.loading_done(timeout=30.0)
        assert stats_boot1["background_writes_completed"] == 1
        assert stats_boot1["cached_starts"] == 0
        assert stats_boot1["prepared_experts_total"] == 384
        pack_file = tmp_path / "layer_00.bin"
        assert pack_file.is_file()
        assert (
            pack_file.stat().st_size
            == PACK_HEADER_BYTES + num_experts * meta.expert_stride
        )
    finally:
        pool_boot1.close()
        disk_boot1.close()

    # Boot 2: cached start with 4-expert spot check skipping the remaining 380 experts.
    disk_boot2 = ExpertDiskCache(tmp_path, chunk_experts=64)
    pool_boot2 = _pool(meta, num_slots)
    view = disk_boot2.build_or_load_pooled_layer(
        pool_boot2,
        "layer_00",
        meta,
        slot_plan,
        w13,
        s13,
        w2,
        s2,
        initial_experts=resident,
        checkpoint_key=ckpt_key,
        spot_check_seed=20261108,
    )
    try:
        stats_boot2 = disk_boot2.loading_done(timeout=10.0)
        assert stats_boot2["cached_starts"] == 1
        assert stats_boot2["spot_checks_passed"] == 1
        assert stats_boot2["spot_checks_failed"] == 0
        # Only 4 spot-checked experts were prepared; all 380 other experts were skipped.
        assert stats_boot2["prepared_experts_total"] == 4

        # Verify bit-identical execution across resident experts and cold misses.
        x_bf16 = torch.randn(6, hidden, dtype=torch.bfloat16, device="cuda")
        x_q = linear.cast_mxfp8(x_bf16)
        topk_ids = torch.tensor(
            [
                [383, 382, 381, 380],  # Loaded at start (hits)
                [0, 1, 15, 200],  # Cold experts streamed on demand via io_uring
                [383, 0, 100, 380],
                [5, 6, 7, 8],
                [382, 381, 15, 200],
                [42, 99, 383, 0],
            ],
            dtype=torch.int64,
            device="cuda",
        )
        topk_w = torch.softmax(
            torch.randn(6, topk, dtype=torch.float32, device="cuda"), dim=-1
        )
        out_ref = torch.empty(6, hidden, dtype=torch.bfloat16, device="cuda")
        out_slot = torch.empty(6, hidden, dtype=torch.bfloat16, device="cuda")
        ref_plan.run(x_q, topk_ids, topk_w, ref_weights, out_ref)
        view.run(slot_plan, x_q, topk_ids, topk_w, out_slot)
        torch.cuda.synchronize()
        assert torch.equal(out_ref, out_slot)
    finally:
        pool_boot2.close()
        disk_boot2.close()


def test_four_expert_spot_check_detects_single_byte_corruption_and_rebuilds(
    tmp_path: Path,
):
    num_experts = 16
    num_slots = 12
    topk = 3
    hidden = 256
    intermediate = 128
    seed = 919

    w13, s13, w2, s2 = _make_random_weights(
        num_experts, hidden, intermediate, seed=seed
    )
    ref_plan = MoeExpertsV41Plan(
        num_experts,
        topk,
        hidden,
        intermediate,
        swiglu_limit=7.0,
        out_dtype=torch.bfloat16,
    )
    ref_plan.declare_kernels()
    ref_weights = ref_plan.prepare_weights(w13, s13, w2, s2)

    slot_plan = MoeExpertsV41Plan(
        num_experts,
        topk,
        hidden,
        intermediate,
        swiglu_limit=7.0,
        out_dtype=torch.bfloat16,
        num_slots=num_slots,
        narrow_codes=False,
        slot_map=True,
    )
    slot_plan.declare_kernels()
    meta = ExpertPackMeta.from_plan(slot_plan)
    ckpt_key = "spot-check-test-v1"
    spot_seed = 424242

    spot_experts = select_spot_check_experts(num_experts, seed=spot_seed)
    assert len(spot_experts) == 4
    assert spot_experts[0] == 0
    assert spot_experts[1] == 1
    assert spot_experts[-1] == num_experts - 1
    sampled_expert = spot_experts[2]
    assert 2 <= sampled_expert < num_experts - 1

    disk = ExpertDiskCache(tmp_path, chunk_experts=8)
    pool = _pool(meta, num_slots)
    disk.build_or_load_pooled_layer(
        pool,
        "layer_spot",
        meta,
        slot_plan,
        w13,
        s13,
        w2,
        s2,
        checkpoint_key=ckpt_key,
    )
    pool.close()
    pack_file = tmp_path / "layer_spot.bin"

    # Corrupt 1 byte inside each of the 4 spot-checked experts (0, 1, sampled, E-1)
    # and verify that verify_spot_experts catches every single one and that
    # build_or_load_pooled_layer transparently rebuilds the file.
    for target_exp in (0, 1, sampled_expert, num_experts - 1):
        corrupt_offset = PACK_HEADER_BYTES + target_exp * meta.expert_stride + 137
        orig_data = bytearray(pack_file.read_bytes())
        orig_data[corrupt_offset] ^= 0xFF
        pack_file.write_bytes(orig_data)

        ok, reason, checked = verify_spot_experts(
            pack_file,
            meta,
            slot_plan,
            w13,
            s13,
            w2,
            s2,
            expected_checkpoint_key=ckpt_key,
            rng_seed=spot_seed,
        )
        assert not ok
        assert f"expert {target_exp}" in reason
        assert checked == spot_experts

        pool = _pool(meta, num_slots)
        rebuilt = disk.build_or_load_pooled_layer(
            pool,
            "layer_spot",
            meta,
            slot_plan,
            w13,
            s13,
            w2,
            s2,
            initial_experts=range(4),
            checkpoint_key=ckpt_key,
            spot_check_seed=spot_seed,
        )
        try:
            x_bf16 = torch.randn(4, hidden, dtype=torch.bfloat16, device="cuda")
            x_q = linear.cast_mxfp8(x_bf16)
            topk_ids = torch.tensor(
                [
                    [0, 1, sampled_expert],
                    [num_experts - 1, 0, 2],
                    [1, sampled_expert, num_experts - 1],
                    [3, 7, 11],
                ],
                dtype=torch.int64,
                device="cuda",
            )
            topk_w = torch.softmax(
                torch.randn(4, topk, dtype=torch.float32, device="cuda"), dim=-1
            )
            out_ref = torch.empty(4, hidden, dtype=torch.bfloat16, device="cuda")
            out_slot = torch.empty(4, hidden, dtype=torch.bfloat16, device="cuda")
            ref_plan.run(x_q, topk_ids, topk_w, ref_weights, out_ref)
            rebuilt.run(slot_plan, x_q, topk_ids, topk_w, out_slot)
            torch.cuda.synchronize()
            assert torch.equal(out_ref, out_slot)
        finally:
            pool.close()

    stats = disk.stats()
    assert stats["spot_checks_failed"] == 4
    assert stats["rebuilds"] == 4
    disk.close()


def test_free_disk_space_guard_and_dead_pid_tmp_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import os
    import shutil
    from collections import namedtuple

    # 1. Verify dead-PID .tmp.<pid> cleanup removes stale files while keeping live PID.
    dead_tmp = tmp_path / "layer_00.bin.tmp.99999999"
    live_tmp = tmp_path / f"layer_00.bin.tmp.{os.getpid()}"
    dead_tmp.write_bytes(b"stale")
    live_tmp.write_bytes(b"active")

    cleaned = cleanup_stale_tmp_files(tmp_path)
    assert cleaned == 1
    assert not dead_tmp.exists()
    assert live_tmp.exists()
    live_tmp.unlink()

    # 2. Verify < 8 GiB free disk space guard writes nothing, and that a layer without a file
    # is refused: the experts outside the pool would have nowhere to be read from.
    DiskUsage = namedtuple("DiskUsage", ["total", "used", "free"])
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _path: DiskUsage(
            total=100 * (1 << 30),
            used=96 * (1 << 30),
            free=4 * (1 << 30),  # 4 GiB < 8 GiB MIN_FREE_DISK_BYTES
        ),
    )

    slot_plan = MoeExpertsV41Plan(
        8,
        2,
        256,
        128,
        swiglu_limit=7.0,
        out_dtype=torch.bfloat16,
        num_slots=4,
        narrow_codes=False,
        slot_map=True,
    )
    slot_plan.declare_kernels()
    meta = ExpertPackMeta.from_plan(slot_plan)
    disk = ExpertDiskCache(tmp_path, min_free_bytes=MIN_FREE_DISK_BYTES, chunk_experts=4)
    pool = _pool(meta, 4, allocate_on_init=False, defer_allocation=True)
    try:
        disk.build_or_load_pooled_layer(
            pool,
            "layer_low_disk",
            meta,
            slot_plan,
            *_make_random_weights(8, 256, 128, seed=1021),
            initial_experts=range(4),
        )
        stats = disk.loading_done(timeout=10.0)
        assert stats["background_writes_completed"] == 0
        assert stats["background_writes_skipped_low_disk"] == 1
        assert not (tmp_path / "layer_low_disk.bin").exists()
        assert list(tmp_path.glob("*.tmp.*")) == []
        with pytest.raises(RuntimeError, match="does not exist"):
            pool.finalize_allocation()
    finally:
        pool.close()
        disk.close()


def test_load_checkpoint_router_biases_from_sharded_index(tmp_path: Path):
    import json
    from safetensors.torch import save_file
    from spark_ds41.model.model import _load_checkpoint_router_biases

    b0 = torch.linspace(-1.0, 1.0, 8, dtype=torch.bfloat16)
    b2 = torch.linspace(2.0, -2.0, 8, dtype=torch.bfloat16)
    shard0 = "model-00001-of-00002.safetensors"
    shard1 = "model-00002-of-00002.safetensors"
    save_file({"layers.0.ffn.gate.bias": b0}, str(tmp_path / shard0))
    save_file({"model.layers.2.ffn.gate.bias": b2}, str(tmp_path / shard1))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "layers.0.ffn.gate.bias": shard0,
                    "model.layers.2.ffn.gate.bias": shard1,
                }
            }
        )
    )

    loaded = _load_checkpoint_router_biases(tmp_path, [0, 2, 5], num_experts=8)
    assert len(loaded) == 3
    assert torch.allclose(loaded[0], b0.float())
    assert torch.allclose(loaded[1], b2.float())
    assert torch.equal(loaded[2], torch.zeros(8, dtype=torch.float32))


def test_mxfp4_meta_online_slot_cache_end_to_end(tmp_path: Path, monkeypatch):
    import vllm.envs as envs
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod

    num_experts = 16
    num_slots = 12
    topk = 3
    hidden = 256
    intermediate = 128

    w13, s13, w2, s2 = _make_random_weights(
        num_experts, hidden, intermediate, seed=707
    )
    w13_u8 = w13.view(torch.uint8).cpu()
    s13_u8 = s13.cpu()
    w2_u8 = w2.view(torch.uint8).cpu()
    s2_u8 = s2.cpu()

    moe_cfg = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=topk,
        hidden_dim=hidden,
        intermediate_size=intermediate,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device="cuda",
        routing_method=RoutingMethodType.DeepseekV4,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16,
        moe_backend="tilelang",
        has_bias=False,
        swiglu_limit=7.0,
    )

    def _copy_loader(
        param: torch.nn.Parameter,
        loaded: torch.Tensor,
        weight_name: str = "",
        shard_id: str = "",
        expert_id: int = 0,
        return_success: bool = False,
    ):
        assert not param.is_meta
        param.data.copy_(loaded.to(device=param.device, dtype=param.dtype))
        return True if return_success else None

    # Draft layer (layer >= 40) must remain non-meta even when VLLM_DS41_EXPERT_SLOTS > 0.
    monkeypatch.setattr(envs, "VLLM_DS41_EXPERT_SLOTS", num_slots)
    draft_layer = torch.nn.Module()
    draft_layer.layer_name = "model.layers.40.ffn.experts.routed_experts"
    draft_qm = Mxfp4MoEMethod(moe_cfg)
    with torch.device("cuda"):
        draft_qm.create_weights(
            draft_layer,
            num_experts=num_experts,
            hidden_size=hidden,
            intermediate_size_per_partition=intermediate,
            params_dtype=torch.bfloat16,
            weight_loader=_copy_loader,
        )
    assert draft_qm.uses_meta_device is False
    assert not draft_layer.w13_weight.is_meta

    # Target layer with slot_cache_config allocates on meta and finalizes online once loaded.
    disk_cache = ExpertDiskCache(tmp_path, chunk_experts=4)
    pool = _pool(
        ExpertPackMeta.from_plan(
            MoeExpertsV41Plan(
                num_experts,
                topk,
                hidden,
                intermediate,
                swiglu_limit=7.0,
                out_dtype=torch.float32,
                num_slots=num_slots,
                slot_map=True,
            )
        ),
        num_slots,
        allocate_on_init=False,
        defer_allocation=True,
    )
    try:
        slot_layer = torch.nn.Module()
        slot_layer.layer_name = "model.layers.3.ffn.experts.routed_experts"
        slot_layer.apply_router_weight_on_input = False
        slot_layer.activation = MoEActivation.SILU
        slot_layer.moe_config = moe_cfg
        slot_layer.global_num_experts = num_experts
        slot_layer.expert_map = None
        slot_layer._expert_routing_tables = lambda: None
        slot_layer.e_score_correction_bias = None
        slot_layer.slot_cache_config = {
            "global_pool": pool,
            "pack_path": tmp_path / "layer_003.bin",
            "initial_experts": range(5),
            "disk_cache": disk_cache,
            "background_write": True,
        }

        slot_qm = Mxfp4MoEMethod(moe_cfg)
        slot_layer.quant_method = slot_qm
        with torch.device("cuda"):
            slot_qm.create_weights(
                slot_layer,
                num_experts=num_experts,
                hidden_size=hidden,
                intermediate_size_per_partition=intermediate,
                params_dtype=torch.bfloat16,
                weight_loader=_copy_loader,
            )
        assert slot_qm.uses_meta_device is True
        assert slot_layer.w13_weight.is_meta
        assert slot_layer.w2_weight.is_meta

        # Stream weights through wrapped online_process_loader.
        slot_layer.w13_weight.weight_loader(slot_layer.w13_weight, w13_u8, "w13.weight", "w1", 0)
        slot_layer.w13_weight_scale.weight_loader(slot_layer.w13_weight_scale, s13_u8, "w13.scale", "w1", 0)
        slot_layer.w2_weight.weight_loader(slot_layer.w2_weight, w2_u8, "w2.weight", "w2", 0)
        slot_layer.w2_weight_scale.weight_loader(slot_layer.w2_weight_scale, s2_u8, "w2.scale", "w2", 0)

        # Online processing already finalized after last parameter arrived.
        assert slot_layer._already_called_process_weights_after_loading is True
        assert not slot_layer.w13_weight.is_meta
        assert slot_qm.moe_kernel.fused_experts._slot_cache is not None
        slot_qm.moe_kernel.fused_experts.declare_kernels()

        stats = disk_cache.loading_done(timeout=10.0)
        assert stats["background_writes_completed"] == 1
        assert (tmp_path / "layer_003.bin").is_file()
        pool.finalize_allocation()

        # Reference unoffloaded layer on VLLM_DS41_EXPERT_SLOTS = 0.
        monkeypatch.setattr(envs, "VLLM_DS41_EXPERT_SLOTS", 0)
        ref_layer = torch.nn.Module()
        ref_layer.layer_name = "model.layers.3.ffn.experts.routed_experts"
        ref_layer.apply_router_weight_on_input = False
        ref_layer.activation = MoEActivation.SILU
        ref_layer.moe_config = moe_cfg
        ref_layer.global_num_experts = num_experts
        ref_layer.expert_map = None
        ref_layer._expert_routing_tables = lambda: None
        ref_layer.e_score_correction_bias = None
        ref_qm = Mxfp4MoEMethod(moe_cfg)
        ref_layer.quant_method = ref_qm
        with torch.device("cuda"):
            ref_qm.create_weights(
                ref_layer,
                num_experts=num_experts,
                hidden_size=hidden,
                intermediate_size_per_partition=intermediate,
                params_dtype=torch.bfloat16,
                weight_loader=_copy_loader,
            )
        ref_layer.w13_weight.weight_loader(ref_layer.w13_weight, w13_u8, "w13.weight", "w1", 0)
        ref_layer.w13_weight_scale.weight_loader(ref_layer.w13_weight_scale, s13_u8, "w13.scale", "w1", 0)
        ref_layer.w2_weight.weight_loader(ref_layer.w2_weight, w2_u8, "w2.weight", "w2", 0)
        ref_layer.w2_weight_scale.weight_loader(ref_layer.w2_weight_scale, s2_u8, "w2.scale", "w2", 0)
        ref_qm.process_weights_after_loading(ref_layer)
        ref_qm.moe_kernel.fused_experts.declare_kernels()

        x = torch.randn(4, hidden, dtype=torch.bfloat16, device="cuda")
        topk_ids = torch.tensor(
            [[0, 9, 15], [1, 8, 14], [2, 10, 13], [4, 11, 12]],
            dtype=torch.int64,
            device="cuda",
        )
        topk_w = torch.softmax(
            torch.randn(4, topk, dtype=torch.float32, device="cuda"), dim=-1
        )
        from vllm.v1.worker import workspace as _ws

        ws_inited = _ws._manager is None
        if ws_inited:
            _ws.init_workspace_manager(torch.device("cuda"))
        try:
            with linear.provide_mxfp8(linear.cast_mxfp8(x)):
                out_ref = ref_qm.apply(ref_layer, x, topk_w, topk_ids, None, None)
                out_slot = slot_qm.apply(slot_layer, x, topk_w, topk_ids, None, None)
            torch.cuda.synchronize()
            assert torch.allclose(out_ref, out_slot, rtol=1e-2, atol=1e-2) or torch.equal(out_ref, out_slot)
        finally:
            if ws_inited:
                _ws.reset_workspace_manager()
    finally:
        pool.close()
        disk_cache.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_global_expert_slot_pool_multi_layer_and_nowait(tmp_path: Path):
    from spark_ds41.expert_slots import GlobalExpertSlotPool
    from spark_ds41.tilelang import linear

    hidden = 256
    intermediate = 128
    topk = 4
    total_slots = 26  # Intentionally > num_experts (16) to test global slot_map!

    # Two 16-expert target layers and one 8-expert DSpark-like nowait layer.
    w_l0 = _make_random_weights(16, hidden, intermediate, seed=201)
    w_l1 = _make_random_weights(16, hidden, intermediate, seed=202)
    w_dr = _make_random_weights(8, hidden, intermediate, seed=203)

    ref_plan16 = MoeExpertsV41Plan(
        16, topk, hidden, intermediate, swiglu_limit=7.0, out_dtype=torch.bfloat16
    )
    ref_plan8 = MoeExpertsV41Plan(
        8, topk, hidden, intermediate, swiglu_limit=7.0, out_dtype=torch.bfloat16
    )
    pool_plan16 = MoeExpertsV41Plan(
        16,
        topk,
        hidden,
        intermediate,
        swiglu_limit=7.0,
        out_dtype=torch.bfloat16,
        num_slots=total_slots,
        narrow_codes=False,
        slot_map=True,
    )
    pool_plan8 = MoeExpertsV41Plan(
        8,
        topk,
        hidden,
        intermediate,
        swiglu_limit=7.0,
        out_dtype=torch.bfloat16,
        num_slots=total_slots,
        narrow_codes=False,
        slot_map=True,
    )
    for pl in (ref_plan16, ref_plan8, pool_plan16, pool_plan8):
        pl.declare_kernels()

    ref_w0 = ref_plan16.prepare_weights(*w_l0)
    ref_w1 = ref_plan16.prepare_weights(*w_l1)
    ref_wd = ref_plan8.prepare_weights(*w_dr)

    meta16 = ExpertPackMeta.from_plan(pool_plan16)
    meta8 = ExpertPackMeta.from_plan(pool_plan8)

    prep0 = pool_plan16.prepare_weights(*w_l0)
    prep1 = pool_plan16.prepare_weights(*w_l1)
    prepd = pool_plan8.prepare_weights(*w_dr)
    p0 = pack_layer_experts(tmp_path / "pool_l0.bin", meta16, prep0[0], prep0[1])
    p1 = pack_layer_experts(tmp_path / "pool_l1.bin", meta16, prep1[0], prep1[1])
    pd = pack_layer_experts(tmp_path / "pool_dr.bin", meta8, prepd[0], prepd[1])

    pool = GlobalExpertSlotPool(
        meta16,
        total_slots=total_slots,
        half_life_steps=16.0,
        prefill_protect_rows=8,
    )
    try:
        v0 = pool.register_layer(meta=meta16, pack_path=p0, nowait_decode=False)
        v1 = pool.register_layer(meta=meta16, pack_path=p1, nowait_decode=False)
        vd = pool.register_layer(meta=meta8, pack_path=pd, nowait_decode=True)

        v0.preload_experts_from_disk([0, 1, 2, 3])
        v1.preload_experts_from_disk([0, 1, 2, 3])
        vd.preload_experts_from_disk([0, 1])

        rows = 4
        x_bf16 = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
        x_q = linear.cast_mxfp8(x_bf16)
        ids0 = torch.tensor(
            [[0, 1, 10, 11], [2, 12, 3, 13], [1, 10, 14, 15], [-1, -1, -1, -1]],
            dtype=torch.int64,
            device="cuda",
        )
        ids1 = torch.tensor(
            [[0, 5, 6, 7], [1, 8, 9, 10], [2, 11, 12, 13], [-1, -1, -1, -1]],
            dtype=torch.int64,
            device="cuda",
        )
        tw = torch.softmax(
            torch.randn(rows, topk, dtype=torch.float32, device="cuda"), dim=-1
        )
        shared = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")

        out_ref0 = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        out_pool0 = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        ref_plan16.run(x_q, ids0, tw, ref_w0, out_ref0, shared=shared)
        v0.run(pool_plan16, x_q, ids0, tw, out_pool0, shared=shared)
        torch.cuda.synchronize()
        assert torch.equal(out_ref0[:3], out_pool0[:3])

        out_ref1 = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        out_pool1 = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        ref_plan16.run(x_q, ids1, tw, ref_w1, out_ref1, shared=shared)
        v1.run(pool_plan16, x_q, ids1, tw, out_pool1, shared=shared)
        torch.cuda.synchronize()
        assert torch.equal(out_ref1[:3], out_pool1[:3])

        # Nowait draft layer: [0, 1] resident, [4, 5] cold -> masks [4, 5] to -1
        # on first call while queueing background fetch, then matches full [0, 1, 4, 5]
        # once background fetch lands!
        ids_d = torch.tensor(
            [[0, 1, 4, 5], [0, 1, 4, 5], [-1, -1, -1, -1], [-1, -1, -1, -1]],
            dtype=torch.int64,
            device="cuda",
        )
        ids_d_hit_only = torch.tensor(
            [[0, 1, -1, -1], [0, 1, -1, -1], [-1, -1, -1, -1], [-1, -1, -1, -1]],
            dtype=torch.int64,
            device="cuda",
        )
        out_ref_d_partial = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        out_pool_d1 = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        ref_plan8.run(x_q, ids_d_hit_only, tw, ref_wd, out_ref_d_partial, shared=shared)
        vd.run(pool_plan8, x_q, ids_d, tw, out_pool_d1, shared=shared)
        torch.cuda.synchronize()
        assert torch.equal(out_ref_d_partial[:2], out_pool_d1[:2])

        # Wait for background reads to complete, then verify full bit-exactness!
        for bg_slot in list(pool.bg_inflight_map.values()):
            pool.wait_slot_ready(bg_slot)
        pool.poll_completed_bg()

        out_ref_d_full = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        out_pool_d2 = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        ref_plan8.run(x_q, ids_d, tw, ref_wd, out_ref_d_full, shared=shared)
        vd.run(pool_plan8, x_q, ids_d, tw, out_pool_d2, shared=shared)
        torch.cuda.synchronize()
        assert torch.equal(out_ref_d_full[:2], out_pool_d2[:2])
    finally:
        pool.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_global_expert_slot_pool_lfu_resists_outlier_thrashing_and_nowait_cudagraph(
    tmp_path: Path,
):
    from spark_ds41.expert_slots import GlobalExpertSlotPool
    from spark_ds41.tilelang import linear

    hidden = 256
    intermediate = 128
    topk = 2
    total_slots = 12

    w_l0 = _make_random_weights(16, hidden, intermediate, seed=301)
    w_l1 = _make_random_weights(16, hidden, intermediate, seed=302)
    w_dr = _make_random_weights(8, hidden, intermediate, seed=303)

    ref_plan8 = MoeExpertsV41Plan(
        8, topk, hidden, intermediate, swiglu_limit=7.0, out_dtype=torch.bfloat16
    )
    pool_plan16 = MoeExpertsV41Plan(
        16,
        topk,
        hidden,
        intermediate,
        swiglu_limit=7.0,
        out_dtype=torch.bfloat16,
        num_slots=total_slots,
        narrow_codes=False,
        slot_map=True,
    )
    pool_plan8 = MoeExpertsV41Plan(
        8,
        topk,
        hidden,
        intermediate,
        swiglu_limit=7.0,
        out_dtype=torch.bfloat16,
        num_slots=total_slots,
        narrow_codes=False,
        slot_map=True,
    )
    for pl in (ref_plan8, pool_plan16, pool_plan8):
        pl.declare_kernels()

    ref_wd = ref_plan8.prepare_weights(*w_dr)
    meta16 = ExpertPackMeta.from_plan(pool_plan16)
    meta8 = ExpertPackMeta.from_plan(pool_plan8)
    p0 = pack_layer_experts(
        tmp_path / "lfu_l0.bin", meta16, *pool_plan16.prepare_weights(*w_l0)
    )
    p1 = pack_layer_experts(
        tmp_path / "lfu_l1.bin", meta16, *pool_plan16.prepare_weights(*w_l1)
    )
    pd = pack_layer_experts(
        tmp_path / "lfu_dr.bin", meta8, *pool_plan8.prepare_weights(*w_dr)
    )

    pool = GlobalExpertSlotPool(
        meta16,
        total_slots=total_slots,
        half_life_steps=16.0,
        prefill_protect_rows=8,
    )
    try:
        v0 = pool.register_layer(meta=meta16, pack_path=p0, nowait_decode=False)
        v1 = pool.register_layer(meta=meta16, pack_path=p1, nowait_decode=False)
        vd = pool.register_layer(meta=meta8, pack_path=pd, nowait_decode=True)

        v0.preload_experts_from_disk([0, 1, 2])
        v1.preload_experts_from_disk([0, 1, 2])
        vd.preload_experts_from_disk([0, 1])

        rows = 2
        x_bf16 = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
        x_q = linear.cast_mxfp8(x_bf16)
        tw = torch.softmax(
            torch.randn(rows, topk, dtype=torch.float32, device="cuda"), dim=-1
        )
        out_buf = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")

        # 1) Warm working-set experts [0, 1] on v0 and v1 twice, then stream
        #    12 single-use cold outliers [4..15] through v0. Working-set experts
        #    [0, 1] on BOTH v0 and v1 plus vd's [0, 1] must remain resident!
        warm_ids = torch.tensor([[0, 1], [0, 1]], dtype=torch.int32, device="cuda")
        for _ in range(2):
            v0.run(pool_plan16, x_q, warm_ids, tw, out_buf)
            v1.run(pool_plan16, x_q, warm_ids, tw, out_buf)

        for outlier in range(4, 16):
            ids_mix = torch.tensor(
                [[0, 1], [outlier, -1]], dtype=torch.int32, device="cuda"
            )
            v0.run(pool_plan16, x_q, ids_mix, tw, out_buf)
            v1.run(pool_plan16, x_q, warm_ids, tw, out_buf)

        assert int(v0.expert_to_slot_np[0]) >= 0
        assert int(v0.expert_to_slot_np[1]) >= 0
        assert int(v1.expert_to_slot_np[0]) >= 0
        assert int(v1.expert_to_slot_np[1]) >= 0
        assert int(vd.expert_to_slot_np[0]) >= 0
        assert int(vd.expert_to_slot_np[1]) >= 0

        # 2) Capture a CUDA graph around vd.run (nowait_decode=True) with [0] resident
        #    and [5] cold, verify partial match, then load [5] into vd and replay the
        #    EXACT SAME captured CUDA graph to verify live zero-copy slot pickup!
        ids_d = torch.tensor([[0, 5], [1, 5]], dtype=torch.int64, device="cuda")
        ids_d_partial = torch.tensor(
            [[0, -1], [1, -1]], dtype=torch.int64, device="cuda"
        )
        ws_bytes = pool_plan8.workspace_specs(rows, ids_d.dtype)
        from spark_ds41.tilelang.moe import workspace_bytes

        ws_d = torch.empty(
            workspace_bytes(ws_bytes), dtype=torch.uint8, device="cuda"
        )
        out_cg = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        # Warmup outside capture
        pool_plan8.run(
            x_q,
            ids_d,
            tw,
            vd.weights,
            out_cg,
            workspace=ws_d,
            expert_to_slot=vd.expert_to_slot_gpu,
        )
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            vd.run(pool_plan8, x_q, ids_d, tw, out_cg, workspace=ws_d)

        out_cg.zero_()
        g.replay()
        out_ref_partial = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        ref_plan8.run(x_q, ids_d_partial, tw, ref_wd, out_ref_partial)
        torch.cuda.synchronize()
        assert torch.equal(out_cg, out_ref_partial)

        # Now load expert 5 into vd without recapturing the CUDA graph and replay!
        vd.preload_experts_from_disk([0, 1, 5])
        out_cg.zero_()
        g.replay()
        out_ref_full = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        ref_plan8.run(x_q, ids_d, tw, ref_wd, out_ref_full)
        torch.cuda.synchronize()
        assert torch.equal(out_cg, out_ref_full)
    finally:
        pool.close()


def test_global_pool_lru_window_and_captured_nowait_bg_warming(tmp_path: Path):
    from spark_ds41.expert_slots import GlobalExpertSlotPool, RouterLookaheadPredictor
    from spark_ds41.tilelang import linear
    from spark_ds41.tilelang.moe import MoeExpertsV41Plan, workspace_bytes

    hidden = 256
    intermediate = 128
    topk = 2
    total_slots = 24

    w_l0 = _make_random_weights(32, hidden, intermediate, seed=401)
    w_dr = _make_random_weights(8, hidden, intermediate, seed=402)

    ref_plan8 = MoeExpertsV41Plan(
        8, topk, hidden, intermediate, swiglu_limit=7.0, out_dtype=torch.bfloat16
    )
    pool_plan32 = MoeExpertsV41Plan(
        32,
        topk,
        hidden,
        intermediate,
        swiglu_limit=7.0,
        out_dtype=torch.bfloat16,
        num_slots=total_slots,
        narrow_codes=False,
        slot_map=True,
    )
    pool_plan8 = MoeExpertsV41Plan(
        8,
        topk,
        hidden,
        intermediate,
        swiglu_limit=7.0,
        out_dtype=torch.bfloat16,
        num_slots=total_slots,
        narrow_codes=False,
        slot_map=True,
    )
    for pl in (ref_plan8, pool_plan32, pool_plan8):
        pl.declare_kernels()

    ref_wd = ref_plan8.prepare_weights(*w_dr)
    meta32 = ExpertPackMeta.from_plan(pool_plan32)
    meta8 = ExpertPackMeta.from_plan(pool_plan8)
    p0 = pack_layer_experts(
        tmp_path / "lru_l0.bin", meta32, *pool_plan32.prepare_weights(*w_l0)
    )
    pd = pack_layer_experts(
        tmp_path / "lru_dr.bin", meta8, *pool_plan8.prepare_weights(*w_dr)
    )

    # 1) Verify RouterLookaheadPredictor.predict_ranked_experts interleaves by rank
    #    (including non-zero e_score_correction_bias on the fused async Triton path).
    gate_w = torch.zeros((8, hidden), dtype=torch.bfloat16, device="cuda")
    gate_w[5, 0] = 10.0  # row 0 rank 0 -> 5 (even though 5 > 2!)
    gate_w[2, 0] = 4.0   # row 0 rank 1 -> 2
    gate_w[6, 1] = 9.0   # row 1 rank 0 -> 6
    gate_w[1, 1] = 3.0   # row 1 rank 1 -> 1
    bias_corr = torch.zeros((8,), dtype=torch.float32, device="cuda")
    bias_corr[7] = 0.01
    pred = RouterLookaheadPredictor(gate_w, bias_corr, top_k=2)
    h_in = torch.zeros((2, hidden), dtype=torch.bfloat16, device="cuda")
    h_in[0, 0] = 1.0
    h_in[1, 1] = 1.0
    ranked = pred.predict_ranked_experts(h_in)
    assert ranked[:4] == [5, 6, 2, 1]

    # 2) Verify 50% LRU window evicts unhit boot-preloaded slots (slot_last_call=0)
    #    before recently demanded 1-hit MRU working-set slots, AND captured CUDA graph
    #    replay on vd (nowait_decode=True) automatically background-warms cold experts!
    pool = GlobalExpertSlotPool(
        meta32,
        total_slots=total_slots,
        half_life_steps=32.0,
        prefill_protect_rows=8,
    )
    try:
        v0 = pool.register_layer(meta=meta32, pack_path=p0, nowait_decode=False)
        vd = pool.register_layer(meta=meta8, pack_path=pd, nowait_decode=True)

        # Fill all 24 slots at boot: 22 on v0 ([0..21]) and 2 on vd ([0, 1]).
        v0.preload_experts_from_disk(list(range(22)))
        vd.preload_experts_from_disk([0, 1])
        assert len(pool._free_slots) == 0

        rows = 2
        x_bf16 = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
        x_q = linear.cast_mxfp8(x_bf16)
        tw = torch.softmax(
            torch.randn(rows, topk, dtype=torch.float32, device="cuda"), dim=-1
        )
        out_buf = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")

        # Demand 8 new cold experts [22..29] one step at a time on v0; all 8 must stay
        # resident in the MRU half by evicting unhit boot slots from [0..21]!
        for e_new in range(22, 30):
            ids_step = torch.tensor(
                [[e_new, -1], [e_new, -1]], dtype=torch.int32, device="cuda"
            )
            v0.run(pool_plan32, x_q, ids_step, tw, out_buf)
        for e_new in range(22, 30):
            assert int(v0.expert_to_slot_np[e_new]) >= 0

        # Capture a Full CUDA graph around vd.run selecting cold expert 6 alongside 0 & 1.
        ids_d = torch.tensor([[0, 6], [1, 6]], dtype=torch.int64, device="cuda")
        ws_d = torch.empty(
            workspace_bytes(pool_plan8.workspace_specs(rows, ids_d.dtype)),
            dtype=torch.uint8,
            device="cuda",
        )
        out_cg = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        pool_plan8.run(
            x_q,
            ids_d,
            tw,
            vd.weights,
            out_cg,
            workspace=ws_d,
            expert_to_slot=vd.expert_to_slot_gpu,
        )
        torch.cuda.synchronize()
        assert int(vd.expert_to_slot_np[6]) < 0

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            vd.run(pool_plan8, x_q, ids_d, tw, out_cg, workspace=ws_d)

        # Replay captured graph -> notify pool -> target layer v0.run drains & submits bg read!
        g.replay()
        pool.notify_nowait_graph_replay(rows)
        ids_v0 = torch.tensor([[22, 23], [24, 25]], dtype=torch.int32, device="cuda")
        v0.run(pool_plan32, x_q, ids_v0, tw, out_buf)
        for _, bg_slot in list(pool.bg_inflight_map.items()):
            pool.wait_slot_ready(bg_slot)
        pool.poll_completed_bg()

        # Expert 6 on vd was warmed automatically in the background from the captured graph,
        # promoted out of probationary state upon completion, and survives subsequent target
        # cold-miss eviction on v0!
        warm_slot_6 = int(vd.expert_to_slot_np[6])
        assert warm_slot_6 >= 0
        assert not bool(pool.slot_probationary[warm_slot_6])
        assert int(pool.slot_last_call[warm_slot_6]) > 0
        ids_v0_miss = torch.tensor([[30, -1], [31, -1]], dtype=torch.int32, device="cuda")
        v0.run(pool_plan32, x_q, ids_v0_miss, tw, out_buf)
        assert int(vd.expert_to_slot_np[6]) == warm_slot_6

        out_cg.zero_()
        g.replay()
        out_ref_full = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        ref_plan8.run(x_q, ids_d, tw, ref_wd, out_ref_full)
        torch.cuda.synchronize()
        assert torch.equal(out_cg, out_ref_full)
    finally:
        pool.close()


def test_pool_bounded_meta_staging_backpressure_bit_exact(tmp_path):
    """Verify GlobalExpertSlotPool with meta_staging_slots << batch size reaps CQEs
    and recycles staging slots without collision across concurrent bg + demand reads."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    from spark_ds41.expert_slots import GlobalExpertSlotPool
    from spark_ds41.tilelang import linear, moe

    torch.manual_seed(911)
    hidden, inter, topk = 256, 128, 2
    num_experts = 24
    total_slots = 20
    w_raw = _make_random_weights(num_experts, hidden, inter, seed=911)

    ref_plan = moe.MoeExpertsV41Plan(
        num_experts,
        topk,
        hidden,
        inter,
        narrow_codes=False,
        slot_map=False,
    )
    pool_plan = moe.MoeExpertsV41Plan(
        num_experts,
        topk,
        hidden,
        inter,
        num_slots=total_slots,
        narrow_codes=False,
        slot_map=True,
    )
    ref_plan.declare_kernels()
    pool_plan.declare_kernels()

    ref_w = ref_plan.prepare_weights(*w_raw)
    meta = ExpertPackMeta.from_plan(pool_plan)
    pack_p = pack_layer_experts(
        tmp_path / "bounded_meta.bin", meta, *pool_plan.prepare_weights(*w_raw)
    )

    pool = GlobalExpertSlotPool(
        meta,
        total_slots=total_slots,
        half_life_steps=32.0,
        prefill_protect_rows=8,
        meta_staging_slots=3,
    )
    try:
        assert pool._meta_staging_slots == 3
        v = pool.register_layer(meta=meta, pack_path=pack_p, nowait_decode=False)
        # Queue 3 background reads (exhausting all 3 meta staging slots), then immediately
        # demand-load 12 distinct experts (4x staging capacity!) in a single step.
        v.prefetch_async([0, 1, 2], max_prefetch=3)
        rows = 8
        x_bf16 = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
        x_q = linear.cast_mxfp8(x_bf16)
        ids = torch.arange(3, 3 + rows * topk, dtype=torch.int32, device="cuda").view(
            rows, topk
        )
        tw = torch.softmax(
            torch.randn(rows, topk, dtype=torch.float32, device="cuda"), dim=-1
        )
        out_pool = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        out_ref = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        v.run(pool_plan, x_q, ids, tw, out_pool)
        ref_plan.run(x_q, ids, tw, ref_w, out_ref)
        torch.cuda.synchronize()
        assert torch.equal(out_pool, out_ref)
    finally:
        pool.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pool_prefill_wave_overlap_and_fair_share_retention_bit_exact(tmp_path: Path):
    from spark_ds41.expert_slots.cache import GlobalExpertSlotPool
    from spark_ds41.tilelang import linear, moe

    num_experts = 64
    total_slots = 32
    topk = 4
    hidden = 256
    inter = 128

    w0_raw = _make_random_weights(num_experts, hidden, inter, seed=7101)
    w1_raw = _make_random_weights(num_experts, hidden, inter, seed=7102)

    ref_plan = moe.MoeExpertsV41Plan(
        num_experts, topk, hidden, inter, narrow_codes=False, slot_map=False
    )
    pool_plan = moe.MoeExpertsV41Plan(
        num_experts,
        topk,
        hidden,
        inter,
        num_slots=total_slots,
        narrow_codes=False,
        slot_map=True,
    )
    ref_plan.declare_kernels()
    pool_plan.declare_kernels()

    ref_w0 = ref_plan.prepare_weights(*w0_raw)
    ref_w1 = ref_plan.prepare_weights(*w1_raw)
    meta = ExpertPackMeta.from_plan(pool_plan)
    pack0 = pack_layer_experts(
        tmp_path / "prefill_l0.bin", meta, *pool_plan.prepare_weights(*w0_raw)
    )
    pack1 = pack_layer_experts(
        tmp_path / "prefill_l1.bin", meta, *pool_plan.prepare_weights(*w1_raw)
    )

    pool = GlobalExpertSlotPool(
        meta,
        total_slots=total_slots,
        half_life_steps=32.0,
        prefill_protect_rows=8,
    )
    try:
        v0 = pool.register_layer(meta=meta, pack_path=pack0, nowait_decode=False)
        v1 = pool.register_layer(meta=meta, pack_path=pack1, nowait_decode=False)
        v0.preload_experts_from_disk(list(range(16)))
        v1.preload_experts_from_disk(list(range(16)))
        # Promote v1's preloaded experts with one decode hit step so they represent
        # active decode working-set slots.
        for s in range(total_slots):
            if pool.slot_owner_layer[s] == 1:
                v1.expert_scores[int(pool.slot_owner_expert[s])] = 2.0
                pool.slot_score[s] = 2.0

        rows = 32
        plan_nbytes = moe.workspace_bytes(
            pool_plan.workspace_specs(rows, torch.int32)
        )
        ws_total = (plan_nbytes + 255) // 256 * 256 + rows * topk * hidden * 2
        ws = torch.empty(ws_total, dtype=torch.uint8, device="cuda")

        x_bf16 = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
        x_q = linear.cast_mxfp8(x_bf16)
        ids = (
            torch.arange(rows * topk, dtype=torch.int32, device="cuda") % num_experts
        ).view(rows, topk)
        tw = torch.softmax(
            torch.randn(rows, topk, dtype=torch.float32, device="cuda"), dim=-1
        )
        shared = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")

        out_p0 = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        out_r0 = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        v0.run(pool_plan, x_q, ids, tw, out_p0, workspace=ws, shared=shared)
        ref_plan.run(x_q, ids, tw, ref_w0, out_r0, shared=shared)
        torch.cuda.synchronize()
        assert torch.equal(out_p0, out_r0)

        # Layer 0 streaming all 64 experts must not wipe out Layer 1's active slots.
        v1_retained = int((pool.slot_owner_layer == 1).sum())
        assert v1_retained >= 8, f"expected >= 8 retained slots in v1, got {v1_retained}"

        out_p1 = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        out_r1 = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        v1.run(pool_plan, x_q, ids, tw, out_p1, workspace=ws, shared=shared)
        ref_plan.run(x_q, ids, tw, ref_w1, out_r1, shared=shared)
        torch.cuda.synchronize()
        assert torch.equal(out_p1, out_r1)
    finally:
        pool.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pool_prefill_current_chunk_recency_prevents_cross_layer_ping_pong(
    tmp_path: Path,
):
    from spark_ds41.expert_slots.cache import GlobalExpertSlotPool
    from spark_ds41.tilelang import linear, moe

    num_experts = 16
    total_slots = 32  # 4 layers x 8 slots fair share
    topk = 2
    hidden = 256
    inter = 128

    pool_plan = moe.MoeExpertsV41Plan(
        num_experts,
        topk,
        hidden,
        inter,
        num_slots=total_slots,
        narrow_codes=False,
        slot_map=True,
    )
    pool_plan.declare_kernels()
    meta = ExpertPackMeta.from_plan(pool_plan)

    packs = []
    for lid in range(4):
        w_raw = _make_random_weights(num_experts, hidden, inter, seed=8200 + lid)
        packs.append(
            pack_layer_experts(
                tmp_path / f"pp_l{lid}.bin",
                meta,
                *pool_plan.prepare_weights(*w_raw),
            )
        )

    pool = GlobalExpertSlotPool(
        meta,
        total_slots=total_slots,
        half_life_steps=32.0,
        prefill_protect_rows=8,
    )
    try:
        views = [
            pool.register_layer(meta=meta, pack_path=p, nowait_decode=False)
            for p in packs
        ]
        # Warm all 32 slots across the 4 layers with prior decode traffic (score >= 1.0).
        for lid, vw in enumerate(views):
            vw.preload_experts_from_disk(list(range(8)))
        for s in range(total_slots):
            lid = int(pool.slot_owner_layer[s])
            exp = int(pool.slot_owner_expert[s])
            views[lid].expert_scores[exp] = 2.0
            pool.slot_score[s] = 2.0
            pool.slot_last_call[s] = 1
        pool.call_counter = 100

        # Now run a 2-chunk prefill (rows=16 > prefill_protect_rows=8) that touches
        # 4 resident experts (0..3) + 2 cold experts (8, 9) in every layer (6 <= 8 fair share).
        rows = 16
        x_bf16 = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
        x_q = linear.cast_mxfp8(x_bf16)
        active = torch.tensor([0, 1, 2, 3, 8, 9], dtype=torch.int32, device="cuda")
        ids = active[
            torch.arange(rows * topk, device="cuda") % active.numel()
        ].view(rows, topk)
        tw = torch.softmax(
            torch.randn(rows, topk, dtype=torch.float32, device="cuda"), dim=-1
        )
        out = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")

        # Chunk 1 loads cold experts (8, 9) in each layer without Layer L+1 evicting Layer L's!
        for vw in views:
            vw.run(pool_plan, x_q, ids, tw, out)
        torch.cuda.synchronize()
        misses_after_chunk1 = sum(vw.misses for vw in views)
        assert misses_after_chunk1 == 8  # 2 cold experts x 4 layers

        # Chunk 2 with the exact same working set must suffer ZERO ping-pong misses!
        for vw in views:
            vw.run(pool_plan, x_q, ids, tw, out)
        torch.cuda.synchronize()
        misses_after_chunk2 = sum(vw.misses for vw in views)
        assert misses_after_chunk2 == misses_after_chunk1
    finally:
        pool.close()


@pytest.mark.parametrize("intermediate, world_size", [(2304, 1), (1152, 2)])
def test_v2_1bit_csr_slot_cache_and_pool_roundtrip_bit_exact(
    tmp_path: Path, intermediate: int, world_size: int
):
    """Architecture-A v2 1-bit + resident CSR slot-map round-trip at TP1/TP2:
    Boot 1 chunked pack + v2 CSR trailer, 1-byte CSR corruption detection +
    transparent rebuild, and Boot 2 GlobalExpertSlotPool with
    defer_allocation=True match the dense 1-bit reference at 0-ULP."""
    from spark_ds41.expert_slots.cache import (
        PACK_VERSION,
        read_and_validate_pack_header,
    )

    num_experts = 24
    num_slots = 16
    topk = 6
    hidden = 5120

    w13, s13, w2, s2 = _make_random_weights(
        num_experts, hidden, intermediate, seed=700 + intermediate
    )
    ref_plan = MoeExpertsV41Plan(
        num_experts,
        topk,
        hidden,
        intermediate,
        swiglu_limit=10.0,
        out_dtype=torch.bfloat16,
        slot_map=False,
        narrow_codes=True,
        world_size=world_size,
    )
    ref_plan.declare_kernels()
    ref_weights = ref_plan.prepare_weights(w13, s13, w2, s2)

    slot_plan = MoeExpertsV41Plan(
        num_experts,
        topk,
        hidden,
        intermediate,
        swiglu_limit=10.0,
        out_dtype=torch.bfloat16,
        slot_map=True,
        narrow_codes=True,
        world_size=world_size,
    )
    slot_plan.declare_kernels()
    meta = ExpertPackMeta.from_plan(slot_plan)
    assert meta.narrow_codes is True

    disk = ExpertDiskCache(tmp_path, chunk_experts=8, min_free_bytes=0)
    layer_name = f"layer0_tp{world_size}"
    pool = _pool(meta, num_slots)
    disk.build_or_load_pooled_layer(
        pool,
        layer_name,
        meta,
        slot_plan,
        w13.cpu(),
        s13.cpu(),
        w2.cpu(),
        s2.cpu(),
    )
    pool.close()

    pack_path = tmp_path / f"{layer_name}.bin"
    ok_h, reason_h, hdr = read_and_validate_pack_header(pack_path, meta)
    assert ok_h, reason_h
    assert hdr["version"] == PACK_VERSION
    assert hdr["csr_offset"] > 0 and hdr["csr_bytes"] > 0

    # Flip 1 byte in CSR trailer and confirm spot-check catches it + rebuilds cleanly.
    with open(pack_path, "r+b") as f:
        f.seek(hdr["csr_offset"] + 8)
        orig_b = f.read(1)
        f.seek(hdr["csr_offset"] + 8)
        f.write(bytes([orig_b[0] ^ 0xFF]))
    ok_bad, reason_bad, _ = verify_spot_experts(
        pack_path,
        meta,
        slot_plan,
        w13.cpu(),
        s13.cpu(),
        w2.cpu(),
        s2.cpu(),
        rng_seed=7,
    )
    assert not ok_bad and "CSR" in reason_bad

    pool = _pool(meta, num_slots)
    disk.build_or_load_pooled_layer(
        pool,
        layer_name,
        meta,
        slot_plan,
        w13.cpu(),
        s13.cpu(),
        w2.cpu(),
        s2.cpu(),
    )
    pool.close()

    # Boot 2: GlobalExpertSlotPool with defer_allocation=True loads CSR before callbacks.
    pool = GlobalExpertSlotPool(
        meta,
        total_slots=num_slots,
        defer_allocation=True,
        tp_size=world_size,
    )
    cb_saw_csr: list[bool] = []
    view = pool.register_layer(meta=meta, pack_path=pack_path)
    pool.add_on_allocated_callback(
        lambda: cb_saw_csr.append(
            view.w13_exc_ptr is not None and view.w2_exc_ptr is not None
        )
    )
    pool.finalize_allocation()
    assert cb_saw_csr == [True]
    try:
        gen = torch.Generator(device="cuda").manual_seed(950 + intermediate)
        for rows in (1, 2, 128):
            x_q = linear.cast_mxfp8(
                (torch.randn((rows, hidden), generator=gen, device="cuda") * 0.5).bfloat16()
            )
            sh = (torch.randn((rows, hidden), generator=gen, device="cuda") * 0.1).bfloat16()
            ids = (
                torch.rand((rows, num_experts), generator=gen, device="cuda")
                .topk(topk, dim=-1)
                .indices.to(torch.int32)
            )
            tw = torch.softmax(
                torch.randn((rows, topk), generator=gen, device="cuda"), dim=-1
            )
            ref_out = torch.empty((rows, hidden), dtype=torch.bfloat16, device="cuda")
            ref_plan.run(x_q, ids, tw, ref_weights, ref_out, shared=sh)
            got_out = torch.empty((rows, hidden), dtype=torch.bfloat16, device="cuda")
            view.run(slot_plan, x_q, ids, tw, got_out, shared=sh)
            torch.cuda.synchronize()
            assert torch.equal(ref_out.view(torch.int16), got_out.view(torch.int16))
    finally:
        pool.close()


def test_a_layer_starts_before_its_routes_are_known(tmp_path: Path, monkeypatch):
    """The first kernels of a layer count if every routed expert was in memory at their launch.
    Otherwise the layer is computed again, with the same bits as without them."""
    num_experts, topk, hidden, intermediate = 12, 2, 5120, 2304
    weights = _make_random_weights(num_experts, hidden, intermediate, seed=77)
    sizes = dict(swiglu_limit=10.0, out_dtype=torch.bfloat16, narrow_codes=True, world_size=1)
    ref_plan = MoeExpertsV41Plan(num_experts, topk, hidden, intermediate, slot_map=False, **sizes)
    plan = MoeExpertsV41Plan(num_experts, topk, hidden, intermediate, slot_map=True, **sizes)
    ref_plan.declare_kernels()
    plan.declare_kernels()
    ref_weights = ref_plan.prepare_weights(*weights)
    meta = ExpertPackMeta.from_plan(plan)
    pool = _pool(meta, 10)
    disk = ExpertDiskCache(tmp_path, chunk_experts=8, min_free_bytes=0)
    view = disk.build_or_load_pooled_layer(
        pool, "layer0", meta, plan, *(w.cpu() for w in weights)
    )
    try:
        order = []

        def note(name):
            call = getattr(plan, name)

            def noted(*args, **kwargs):
                order.append(name)
                return call(*args, **kwargs)

            monkeypatch.setattr(plan, name, noted)

        for name in ("start_decode", "finish_decode", "run", "run_routed"):
            note(name)

        def check(routes, want):
            rows = len(routes)
            ids = torch.tensor(routes, dtype=torch.int32, device="cuda")
            x = linear.cast_mxfp8((torch.randn(rows, hidden, device="cuda") * 0.5).bfloat16())
            shared = (torch.randn(rows, hidden, device="cuda") * 0.1).bfloat16()
            share = torch.softmax(torch.randn(rows, topk, device="cuda"), dim=-1)
            got, ref = (torch.empty_like(shared) for _ in range(2))
            order.clear()
            view.run(plan, x, ids, share, got, shared=lambda: shared)
            assert order == want
            ref_plan.run(x, ids, share, ref_weights, ref, shared=shared)
            torch.cuda.synchronize()
            assert torch.equal(got, ref)

        view.preload_experts_from_disk(range(8))
        ahead = ["start_decode", "finish_decode"]
        for rows in (1, 2, 3, 5):  # one, two and more rows have kernels of their own
            check([[r, r + 1] for r in range(rows)], ahead)
        check([[-1, -1], [4, 0], [-1, -1]], ahead)
        check([[0, 8], [1, 2], [3, 4]], ["start_decode", "run_routed", "run_routed"])
        check([[8, 0], [2, 1], [4, 3]], ahead)
        check([[9, 10], [10, 9], [9, 10]], ["start_decode", "run", "run_routed"])

        # A guess that lands behind the launch: in memory for the thread, not for the kernels.
        slot, poll, polls = int(view.expert_to_slot_np[9]), pool.poll_completed_bg, []

        def land():
            polls.append(1)
            view.expert_to_slot_np[9] = -1 if len(polls) == 1 else slot
            return poll() + (len(polls) == 2)

        monkeypatch.setattr(pool, "poll_completed_bg", land)
        check([[9, 10], [10, 9], [9, 10]], ["start_decode", "run"])
        assert len(polls) >= 2 and view.expert_to_slot_np[9] == slot
    finally:
        pool.close()
