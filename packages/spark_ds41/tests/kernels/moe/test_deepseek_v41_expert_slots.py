# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the zero-copy ``pin_memory`` + ``io_uring`` (``READ_FIXED``) MoE expert slot cache."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from spark_ds41.expert_slots import (
    DEFAULT_PIN_ALIGN,
    MIN_FREE_DISK_BYTES,
    PACK_HEADER_BYTES,
    PAGE_BYTES,
    CountDecayLFU,
    ExpertDiskCache,
    ExpertPackMeta,
    ExpertSlotCache,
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


def test_zero_copy_pinned_allocation_and_alignment():
    host, cuda = alloc_pinned_aligned((1024, 128), torch.uint16)
    assert host.data_ptr() == cuda.data_ptr()
    assert host.data_ptr() % DEFAULT_PIN_ALIGN == 0
    assert cuda.is_cuda

    host.fill_(0x1234)
    doubled = (cuda.to(torch.int32) * 2).cpu()
    assert torch.all(doubled == 0x2468)


def test_count_decay_lfu_replacement_and_cold_prefill_protection():
    lfu = CountDecayLFU(
        num_experts=16,
        num_slots=8,
        static_slots=4,
        half_life_steps=16.0,
        hot_threshold=1.5,
    )
    # Static slots 0..3 are permanently pinned to experts 0..3.
    # Dynamic slots 4..7 hold experts 4..7.
    # Warm experts 4, 5, 6 as decode-hot; leave expert 7 cold.
    for _ in range(4):
        lfu.record_step([0, 4, 5, 6], is_prefill=False)

    # A demand miss for expert 8 must evict slot 7 (lowest decayed score).
    slot8 = lfu.allocate_dynamic_slot(8, protected_experts={0, 4, 5, 6, 8})
    assert slot8 == 7
    assert lfu.expert_to_slot[7] == -1
    assert lfu.expert_to_slot[8] == 7

    # During a cold prefill step, decode-hot slots (4, 5, 6 with score > 1.5)
    # are protected while slot 7 (holding cold expert 8) is chosen first.
    slot9 = lfu.allocate_dynamic_slot(
        9, protected_experts={0, 9}, is_prefill=True
    )
    assert slot9 == 7
    assert lfu.expert_to_slot[4] == 4
    assert lfu.expert_to_slot[5] == 5
    assert lfu.expert_to_slot[6] == 6


@pytest.mark.parametrize("intermediate", [128, 192])
def test_pack_and_role_major_io_uring_read_fixed_bit_exact(
    tmp_path: Path, intermediate: int
):
    num_experts = 16
    num_slots = 12
    static_slots = 6
    topk = 4
    hidden = 256

    w13, s13, w2, s2 = _make_random_weights(
        num_experts, hidden, intermediate, seed=101 + intermediate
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
    )
    slot_plan.declare_kernels()
    slot_prepared_all = slot_plan.prepare_weights(w13, s13, w2, s2)

    meta = ExpertPackMeta.from_plan(slot_plan)
    assert meta.w13_tiles_slot_bytes % PAGE_BYTES == 0
    assert meta.w2_tiles_slot_bytes % PAGE_BYTES == 0
    assert meta.expert_stride % PAGE_BYTES == 0

    pack_path = pack_layer_experts(
        tmp_path / f"layer_i{intermediate}.pack",
        meta,
        slot_prepared_all[0],
        slot_prepared_all[1],
    )
    cache = ExpertSlotCache(
        meta,
        pack_path,
        num_slots=num_slots,
        static_slots=static_slots,
        prefill_protect_rows=8,
    )
    try:
        rstats = cache.reader_stats()
        assert rstats["buffers_registered"] is True

        # 1. Decode step hitting both static (0..5) and cold (10..15) experts.
        rows = 5
        x_bf16 = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
        x_q = linear.cast_mxfp8(x_bf16)
        topk_ids = torch.tensor(
            [
                [0, 1, 10, 11],
                [2, 12, 13, 3],
                [4, 5, 14, 15],
                [10, 12, 14, 0],
                [11, 13, 15, 1],
            ],
            dtype=torch.int64,
            device="cuda",
        )
        topk_w = torch.softmax(
            torch.randn(rows, topk, dtype=torch.float32, device="cuda"), dim=-1
        )
        shared = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")

        out_ref = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        out_slot = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")

        ref_plan.run(x_q, topk_ids, topk_w, ref_weights, out_ref, shared=shared)
        cache.run(slot_plan, x_q, topk_ids, topk_w, out_slot, shared=shared)
        torch.cuda.synchronize()

        assert torch.equal(out_ref, out_slot)
        assert cache.misses == 4
        misses_after_first = cache.misses

        # 2. Repeat the same step: all 6 cold experts are now resident in dynamic
        # slots (only 4 dynamic slots exist, so 2 will miss and 4 will hit).
        out_slot2 = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        cache.run(slot_plan, x_q, topk_ids, topk_w, out_slot2, shared=shared)
        torch.cuda.synchronize()
        assert torch.equal(out_ref, out_slot2)
        assert cache.misses == misses_after_first

        # 3. Cross-layer router lookahead prefetch test.
        gate_w = torch.randn(num_experts, hidden, dtype=torch.bfloat16, device="cuda")
        gate_b = torch.zeros(num_experts, dtype=torch.float32, device="cuda")
        predictor = RouterLookaheadPredictor(gate_w, gate_b, top_k=topk)
        pred_ids = predictor.predict_experts(x_bf16[:2])
        cache.prefetch_async(pred_ids)
        # Immediately run with those predicted experts.
        pred_tensor = torch.tensor(
            [pred_ids[:topk]], dtype=torch.int64, device="cuda"
        )
        w_pred = torch.full((1, topk), 1.0 / topk, dtype=torch.float32, device="cuda")
        x1_q = linear.cast_mxfp8(x_bf16[:1])
        out_ref_la = torch.empty(1, hidden, dtype=torch.bfloat16, device="cuda")
        out_slot_la = torch.empty(1, hidden, dtype=torch.bfloat16, device="cuda")
        ref_plan.run(x1_q, pred_tensor, w_pred, ref_weights, out_ref_la)
        cache.run(slot_plan, x1_q, pred_tensor, w_pred, out_slot_la)
        torch.cuda.synchronize()
        assert torch.equal(out_ref_la, out_slot_la)

        # 4. Multi-window prefill batch (>512 routes, multi-CTA dispatch) touching
        # all 16 experts when only 4 dynamic slots exist.
        p_rows = 140  # 140 * 4 = 560 routes (> _CHUNK=512)
        xp_bf16 = torch.randn(p_rows, hidden, dtype=torch.bfloat16, device="cuda")
        xp_q = linear.cast_mxfp8(xp_bf16)
        p_ids = (
            torch.arange(p_rows * topk, dtype=torch.int64, device="cuda").view(
                p_rows, topk
            )
            % num_experts
        )
        p_w = torch.softmax(
            torch.randn(p_rows, topk, dtype=torch.float32, device="cuda"), dim=-1
        )
        out_ref_p = torch.empty(p_rows, hidden, dtype=torch.bfloat16, device="cuda")
        out_slot_p = torch.empty(p_rows, hidden, dtype=torch.bfloat16, device="cuda")
        ref_plan.run(xp_q, p_ids, p_w, ref_weights, out_ref_p)
        # Default expert-centric prefill sweeps each cold expert once and is
        # bit-exact (cache-state and batch invariant) against ref_plan.run.
        cache.run(slot_plan, xp_q, p_ids, p_w, out_slot_p)
        torch.cuda.synchronize()
        assert torch.equal(out_ref_p, out_slot_p)
        assert 1 < cache.prefill_windows <= 4
        # Repeat with the mutated warm cache state to prove cache-order invariance.
        out_slot_p2 = torch.empty(p_rows, hidden, dtype=torch.bfloat16, device="cuda")
        cache.run(slot_plan, xp_q, p_ids, p_w, out_slot_p2)
        torch.cuda.synchronize()
        assert torch.equal(out_ref_p, out_slot_p2)
        # Token-order fallback remains bit-exact when selected.
        cache._expert_centric_prefill = False
        out_slot_tok = torch.empty(p_rows, hidden, dtype=torch.bfloat16, device="cuda")
        cache.run(slot_plan, xp_q, p_ids, p_w, out_slot_tok)
        torch.cuda.synchronize()
        assert torch.equal(out_ref_p, out_slot_tok)
        assert cache.prefill_windows > 4
    finally:
        cache.close()


def test_tilelang_experts_layer_integration_with_slot_cache(tmp_path: Path):
    from spark_ds41.tilelang import moe_experts as tl_moe
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    num_experts = 12
    num_slots = 8
    static_slots = 5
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

    ref_ex, ref_layer = _build_experts(None)
    slot_ex, slot_layer = _build_experts(
        {
            "pack_path": tmp_path / "tl_experts.pack",
            "num_slots": num_slots,
            "static_slots": static_slots,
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
        if slot_ex._slot_cache is not None:
            slot_ex._slot_cache.close()



def test_unread_lookahead_probation_protects_warm_decode_slots(tmp_path: Path):
    num_experts = 16
    num_slots = 8
    static_slots = 4
    topk = 3
    hidden = 256
    intermediate = 128

    w13, s13, w2, s2 = _make_random_weights(
        num_experts, hidden, intermediate, seed=501
    )
    ref_plan = MoeExpertsV41Plan(
        num_experts, topk, hidden, intermediate, swiglu_limit=7.0, out_dtype=torch.bfloat16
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
    )
    slot_plan.declare_kernels()
    slot_prepared_all = slot_plan.prepare_weights(w13, s13, w2, s2)
    meta = ExpertPackMeta.from_plan(slot_plan)
    pack_path = pack_layer_experts(
        tmp_path / "probation.pack", meta, slot_prepared_all[0], slot_prepared_all[1]
    )

    cache = ExpertSlotCache(
        meta, pack_path, num_slots=num_slots, static_slots=static_slots
    )
    try:
        # Warm dynamic experts 4 and 5 across several decode steps; leave 6 and 7 cooler.
        for _ in range(5):
            w_cb = cache.ensure_active([0, 4, 5], is_prefill=False)
            if w_cb is not None:
                w_cb()
        score_4_before = float(cache.lfu.scores[4])
        score_5_before = float(cache.lfu.scores[5])
        assert score_4_before > 2.0 and score_5_before > 2.0

        # Speculatively prefetch cold experts [10, 11]; they must replace the
        # coldest dynamic slots (6 and 7) with probationary=True and score=0.0.
        n_pref = cache.prefetch_async([11, 10])
        assert n_pref == 2
        slot_10 = int(cache.lfu.expert_to_slot[10])
        slot_11 = int(cache.lfu.expert_to_slot[11])
        assert slot_10 in (6, 7) and slot_11 in (6, 7) and slot_10 < slot_11
        assert bool(cache.lfu.probationary[slot_10]) is True
        assert bool(cache.lfu.probationary[slot_11]) is True
        assert float(cache.lfu.scores[10]) == 0.0
        assert float(cache.lfu.scores[11]) == 0.0

        # Router demands [0, 4, 10]: 10 is promoted (lookahead hit), while 11 was
        # mispredicted so its probation is cleared and its score stays 0.0.
        x_bf16 = torch.randn(2, hidden, dtype=torch.bfloat16, device="cuda")
        x_q = linear.cast_mxfp8(x_bf16)
        topk_ids = torch.tensor([[0, 4, 10], [1, 5, 10]], dtype=torch.int64, device="cuda")
        topk_w = torch.softmax(torch.randn(2, topk, dtype=torch.float32, device="cuda"), dim=-1)
        out_ref = torch.empty(2, hidden, dtype=torch.bfloat16, device="cuda")
        out_slot = torch.empty(2, hidden, dtype=torch.bfloat16, device="cuda")

        ref_plan.run(x_q, topk_ids, topk_w, ref_weights, out_ref)
        cache.run(slot_plan, x_q, topk_ids, topk_w, out_slot)
        torch.cuda.synchronize()
        assert torch.equal(out_ref, out_slot)

        assert cache.lookahead_hits == 1
        assert cache.lookahead_evictable == 1
        assert bool(cache.lfu.probationary[slot_10]) is False
        assert bool(cache.lfu.probationary[slot_11]) is False
        assert float(cache.lfu.scores[10]) > 0.0
        assert float(cache.lfu.scores[11]) == 0.0

        # A subsequent demand miss for cold expert 12 must evict the unhit
        # lookahead expert 11 (score=0.0) first, preserving warm experts 4, 5, 10.
        w_cb2 = cache.ensure_active([0, 12], is_prefill=False)
        if w_cb2 is not None:
            w_cb2()
        assert int(cache.lfu.expert_to_slot[12]) == slot_11
        assert int(cache.lfu.expert_to_slot[11]) == -1
        assert int(cache.lfu.expert_to_slot[4]) >= static_slots
        assert int(cache.lfu.expert_to_slot[5]) >= static_slots
        assert int(cache.lfu.expert_to_slot[10]) == slot_10
    finally:
        cache.close()


def test_lba_sorted_miss_scheduling_and_contiguous_slot_coalescing(tmp_path: Path):
    num_experts = 16
    num_slots = 8
    static_slots = 4
    topk = 4
    hidden = 256
    intermediate = 128

    w13, s13, w2, s2 = _make_random_weights(
        num_experts, hidden, intermediate, seed=607
    )
    ref_plan = MoeExpertsV41Plan(
        num_experts, topk, hidden, intermediate, swiglu_limit=7.0, out_dtype=torch.bfloat16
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
    )
    slot_plan.declare_kernels()
    slot_prepared_all = slot_plan.prepare_weights(w13, s13, w2, s2)
    meta = ExpertPackMeta.from_plan(slot_plan)
    pack_path = pack_layer_experts(
        tmp_path / "lba_coalesce.pack", meta, slot_prepared_all[0], slot_prepared_all[1]
    )

    cache = ExpertSlotCache(
        meta, pack_path, num_slots=num_slots, static_slots=static_slots
    )
    try:
        # Demand 4 contiguous cold experts in reverse/scrambled order [15, 12, 14, 13].
        x_bf16 = torch.randn(2, hidden, dtype=torch.bfloat16, device="cuda")
        x_q = linear.cast_mxfp8(x_bf16)
        topk_ids = torch.tensor(
            [[15, 12, 14, 13], [0, 13, 15, 12]], dtype=torch.int64, device="cuda"
        )
        topk_w = torch.softmax(torch.randn(2, topk, dtype=torch.float32, device="cuda"), dim=-1)
        out_ref = torch.empty(2, hidden, dtype=torch.bfloat16, device="cuda")
        out_slot = torch.empty(2, hidden, dtype=torch.bfloat16, device="cuda")

        ref_plan.run(x_q, topk_ids, topk_w, ref_weights, out_ref)
        cache.run(slot_plan, x_q, topk_ids, topk_w, out_slot)
        torch.cuda.synchronize()
        assert torch.equal(out_ref, out_slot)

        # Verify LBA-sorted expert-to-slot binding: 12->4, 13->5, 14->6, 15->7.
        assigned_slots = [int(cache.lfu.expert_to_slot[e]) for e in (12, 13, 14, 15)]
        assert assigned_slots == [4, 5, 6, 7]
        rstats = cache.reader_stats()
        assert rstats["lba_ordered_submissions"] >= 1
        assert rstats["contiguous_slot_pairs"] >= 3
    finally:
        cache.close()


def test_router_bias_seeding_and_layer_slot_budget_planner(tmp_path: Path):
    num_experts = 16
    num_slots = 8
    static_slots = 4
    topk = 3
    hidden = 256
    intermediate = 128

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

    # Verify ExpertSlotCache seeds static_slots from router_bias automatically.
    w13, s13, w2, s2 = _make_random_weights(
        num_experts, hidden, intermediate, seed=709
    )
    slot_plan = MoeExpertsV41Plan(
        num_experts,
        topk,
        hidden,
        intermediate,
        swiglu_limit=7.0,
        out_dtype=torch.bfloat16,
        num_slots=num_slots,
        narrow_codes=False,
    )
    slot_plan.declare_kernels()
    slot_prepared_all = slot_plan.prepare_weights(w13, s13, w2, s2)
    meta = ExpertPackMeta.from_plan(slot_plan)
    pack_path = pack_layer_experts(
        tmp_path / "router_bias.pack", meta, slot_prepared_all[0], slot_prepared_all[1]
    )
    cache = ExpertSlotCache(
        meta,
        pack_path,
        num_slots=num_slots,
        static_slots=static_slots,
        router_bias=bias,
    )
    try:
        # Static slots 0..3 must hold the top-4 biased experts {15, 14, 13, 12},
        # so a decode step routing to [12, 13, 14, 15] incurs zero misses.
        w_cb = cache.ensure_active([12, 13, 14, 15], is_prefill=False)
        assert w_cb is None
        assert cache.misses == 0
        assert cache.hits == 4
    finally:
        cache.close()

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
    static_slots = 48
    topk = 4
    hidden = 256
    intermediate = 128

    w13, s13, w2, s2 = _make_random_weights(
        num_experts, hidden, intermediate, seed=811
    )
    bias = torch.linspace(-1.0, 2.0, steps=num_experts, dtype=torch.float32)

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
    )
    slot_plan.declare_kernels()
    meta = ExpertPackMeta.from_plan(slot_plan)
    ckpt_key = "dsv41-layer0-test-sha256"

    # Boot 1: chunked zero-staging build + background O_DIRECT write + loading_done().
    disk_boot1 = ExpertDiskCache(tmp_path, chunk_experts=64)
    cache_boot1 = disk_boot1.build_or_load_layer(
        "layer_00",
        meta,
        slot_plan,
        w13,
        s13,
        w2,
        s2,
        num_slots=num_slots,
        static_slots=static_slots,
        router_bias=bias,
        checkpoint_key=ckpt_key,
        background_write=True,
    )
    try:
        assert cache_boot1.slots_populated_in_ram == num_slots
        assert cache_boot1.slots_filled_from_disk == 0
        stats_boot1 = disk_boot1.loading_done(timeout=30.0)
        assert stats_boot1["background_writes_queued"] == 1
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
        cache_boot1.close()
        disk_boot1.close()

    # Boot 2: cached start with 4-expert spot check skipping the remaining 380 experts.
    disk_boot2 = ExpertDiskCache(tmp_path, chunk_experts=64)
    cache_boot2 = disk_boot2.build_or_load_layer(
        "layer_00",
        meta,
        slot_plan,
        w13,
        s13,
        w2,
        s2,
        num_slots=num_slots,
        static_slots=static_slots,
        router_bias=bias,
        checkpoint_key=ckpt_key,
        spot_check_seed=20261108,
        static_only_on_cached_start=True,
    )
    try:
        stats_boot2 = disk_boot2.loading_done(timeout=10.0)
        assert stats_boot2["cached_starts"] == 1
        assert stats_boot2["spot_checks_passed"] == 1
        assert stats_boot2["spot_checks_failed"] == 0
        # Only 4 spot-checked experts were prepared; all 380 other experts were skipped.
        assert stats_boot2["prepared_experts_total"] == 4
        assert cache_boot2.slots_filled_from_disk == static_slots
        assert cache_boot2.reader_stats()["header_bytes"] == PACK_HEADER_BYTES

        # Verify bit-identical execution across static hits and cold dynamic misses.
        x_bf16 = torch.randn(6, hidden, dtype=torch.bfloat16, device="cuda")
        x_q = linear.cast_mxfp8(x_bf16)
        topk_ids = torch.tensor(
            [
                [383, 382, 381, 380],  # Top router-bias static slots (hits)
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
        cache_boot2.run(slot_plan, x_q, topk_ids, topk_w, out_slot)
        torch.cuda.synchronize()
        assert torch.equal(out_ref, out_slot)
    finally:
        cache_boot2.close()
        disk_boot2.close()


def test_four_expert_spot_check_detects_single_byte_corruption_and_rebuilds(
    tmp_path: Path,
):
    num_experts = 16
    num_slots = 8
    static_slots = 4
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
    cache = disk.build_or_load_layer(
        "layer_spot",
        meta,
        slot_plan,
        w13,
        s13,
        w2,
        s2,
        num_slots=num_slots,
        static_slots=static_slots,
        checkpoint_key=ckpt_key,
        background_write=False,
    )
    cache.close()
    pack_file = tmp_path / "layer_spot.bin"

    # Corrupt 1 byte inside each of the 4 spot-checked experts (0, 1, sampled, E-1)
    # and verify that verify_spot_experts catches every single one and that
    # build_or_load_layer transparently rebuilds the file.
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

        rebuilt_cache = disk.build_or_load_layer(
            "layer_spot",
            meta,
            slot_plan,
            w13,
            s13,
            w2,
            s2,
            num_slots=num_slots,
            static_slots=static_slots,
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
            rebuilt_cache.run(slot_plan, x_q, topk_ids, topk_w, out_slot)
            torch.cuda.synchronize()
            assert torch.equal(out_ref, out_slot)
        finally:
            rebuilt_cache.close()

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

    # 2. Verify < 8 GiB free disk space guard skips writing without failing startup.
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

    num_experts = 8
    num_slots = 8
    static_slots = 8
    topk = 2
    hidden = 256
    intermediate = 128

    w13, s13, w2, s2 = _make_random_weights(
        num_experts, hidden, intermediate, seed=1021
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
    )
    slot_plan.declare_kernels()
    meta = ExpertPackMeta.from_plan(slot_plan)

    disk = ExpertDiskCache(tmp_path, min_free_bytes=MIN_FREE_DISK_BYTES, chunk_experts=4)
    cache = disk.build_or_load_layer(
        "layer_low_disk",
        meta,
        slot_plan,
        w13,
        s13,
        w2,
        s2,
        num_slots=num_slots,
        static_slots=static_slots,
        background_write=True,
    )
    try:
        stats = disk.loading_done(timeout=10.0)
        assert stats["background_writes_queued"] == 1
        assert stats["background_writes_completed"] == 0
        assert stats["background_writes_skipped_low_disk"] == 1
        assert not (tmp_path / "layer_low_disk.bin").exists()
        assert list(tmp_path.glob("*.tmp.*")) == []

        # Resident slots populated in RAM still execute bit-identically.
        x_bf16 = torch.randn(3, hidden, dtype=torch.bfloat16, device="cuda")
        x_q = linear.cast_mxfp8(x_bf16)
        topk_ids = torch.tensor([[0, 7], [2, 5], [1, 6]], dtype=torch.int64, device="cuda")
        topk_w = torch.softmax(
            torch.randn(3, topk, dtype=torch.float32, device="cuda"), dim=-1
        )
        out_ref = torch.empty(3, hidden, dtype=torch.bfloat16, device="cuda")
        out_slot = torch.empty(3, hidden, dtype=torch.bfloat16, device="cuda")
        ref_plan.run(x_q, topk_ids, topk_w, ref_weights, out_ref)
        cache.run(slot_plan, x_q, topk_ids, topk_w, out_slot)
        torch.cuda.synchronize()
        assert torch.equal(out_ref, out_slot)
    finally:
        cache.close()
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
    num_slots = 8
    static_slots = 5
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
            "pack_path": tmp_path / "layer_003.bin",
            "num_slots": num_slots,
            "static_slots": static_slots,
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
        disk_cache.close()


def test_resident_first_decode_and_all_dynamic_slots_bit_exact(tmp_path: Path):
    """Verify zero-sync resident-first hit/miss overlap and static_slots=0
    (all-dynamic LFU) produce bit-identical outputs across decode (with dead
    padding rows, callable shared, and deferred combine) and multi-window prefill."""
    num_experts = 16
    num_slots = 8
    static_slots = 0
    topk = 4
    hidden = 256
    intermediate = 128

    w13, s13, w2, s2 = _make_random_weights(
        num_experts, hidden, intermediate, seed=91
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
    )
    slot_plan.declare_kernels()
    slot_prepared_all = slot_plan.prepare_weights(w13, s13, w2, s2)
    meta = ExpertPackMeta.from_plan(slot_plan)
    pack_path = pack_layer_experts(
        tmp_path / "layer_rf_all_dyn.pack",
        meta,
        slot_prepared_all[0],
        slot_prepared_all[1],
    )
    cache = ExpertSlotCache(
        meta,
        pack_path,
        num_slots=num_slots,
        static_slots=static_slots,
        prefill_protect_rows=8,
    )
    try:
        # All-dynamic LFU initializes the top half of initial experts above
        # hot_threshold so cold-boot prefill sweeps preserve the hot prior.
        assert cache.static_slots == 0
        assert cache.dynamic_slots == num_slots
        assert float(cache.lfu.scores[0]) >= cache.lfu.hot_threshold
        assert float(cache.lfu.scores[num_slots - 1]) == 1.0

        # Decode with mixed hits (0..3), misses (10..13), dead padding row,
        # and callable shared output (both eager out and deferred combine).
        rows = 4
        x_bf16 = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
        x_q = linear.cast_mxfp8(x_bf16)
        topk_ids = torch.tensor(
            [
                [0, 1, 10, 11],
                [2, 12, 3, 13],
                [1, 10, 2, 12],
                [-1, -1, -1, -1],
            ],
            dtype=torch.int64,
            device="cuda",
        )
        topk_w = torch.softmax(
            torch.randn(rows, topk, dtype=torch.float32, device="cuda"), dim=-1
        )
        shared = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")

        out_ref = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        out_slot = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        ref_plan.run(x_q, topk_ids, topk_w, ref_weights, out_ref, shared=shared)
        called = [0]

        def _shared_fn():
            called[0] += 1
            return shared

        cache.run(slot_plan, x_q, topk_ids, topk_w, out_slot, shared=_shared_fn)
        torch.cuda.synchronize()
        assert called[0] == 1
        assert torch.equal(out_ref[:3], out_slot[:3])

        # Deferred combine with fresh misses (14, 15) + hits (0, 1) and shared.
        topk_ids2 = torch.tensor(
            [
                [0, 14, 1, 15],
                [14, 2, 15, 3],
                [-1, -1, -1, -1],
                [-1, -1, -1, -1],
            ],
            dtype=torch.int64,
            device="cuda",
        )
        out_ref2 = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        out_slot2 = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        ref_plan.run(x_q, topk_ids2, topk_w, ref_weights, out_ref2, shared=shared)
        comb = cache.run(slot_plan, x_q, topk_ids2, topk_w, None, shared=lambda: shared)
        comb(0, 2, out_slot2[:2])
        torch.cuda.synchronize()
        assert torch.equal(out_ref2[:2], out_slot2[:2])

        # Non-draining ensure_active: prefetch [8, 9], then demand [0, 8, 12]
        # (9 stays in-flight and protected until wait_w2 finishes).
        cache.prefetch_async([8, 9])
        w_cb = cache.ensure_active([0, 8, 12], is_prefill=False)
        assert w_cb is not None
        assert int(cache.lfu.expert_to_slot[9]) >= 0
        w_cb()
        assert cache.lookahead_evictable >= 1

        # Multi-window prefill touching all 16 experts with static_slots=0.
        p_rows = 32
        xp_bf16 = torch.randn(p_rows, hidden, dtype=torch.bfloat16, device="cuda")
        xp_q = linear.cast_mxfp8(xp_bf16)
        p_ids = (
            torch.arange(p_rows * topk, dtype=torch.int64, device="cuda").view(
                p_rows, topk
            )
            % num_experts
        )
        p_w = torch.softmax(
            torch.randn(p_rows, topk, dtype=torch.float32, device="cuda"), dim=-1
        )
        out_ref_p = torch.empty(p_rows, hidden, dtype=torch.bfloat16, device="cuda")
        out_slot_p = torch.empty(p_rows, hidden, dtype=torch.bfloat16, device="cuda")
        ref_plan.run(xp_q, p_ids, p_w, ref_weights, out_ref_p)
        cache.run(slot_plan, xp_q, p_ids, p_w, out_slot_p)
        torch.cuda.synchronize()
        assert torch.equal(out_ref_p, out_slot_p)
    finally:
        cache.close()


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
            pool._mod.wait_slot_ready(pool._reader, bg_slot)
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
            pool._mod.wait_slot_ready(pool._reader, bg_slot)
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
    transparent rebuild, Boot 2 ExpertSlotCache (decode + multi-wave +
    single-wave L2-ticket direct/banded), and GlobalExpertSlotPool with
    defer_allocation=True all match the dense 1-bit reference at 0-ULP."""
    from spark_ds41.expert_slots.cache import (
        PACK_VERSION,
        GlobalExpertSlotPool,
        read_and_validate_pack_header,
    )

    num_experts = 24
    num_slots = 16
    static_slots = 8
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
    c1 = disk.build_or_load_layer(
        layer_name,
        meta,
        slot_plan,
        w13.cpu(),
        s13.cpu(),
        w2.cpu(),
        s2.cpu(),
        num_slots=num_slots,
        static_slots=static_slots,
        background_write=False,
    )
    c1.close()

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

    c_rebuild = disk.build_or_load_layer(
        layer_name,
        meta,
        slot_plan,
        w13.cpu(),
        s13.cpu(),
        w2.cpu(),
        s2.cpu(),
        num_slots=num_slots,
        static_slots=static_slots,
        background_write=False,
    )
    c_rebuild.close()

    # Boot 2A: ExpertSlotCache loading CSR from pack trailer.
    cache = disk.build_or_load_layer(
        layer_name,
        meta,
        slot_plan,
        w13.cpu(),
        s13.cpu(),
        w2.cpu(),
        s2.cpu(),
        num_slots=num_slots,
        static_slots=static_slots,
        background_write=False,
    )
    try:
        gen = torch.Generator(device="cuda").manual_seed(900 + intermediate)
        for rows in (1, 3, 6, 128):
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
            cache.run(slot_plan, x_q, ids, tw, got_out, shared=sh)
            torch.cuda.synchronize()
            assert torch.equal(ref_out.view(torch.int16), got_out.view(torch.int16))

        # Single-wave prefill (8 static + 8 dynamic experts) -> L2-ticket direct / banded.
        rows_sw = 512
        x_q = linear.cast_mxfp8(
            (torch.randn((rows_sw, hidden), generator=gen, device="cuda") * 0.5).bfloat16()
        )
        sh = (torch.randn((rows_sw, hidden), generator=gen, device="cuda") * 0.1).bfloat16()
        sub_e = torch.cat(
            [
                torch.arange(static_slots, device="cuda"),
                static_slots
                + torch.randperm(num_experts - static_slots, generator=gen, device="cuda")[
                    : num_slots - static_slots
                ],
            ]
        )
        ids = sub_e[
            torch.rand((rows_sw, num_slots), generator=gen, device="cuda")
            .topk(topk, dim=-1)
            .indices
        ].to(torch.int32)
        tw = torch.softmax(
            torch.randn((rows_sw, topk), generator=gen, device="cuda"), dim=-1
        )
        s_ids, s_ord = ids.sort(dim=-1)
        s_tw = tw.gather(1, s_ord)
        ref_asc = torch.empty((rows_sw, hidden), dtype=torch.bfloat16, device="cuda")
        ref_plan.run(x_q, s_ids, s_tw, ref_weights, ref_asc, shared=sh)

        if world_size == 1:
            got_sw = torch.empty((rows_sw, hidden), dtype=torch.bfloat16, device="cuda")
            cache.run(slot_plan, x_q, ids, tw, got_sw, shared=sh)
            torch.cuda.synchronize()
            assert torch.equal(ref_asc.view(torch.int16), got_sw.view(torch.int16))
        else:
            rb = cache.run(slot_plan, x_q, ids, tw, None, shared=sh, allow_banded=True)
            bands = slot_plan._default_bands
            band_h = hidden // bands
            local_rows = rows_sw // world_size
            assembled = torch.empty((rows_sw, hidden), dtype=torch.bfloat16, device="cuda")
            if hasattr(rb, "_sp_banded_direct"):
                send_buf = torch.empty(
                    (world_size, local_rows, band_h), dtype=torch.bfloat16, device="cuda"
                )
                recv_self = torch.empty(
                    (local_rows, band_h), dtype=torch.bfloat16, device="cuda"
                )
                for b in range(bands):
                    rb._sp_banded_direct(b, send_buf, recv_self, 0, world_size, local_rows, 0)
                    assembled[:local_rows, b * band_h : (b + 1) * band_h] = recv_self
                    for r in range(1, world_size):
                        assembled[
                            r * local_rows : (r + 1) * local_rows,
                            b * band_h : (b + 1) * band_h,
                        ] = send_buf[r]
            else:
                band_buf = torch.empty(
                    (rows_sw, band_h), dtype=torch.bfloat16, device="cuda"
                )
                for b in range(bands):
                    combine_band = rb(b)
                    combine_band(0, rows_sw, band_buf)
                    assembled[:, b * band_h : (b + 1) * band_h] = band_buf
            torch.cuda.synchronize()
            assert torch.equal(ref_asc.view(torch.int16), assembled.view(torch.int16))
    finally:
        cache.close()

    # Boot 2B: GlobalExpertSlotPool with defer_allocation=True loads CSR before callbacks.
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
