# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spark_ds41.expert_slots.cache import (
    ExpertPackMeta,
    GlobalExpertSlotPool,
    PooledLayerSlotView,
    RouterLookaheadPredictor,
    pack_layer_experts,
)


def _make_random_weights(
    num_experts: int, hidden: int, intermediate: int, *, seed: int
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    w13 = torch.randint(
        0,
        256,
        (num_experts, 2 * intermediate, hidden // 2),
        dtype=torch.uint8,
        device="cuda",
        generator=gen,
    ).view(torch.int8)
    s13 = torch.randint(
        125,
        129,
        (num_experts, 2 * intermediate, hidden // 32),
        dtype=torch.uint8,
        device="cuda",
        generator=gen,
    )
    w2 = torch.randint(
        0,
        256,
        (num_experts, hidden, intermediate // 2),
        dtype=torch.uint8,
        device="cuda",
        generator=gen,
    ).view(torch.int8)
    s2 = torch.randint(
        125,
        129,
        (num_experts, hidden, intermediate // 32),
        dtype=torch.uint8,
        device="cuda",
        generator=gen,
    )
    return w13, s13, w2, s2


def test_live_row_mask_skips_dead_rows_and_covers_24_rows():
    """B2: collect_pre_synced_ranked_with_col_cpu and record_la_outcomes must
    ignore dead/pruned rows at c2/c4 and predict across all 24 rows."""
    pred = RouterLookaheadPredictor(
        torch.zeros((512, 16), dtype=torch.bfloat16),
        top_k=4,
        max_rows=24,
    )
    # Simulate c4 (24 rows = 4 requests x 6 tokens) where requests have pruned
    # tails: live rows are {0,1,2, 6,7, 12,13, 18,19}, dead rows have bogus >= 400.
    live_rows = [0, 1, 2, 6, 7, 12, 13, 18, 19]
    live_mask = 0
    for r in live_rows:
        live_mask |= 1 << r

    pinned = np.full((24, 4), 450, dtype=np.int32)
    live_experts: set[int] = set()
    for idx, r in enumerate(live_rows):
        row_exps = [idx * 4 + c for c in range(4)]
        pinned[r] = row_exps
        live_experts.update(row_exps)
    pred._pinned_topk_np = pinned

    ranked, grid = pred.collect_pre_synced_ranked_with_col_cpu(
        24, live_row_mask=live_mask
    )
    assert grid is not None
    assert grid.shape == (24, 4)

    ranked_exps = {e for e, _ in ranked}
    # Must include requests 2 & 3 (rows 12..19) and ZERO bogus dead-row experts!
    assert ranked_exps == live_experts
    assert all(e < 400 for e in ranked_exps)
    for r in range(24):
        if r in live_rows:
            assert (grid[r] >= 0).all()
        else:
            assert (grid[r] == -1).all()

    # Now test record_la_outcomes on BOTH masked grid and unmasked raw pinned grid
    # with explicit live_row_mask: dead rows must never pollute _la_col_tot/_hits.
    pool = object.__new__(GlobalExpertSlotPool)
    pool._la_col_tot = np.zeros((3, 8), dtype=np.float64)
    pool._la_col_hits = np.zeros((3, 8), dtype=np.float64)

    pool.record_la_outcomes(
        len(live_rows), pinned, live_experts, live_row_mask=live_mask
    )
    # Only the 9 live rows across 4 columns should have been counted (bucket 2).
    assert pool._la_col_tot[2, :4].tolist() == [9.0, 9.0, 9.0, 9.0]
    assert pool._la_col_hits[2, :4].tolist() == [9.0, 9.0, 9.0, 9.0]
    assert float(pool._la_col_tot[0].sum() + pool._la_col_tot[1].sum()) == 0.0


def test_short_single_pass_prefill_init_score_and_allocate_slots():
    """B4: short single-pass prefills use initial slot score 0.50 (< 1.0 decode-hot),
    while long/multi-wave prefills keep 0.20."""
    pool = object.__new__(GlobalExpertSlotPool)
    S = 8
    pool.total_slots = S
    pool.device = torch.device("cpu")
    pool.fast_host_route = False
    pool._reader = None
    pool._mod = None
    pool._free_slots = list(range(S - 1, -1, -1))
    pool.slot_owner_layer = np.full(S, -1, dtype=np.int32)
    pool.slot_owner_expert = np.full(S, -1, dtype=np.int32)
    pool.slot_score = np.zeros(S, dtype=np.float32)
    pool.slot_last_call = np.zeros(S, dtype=np.int64)
    pool.slot_alloc_tick = np.zeros(S, dtype=np.int64)
    pool.slot_probationary = np.zeros(S, dtype=np.bool_)
    pool.layer_slot_count = np.zeros(4, dtype=np.int32)
    pool.layer_min_floor = np.zeros(4, dtype=np.int32)
    pool._bg_prev_owner = {}
    pool.bg_inflight_map = {}
    pool.max_score = 32.0
    pool.half_life_steps = 32.0
    pool.lru_window_frac = 0.5
    pool._n_target_views = 1
    pool.decode_steps = 0

    fake_view = SimpleNamespace(
        view_id=0,
        num_experts=16,
        nowait_decode=False,
        expert_to_slot_np=np.full(16, -1, dtype=np.int32),
        expert_scores=np.zeros(16, dtype=np.float32),
    )
    pool.views = [fake_view]

    # Short single-pass prefill uses 0.50
    exps_short, slots_short = pool.allocate_slots(
        0,
        [0, 1],
        is_prefill=True,
        tick=10,
        prefill_init_score=0.50,
    )
    assert exps_short == [0, 1]
    for s in slots_short:
        assert pool.slot_score[s] == pytest.approx(0.50)

    # Default / long prefill uses 0.20
    exps_long, slots_long = pool.allocate_slots(
        0,
        [2, 3],
        is_prefill=True,
        tick=11,
    )
    assert exps_long == [2, 3]
    for s in slots_long:
        assert pool.slot_score[s] == pytest.approx(0.20)

    # Already decode-hot expert keeps >= 1.0 + 0.05 (never downgraded to 0.50)
    fake_view.expert_scores[4] = 2.0
    _, slots_hot = pool.allocate_slots(
        0,
        [4],
        is_prefill=True,
        tick=12,
        prefill_init_score=0.50,
    )
    assert pool.slot_score[slots_hot[0]] == pytest.approx(2.05)


def test_pump_dspark_window_logic_and_zero_cost_when_inactive():
    """B5b: pump_dspark_window is a no-op without nowait views or while W2 is
    pending, and pumps with a 16 MiB cap when DSpark offload is active."""
    import collections

    calls: list[tuple[str, tuple]] = []

    class _FakeMod:
        def drain_ready_cqes(self, reader):
            calls.append(("drain_ready_cqes", (reader,)))
            return 0

        def pump_dspark_window(self, reader, cap):
            calls.append(("pump_dspark_window", (reader, cap)))
            # Simulate background slot 1 finishing during draft window
            pool.slot_ready_np[1] = 1
            return 1

    pool = object.__new__(GlobalExpertSlotPool)
    pool.has_nowait_views = False
    pool._reader = "fake_reader"
    pool._mod = _FakeMod()
    pool._w2_pending = False
    pool._deferred_nowait_queue = collections.deque()
    pool._deferred_nowait_set = set()
    pool.bg_inflight_map = {}
    pool.bg_slot_to_key = {}
    pool._bg_prev_owner = {}
    pool.bg_demand_set = set()
    pool.slot_ready_np = np.zeros(4, dtype=np.uint8)
    pool.slot_owner_layer = np.full(4, -1, dtype=np.int32)
    pool.slot_owner_expert = np.full(4, -1, dtype=np.int32)
    pool.slot_probationary = np.zeros(4, dtype=np.bool_)
    pool.slot_last_call = np.zeros(4, dtype=np.int64)
    pool.slot_alloc_tick = np.zeros(4, dtype=np.int64)
    pool.slot_score = np.zeros(4, dtype=np.float32)
    pool.layer_slot_count = np.zeros(2, dtype=np.int32)
    pool.call_counter = 5
    pool.max_score = 32.0
    fake_view = SimpleNamespace(
        view_id=0,
        num_experts=8,
        nowait_decode=True,
        expert_to_slot_np=np.full(8, -1, dtype=np.int32),
        expert_scores=np.zeros(8, dtype=np.float32),
    )
    pool.views = [fake_view]

    # Inactive when has_nowait_views is False (e.g. tp2-direct)
    assert pool.pump_dspark_window() == 0
    assert calls == []

    # Active when has_nowait_views is True (tp1 dspark_offload)
    pool.has_nowait_views = True
    pool.bg_inflight_map[(0, 3)] = 1
    pool.bg_slot_to_key[1] = (0, 3)
    pool.bg_demand_set.add((0, 3))

    # Blocked while W2 is pending
    pool._w2_pending = True
    assert pool.pump_dspark_window() == 0
    assert calls == []

    # Pumps with 16 MiB cap and lands completed slot once W2 is idle
    pool._w2_pending = False
    landed = pool.pump_dspark_window(drain_deferred=False)
    assert landed == 1
    assert ("pump_dspark_window", ("fake_reader", 16 * 1024 * 1024)) in calls
    assert int(fake_view.expert_to_slot_np[3]) == 1
    assert (0, 3) not in pool.bg_inflight_map


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_miss_free_cudagraph_replay_bit_exact_and_pointer_safe(tmp_path: Path):
    """B3b: miss-free decode layer captures a per-(layer, M, ptrs) CUDA graph on
    the 2nd invariant call, replays on 3rd+ calls with 0-ULP bit-identity even as
    tensor values change, and cleanly handles pointer changes & deferred shared."""
    from spark_ds41.tilelang import linear
    from spark_ds41.tilelang.moe import MoeExpertsV41Plan
    from spark_ds41.tilelang.moe_experts import _run_breakable_slot_cache

    hidden = 256
    intermediate = 128
    topk = 4
    num_experts = 16
    total_slots = 12

    w0 = _make_random_weights(num_experts, hidden, intermediate, seed=9101)
    ref_plan = MoeExpertsV41Plan(
        num_experts, topk, hidden, intermediate, swiglu_limit=7.0, out_dtype=torch.bfloat16
    )
    pool_plan = MoeExpertsV41Plan(
        num_experts,
        topk,
        hidden,
        intermediate,
        swiglu_limit=7.0,
        out_dtype=torch.bfloat16,
        num_slots=total_slots,
        narrow_codes=False,
        slot_map=True,
    )
    ref_plan.declare_kernels()
    pool_plan.declare_kernels()
    ref_w0 = ref_plan.prepare_weights(*w0)

    meta = ExpertPackMeta.from_plan(pool_plan)
    p0 = pack_layer_experts(
        tmp_path / "mf_cg_l0.bin", meta, *pool_plan.prepare_weights(*w0)
    )

    pool = GlobalExpertSlotPool(meta, total_slots=total_slots, prefill_protect_rows=8)
    try:
        v0 = pool.register_layer(meta=meta, pack_path=p0, nowait_decode=False)
        v0.preload_experts_from_disk(list(range(8)))

        rows = 4
        x_buf = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
        x_q = linear.cast_mxfp8(x_buf)
        ids_buf = torch.tensor(
            [[0, 1, 2, 3], [4, 5, 6, 7], [0, 2, 4, 6], [1, 3, 5, 7]],
            dtype=torch.int32,
            device="cuda",
        )
        tw_buf = torch.softmax(
            torch.randn(rows, topk, dtype=torch.float32, device="cuda"), dim=-1
        )
        shared_buf = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
        out_buf = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        ws_buf = torch.empty(512 * 1024, dtype=torch.uint8, device="cuda")

        # 4 consecutive miss-free calls with fixed pointers, varying live data:
        # call 1 = warmup, call 2 = capture + replay, calls 3-4 = replay!
        step_ids = [
            [[0, 1, 2, 3], [4, 5, 6, 7], [0, 2, 4, 6], [1, 3, 5, 7]],
            [[7, 6, 5, 4], [3, 2, 1, 0], [1, 2, 3, 4], [5, 6, 7, 0]],
            [[2, 3, 4, 5], [6, 7, 0, 1], [0, 4, 1, 5], [-1, -1, -1, -1]],
            [[0, 7, 1, 6], [2, 5, 3, 4], [-1, -1, -1, -1], [-1, -1, -1, -1]],
        ]
        for step_idx, s_ids in enumerate(step_ids):
            x_new = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
            x_buf.copy_(x_new)
            x_q_new = linear.cast_mxfp8(x_buf)
            x_q.rows.copy_(x_q_new.rows)
            x_q.values.copy_(x_q_new.values)
            x_q.scales.copy_(x_q_new.scales)
            ids_buf.copy_(torch.tensor(s_ids, dtype=torch.int32, device="cuda"))
            tw_buf.copy_(
                torch.softmax(
                    torch.randn(rows, topk, dtype=torch.float32, device="cuda"), dim=-1
                )
            )
            shared_buf.copy_(
                torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
            )

            out_ref = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
            ref_plan.run(x_q, ids_buf, tw_buf, ref_w0, out_ref, shared=shared_buf)
            v0.run(pool_plan, x_q, ids_buf, tw_buf, out_buf, ws_buf, shared=shared_buf)
            torch.cuda.synchronize()
            live = (ids_buf >= 0).any(dim=-1)
            assert torch.equal(out_ref[live], out_buf[live])

            if step_idx == 0:
                assert v0.miss_free_graph_captures == 0
                assert v0.miss_free_graph_replays == 0
            else:
                assert v0.miss_free_graph_captures == 1
                assert v0.miss_free_graph_replays == step_idx

        # Also verify allow_miss_free_graph=False skips graph capture for a new ptr
        out_alt = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        out_ref2 = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        ref_plan.run(x_q, ids_buf, tw_buf, ref_w0, out_ref2, shared=shared_buf)
        for _ in range(3):
            v0.run(
                pool_plan,
                x_q,
                ids_buf,
                tw_buf,
                out_alt,
                ws_buf,
                shared=shared_buf,
                allow_miss_free_graph=False,
            )
        torch.cuda.synchronize()
        live = (ids_buf >= 0).any(dim=-1)
        assert torch.equal(out_ref2[live], out_alt[live])
        assert v0.miss_free_graph_captures == 1

        # Verify _run_breakable_slot_cache with deferred_se captures & replays 0-ULP
        class _FakeDeferredShared:
            def __init__(self, scale: float) -> None:
                self._deferred_input = None
                self._output = [None]
                self._output_idx = 0
                self._scale = scale

                def _run_deferred_now() -> torch.Tensor:
                    inp = self._deferred_input
                    self._deferred_input = None
                    assert inp is not None
                    res = inp * self._scale
                    self._output[self._output_idx] = res
                    return res

                _run_deferred_now._is_deferred_shared_fn = True  # type: ignore[attr-defined]
                _run_deferred_now._shared_experts = self  # type: ignore[attr-defined]
                self.run_deferred_now = _run_deferred_now

        fake_se = _FakeDeferredShared(0.5)

        for step_idx in range(3):
            x_buf.copy_(torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda"))
            x_q_new = linear.cast_mxfp8(x_buf)
            x_q.rows.copy_(x_q_new.rows)
            x_q.values.copy_(x_q_new.values)
            x_q.scales.copy_(x_q_new.scales)
            out_ref3 = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
            ref_plan.run(x_q, ids_buf, tw_buf, ref_w0, out_ref3, shared=x_buf * 0.5)
            _run_breakable_slot_cache(
                v0,
                pool_plan,
                (x_q.rows, x_q.values, x_q.scales),
                ids_buf,
                tw_buf,
                out_buf,
                ws_buf,
                None,
                fake_se,
                None,
                x_buf,
            )
            torch.cuda.synchronize()
            assert torch.equal(out_ref3[live], out_buf[live])
            assert fake_se._deferred_input is None
            assert fake_se._output[0] is None
        assert v0.miss_free_graph_captures == 2

        # Also verify direct eager v0.run() with deferred_se (moe_runner._apply_quant_method
        # path, e.g. warmup/eager decode): se._output[0] MUST remain populated for
        # moe_runner's SharedExperts.output consumer on warmup, capture, AND replay.
        fake_se_eager = _FakeDeferredShared(0.25)
        for step_idx in range(3):
            x_buf.copy_(torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda"))
            x_q_new = linear.cast_mxfp8(x_buf)
            x_q.rows.copy_(x_q_new.rows)
            x_q.values.copy_(x_q_new.values)
            x_q.scales.copy_(x_q_new.scales)
            out_ref4 = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
            ref_plan.run(x_q, ids_buf, tw_buf, ref_w0, out_ref4, shared=x_buf * 0.25)
            fake_se_eager._deferred_input = x_buf
            v0.run(
                pool_plan,
                x_q,
                ids_buf,
                tw_buf,
                out_buf,
                ws_buf,
                shared=fake_se_eager.run_deferred_now,
            )
            torch.cuda.synchronize()
            assert torch.equal(out_ref4[live], out_buf[live])
            assert fake_se_eager._deferred_input is None
            se_out = fake_se_eager._output[0]
            assert se_out is not None
            assert torch.equal(se_out, x_buf * 0.25)
            fake_se_eager._output[0] = None
        assert v0.miss_free_graph_captures == 3
    finally:
        pool.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_double_buffered_prefill_waves_and_short_prefill_score_bit_exact(
    tmp_path: Path,
):
    """B4: double-buffered prefill waves (Pass 0 + Wave 0 + Wave 1 + Wave 2)
    must be 0-ULP bit-identical to reference, and short single-pass prefills
    (rows <= 128) must initialize slot scores to 0.50."""
    from spark_ds41.tilelang import linear
    from spark_ds41.tilelang.moe import MoeExpertsV41Plan

    hidden = 256
    intermediate = 128
    topk = 2
    num_experts = 32
    total_slots = 12

    w0 = _make_random_weights(num_experts, hidden, intermediate, seed=9201)
    ref_plan = MoeExpertsV41Plan(
        num_experts, topk, hidden, intermediate, swiglu_limit=7.0, out_dtype=torch.bfloat16
    )
    pool_plan = MoeExpertsV41Plan(
        num_experts,
        topk,
        hidden,
        intermediate,
        swiglu_limit=7.0,
        out_dtype=torch.bfloat16,
        num_slots=total_slots,
        narrow_codes=False,
        slot_map=True,
    )
    ref_plan.declare_kernels()
    pool_plan.declare_kernels()
    ref_w0 = ref_plan.prepare_weights(*w0)

    meta = ExpertPackMeta.from_plan(pool_plan)
    p0 = pack_layer_experts(
        tmp_path / "db_prefill.bin", meta, *pool_plan.prepare_weights(*w0)
    )

    pool = GlobalExpertSlotPool(meta, total_slots=total_slots, prefill_protect_rows=8)
    try:
        v0 = pool.register_layer(meta=meta, pack_path=p0, nowait_decode=False)
        v1 = pool.register_layer(meta=meta, pack_path=p0, nowait_decode=False)
        # Preload 4 resident experts so Pass 0 runs alongside multiple cold waves
        v0.preload_experts_from_disk([0, 1, 2, 3])
        # Fair share for 2 target views in 12 slots -> prefill_wave capped at 6 ->
        # 28 cold experts across ~5 double-buffered waves!
        rows = 40
        x_bf16 = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
        x_q = linear.cast_mxfp8(x_bf16)
        # Route across all 32 experts so Pass 0 + multiple cold waves all execute
        ids_list = [[(2 * r) % num_experts, (2 * r + 1) % num_experts] for r in range(rows)]
        ids = torch.tensor(ids_list, dtype=torch.int32, device="cuda")
        tw = torch.softmax(
            torch.randn(rows, topk, dtype=torch.float32, device="cuda"), dim=-1
        )
        shared = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
        out_ref = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        out_got = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")

        ref_plan.run(x_q, ids, tw, ref_w0, out_ref, shared=shared)
        v0.run(pool_plan, x_q, ids, tw, out_got, shared=lambda: shared)
        torch.cuda.synchronize()
        assert torch.equal(out_ref, out_got)
        assert v0.prefill_windows >= 4

        # Short single-pass prefill (rows = 16 <= 128, cold <= prefill_wave):
        # newly loaded experts on v1 get initial score 0.50.
        rows_s = 16
        x_s = torch.randn(rows_s, hidden, dtype=torch.bfloat16, device="cuda")
        x_sq = linear.cast_mxfp8(x_s)
        ids_s = torch.tensor(
            [[0, 1], [2, 3]] * (rows_s // 2), dtype=torch.int32, device="cuda"
        )
        tw_s = torch.softmax(
            torch.randn(rows_s, topk, dtype=torch.float32, device="cuda"), dim=-1
        )
        out_s_ref = torch.empty(rows_s, hidden, dtype=torch.bfloat16, device="cuda")
        out_s_got = torch.empty(rows_s, hidden, dtype=torch.bfloat16, device="cuda")
        ref_plan.run(x_sq, ids_s, tw_s, ref_w0, out_s_ref)
        v1.run(pool_plan, x_sq, ids_s, tw_s, out_s_got)
        torch.cuda.synchronize()
        assert torch.equal(out_s_ref, out_s_got)
        for e in (0, 1, 2, 3):
            slot = int(v1.expert_to_slot_np[e])
            assert slot >= 0
            assert float(pool.slot_score[slot]) == pytest.approx(0.50)
    finally:
        pool.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_c_decode_split_routes_live_mask_and_cached_lc_cut_fallback(tmp_path: Path):
    """B2 + B3b: verify C decode_split_routes returns exact 64-bit live_row_mask
    and C pool_select_victims caches lc_cut within a decode step and cleanly falls
    back when all LRU-window slots are pinned/protected."""
    from spark_ds41.tilelang.moe import MoeExpertsV41Plan

    hidden = 256
    intermediate = 128
    topk = 4
    num_experts = 32
    total_slots = 40

    w0 = _make_random_weights(num_experts, hidden, intermediate, seed=9301)
    pool_plan = MoeExpertsV41Plan(
        num_experts,
        topk,
        hidden,
        intermediate,
        swiglu_limit=7.0,
        out_dtype=torch.bfloat16,
        num_slots=total_slots,
        narrow_codes=False,
        slot_map=True,
    )
    pool_plan.declare_kernels()
    meta = ExpertPackMeta.from_plan(pool_plan)
    p0 = pack_layer_experts(
        tmp_path / "c_mask_l0.bin", meta, *pool_plan.prepare_weights(*w0)
    )

    pool = GlobalExpertSlotPool(meta, total_slots=total_slots, prefill_protect_rows=24)
    try:
        v0 = pool.register_layer(meta=meta, pack_path=p0, nowait_decode=False)
        v0.preload_experts_from_disk(list(range(24)))

        # 24 rows (c4) with sparse live rows: 0, 1, 6, 12, 18, 23
        live_rows = {0, 1, 6, 12, 18, 23}
        tk = np.full((24, topk), -1, dtype=np.int32)
        for r in live_rows:
            tk[r] = [r % 24, (r + 1) % 24, 25, 26]
        assert pool._topk_stage_i32_host is not None
        pool._topk_stage_i32_host[: 24 * topk].copy_(torch.from_numpy(tk.reshape(-1)))

        res = pool._mod.decode_split_routes(
            int(pool._topk_stage_i32_host.data_ptr()),
            24 * topk,
            0,
            num_experts,
            int(v0.expert_to_slot_host.data_ptr()),
            int(v0._hit_i32_host.data_ptr()),
            int(v0._miss_i32_host.data_ptr()),
            int(v0._combine_pos_host.data_ptr()),
            int(pool.slot_probationary.ctypes.data),
            int(pool.slot_last_call.ctypes.data),
            int(pool.slot_score.ctypes.data),
            int(v0.expert_scores.ctypes.data),
            10,
            float(pool.max_score),
            topk,
            total_slots,
        )
        assert len(res) == 7
        _, _, _, max_live_row, _, _, live_row_mask = res
        assert max_live_row == 24
        expected_mask = sum(1 << r for r in live_rows)
        assert int(live_row_mask) == expected_mask

        # Populate all 40 slots with distinct last_call timestamps [1..40]
        pool.slot_owner_layer[:] = 0
        pool.slot_score[:] = 1.0
        pool.slot_probationary[:] = False
        pool.slot_last_call[:] = np.arange(1, total_slots + 1, dtype=np.int64)
        pool.layer_slot_count[0] = total_slots
        pool.layer_min_floor[0] = 2

        # Call 1 in decode_step=5: populates cached lc_cut (~20), picks from LRU half (0..19)
        picked1 = np.frombuffer(
            pool._mod.pool_select_victims(
                pool._reader,
                4,
                -1,
                b"",
                0,
                40,
                200,
                0.5,
                int(pool.slot_owner_layer.ctypes.data),
                int(pool.slot_score.ctypes.data),
                int(pool.slot_last_call.ctypes.data),
                int(pool.slot_probationary.ctypes.data),
                int(pool.layer_slot_count.ctypes.data),
                int(pool.layer_min_floor.ctypes.data),
                int(pool.layer_slot_count.size),
                5,
            ),
            dtype=np.int32,
        )
        assert picked1.size == 4
        assert all(int(s) < 20 for s in picked1.tolist())

        # Call 2 in same decode_step=5: reuses cached lc_cut, still picks from LRU half
        picked2 = np.frombuffer(
            pool._mod.pool_select_victims(
                pool._reader,
                4,
                -1,
                b"",
                0,
                40,
                201,
                0.5,
                int(pool.slot_owner_layer.ctypes.data),
                int(pool.slot_score.ctypes.data),
                int(pool.slot_last_call.ctypes.data),
                int(pool.slot_probationary.ctypes.data),
                int(pool.layer_slot_count.ctypes.data),
                int(pool.layer_min_floor.ctypes.data),
                int(pool.layer_slot_count.size),
                5,
            ),
            dtype=np.int32,
        )
        assert picked2.tolist() == picked1.tolist()

        # Edge case: protect ALL slots 0..19 (entire cached LRU window!) ->
        # fallback scan must still select 4 valid slots from 20..39!
        prot_lru = np.arange(0, 20, dtype=np.int32).tobytes()
        picked_fb = np.frombuffer(
            pool._mod.pool_select_victims(
                pool._reader,
                4,
                -1,
                prot_lru,
                0,
                40,
                202,
                0.5,
                int(pool.slot_owner_layer.ctypes.data),
                int(pool.slot_score.ctypes.data),
                int(pool.slot_last_call.ctypes.data),
                int(pool.slot_probationary.ctypes.data),
                int(pool.layer_slot_count.ctypes.data),
                int(pool.layer_min_floor.ctypes.data),
                int(pool.layer_slot_count.size),
                5,
            ),
            dtype=np.int32,
        )
        assert picked_fb.size == 4
        assert all(20 <= int(s) < 40 for s in picked_fb.tolist())
    finally:
        pool.close()
