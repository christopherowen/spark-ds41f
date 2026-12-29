# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import collections
import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spark_ds41.expert_slots import cache as slot_cache
from spark_ds41.expert_slots import _native
from spark_ds41.expert_slots.cache import (
    ExpertPackMeta,
    GlobalExpertSlotPool,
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


def test_live_row_mask_skips_dead_rows_up_to_128_rows():
    """collect_pre_synced_ranked_with_col_cpu, collect_pre_synced_runner_ups_cpu,
    and record_la_outcomes must mask dead rows across c1..c16 (up to 128 rows)."""
    pred = RouterLookaheadPredictor(
        torch.zeros((512, 16), dtype=torch.bfloat16),
        top_k=4,
        max_rows=128,
    )
    # Simulate c16 (96 rows = 16 requests x 6 tokens) with sparse live rows
    # spanning both <64 and >=64 halves.
    live_rows = [0, 1, 12, 27, 48, 63, 64, 79, 95]
    live_mask = 0
    for r in live_rows:
        live_mask |= 1 << r

    pinned = np.full((128, 8), 450, dtype=np.int32)
    live_experts: set[int] = set()
    live_runner_ups: set[int] = set()
    for idx, r in enumerate(live_rows):
        row_exps = [idx * 4 + c for c in range(4)]
        row_ru = [200 + idx * 2, 200 + idx * 2 + 1, 450, 450]
        pinned[r, :4] = row_exps
        pinned[r, 4:8] = row_ru
        live_experts.update(row_exps)
        live_runner_ups.update(row_ru[:2])
    pred._capture_k = 6
    pred._pinned_topk_np = pinned

    ranked, grid = pred.collect_pre_synced_ranked_with_col_cpu(
        96, max_pred_rows=96, live_row_mask=live_mask
    )
    assert grid is not None
    assert grid.shape == (96, 4)

    ranked_exps = {e for e, _ in ranked}
    assert ranked_exps == live_experts
    assert all(e < 400 for e in ranked_exps)
    for r in range(96):
        if r in live_rows:
            assert (grid[r] >= 0).all()
        else:
            assert (grid[r] == -1).all()

    runner_ups = pred.collect_pre_synced_runner_ups_cpu(
        96, max_pred_rows=96, live_row_mask=live_mask
    )
    assert set(runner_ups) == live_runner_ups

    pool = object.__new__(GlobalExpertSlotPool)
    pool._la_col_tot = np.zeros((4, 8), dtype=np.float64)
    pool._la_col_hits = np.zeros((4, 8), dtype=np.float64)

    pool.record_la_outcomes(
        len(live_rows), pinned[:96, :4], live_experts, live_row_mask=live_mask
    )
    # 9 live rows (>8 -> bucket 3) across 4 columns; zero dead rows counted.
    assert pool._la_col_tot[3, :4].tolist() == [9.0, 9.0, 9.0, 9.0]
    assert pool._la_col_hits[3, :4].tolist() == [9.0, 9.0, 9.0, 9.0]
    assert float(pool._la_col_tot[:3].sum()) == 0.0


def test_active_demand_io_signal_and_prefill_hotlist_zero_eviction():
    """has_active_demand_io reflects _w2_pending / _prefill_demand_depth, and
    prefetch_next_target_hotlist_for_prefill uses only free/probationary slots."""
    prev_pool = GlobalExpertSlotPool.get_active_pool()
    pool = object.__new__(GlobalExpertSlotPool)
    S = 6
    pool.total_slots = S
    pool.device = torch.device("cpu")
    pool.fast_host_route = False
    pool._reader = "fake_reader"
    pool._mod = SimpleNamespace(BG_TIER_PRED=0)
    pool._w2_pending = False
    pool._prefill_demand_depth = 0
    pool.lookahead_cap = 2
    pool.call_counter = 10
    pool._free_slots = [5]  # 1 free slot
    pool.slot_ready_np = np.ones(S, dtype=np.uint8)
    pool.slot_owner_layer = np.array([0, 0, 0, 0, 0, -1], dtype=np.int32)
    pool.slot_owner_expert = np.array([0, 1, 2, 3, 4, -1], dtype=np.int32)
    # Slot 4 is probationary overflow; slots 0..3 are active non-probationary.
    pool.slot_probationary = np.array(
        [False, False, False, False, True, False], dtype=np.bool_
    )
    pool.bg_inflight_map = {}

    prefetched_calls: list[tuple[list[int], int]] = []

    def _fake_prefetch(exps, *, max_prefetch, **kwargs):
        prefetched_calls.append((list(exps), int(max_prefetch)))
        return len(exps)

    v0 = SimpleNamespace(
        view_id=0,
        num_experts=8,
        nowait_decode=False,
        expert_to_slot_np=np.array([0, 1, 2, 3, 4, -1, -1, -1], dtype=np.int32),
        expert_scores=np.ones(8, dtype=np.float32),
    )
    v1 = SimpleNamespace(
        view_id=1,
        num_experts=8,
        nowait_decode=False,
        # Experts 0..7 are all cold on layer 1; 2, 5, 7 have highest scores.
        expert_to_slot_np=np.full(8, -1, dtype=np.int32),
        expert_scores=np.array(
            [0.0, 0.2, 0.9, 0.1, 0.0, 0.8, 0.3, 0.7], dtype=np.float32
        ),
        prefetch_async=_fake_prefetch,
    )
    pool.views = [v0, v1]

    try:
        GlobalExpertSlotPool.set_active_pool(pool)
        assert GlobalExpertSlotPool.has_active_demand_io() is False
        pool._w2_pending = True
        assert GlobalExpertSlotPool.has_active_demand_io() is True
        pool._w2_pending = False
        pool._prefill_demand_depth = 1
        assert GlobalExpertSlotPool.has_active_demand_io() is True
        pool._prefill_demand_depth = 0
        assert GlobalExpertSlotPool.has_active_demand_io() is False

        # Slot 4 belongs to cur_view_id=0 so it is excluded; only 1 free slot (5)
        # is cheap -> budget MUST be capped at 1 (never evicting active slots!).
        n_sub = pool.prefetch_next_target_hotlist_for_prefill(0)
        assert n_sub == 1
        assert prefetched_calls[-1] == ([2], 1)

        # If slot 4 belongs to an earlier layer (view_id != 1) and we call from
        # layer 0 after reassigning slot 4 to layer 2 (probationary), cheap budget
        # becomes 2 (free slot 5 + probationary slot 4) -> top 2 cold experts [2, 5].
        pool.slot_owner_layer[4] = 2
        n_sub2 = pool.prefetch_next_target_hotlist_for_prefill(0)
        assert n_sub2 == 2
        assert prefetched_calls[-1] == ([2, 5], 2)
    finally:
        GlobalExpertSlotPool.set_active_pool(prev_pool)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_short_single_pass_prefill_init_score_and_pump_dspark_window():
    """Short single-pass prefills use initial slot score 0.50 (< 1.0 decode-hot),
    while long/multi-wave prefills keep 0.20; pump_dspark_window drains only when idle."""
    pool = object.__new__(GlobalExpertSlotPool)
    S = 8
    pool.total_slots = S
    pool.device = torch.device("cuda")
    pool.fast_host_route = False
    pool._reader = None
    pool._mod = None
    pool._copy_stream = None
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

    exps_short, slots_short = pool.allocate_slots(
        0, [0, 1], is_prefill=True, tick=10, prefill_init_score=0.50
    )
    assert exps_short == [0, 1]
    for s in slots_short:
        assert pool.slot_score[s] == pytest.approx(0.50)

    exps_long, slots_long = pool.allocate_slots(0, [2, 3], is_prefill=True, tick=11)
    assert exps_long == [2, 3]
    for s in slots_long:
        assert pool.slot_score[s] == pytest.approx(0.20)

    calls: list[tuple[str, tuple]] = []

    class _FakeMod:
        def drain_ready_cqes(self, reader, stream, send=True):
            calls.append(("drain_ready_cqes", (reader, stream)))
            return 0

        def pump_dspark_window(self, reader, cap, stream):
            calls.append(("pump_dspark_window", (reader, cap, stream)))
            pool.slot_ready_np[6] = 1
            return 1

    pool.has_nowait_views = True
    pool._reader = "fake_reader"
    pool._mod = _FakeMod()
    pool._w2_pending = True
    pool._deferred_nowait_queue = collections.deque()
    pool._deferred_nowait_set = set()
    pool.bg_slot_to_key = {6: (0, 7)}
    pool.bg_inflight_map = {(0, 7): 6}
    pool.bg_demand_set = {(0, 7)}
    pool.slot_ready_np = np.zeros(S, dtype=np.uint8)
    pool.call_counter = 15

    assert pool.pump_dspark_window() == 0
    assert calls == []

    pool._w2_pending = False
    assert pool.pump_dspark_window(drain_deferred=False) == 1
    assert ("pump_dspark_window", ("fake_reader", 16 * 1024 * 1024, 0)) in calls
    assert int(fake_view.expert_to_slot_np[7]) == 6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_double_buffered_prefill_waves_and_128_row_c_split_routes(tmp_path: Path):
    """Double-buffered prefill waves must be 0-ULP bit-identical to reference,
    and C decode_split_routes + pool_select_victims must support 96-128 rows/victims."""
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
        v0.preload_experts_from_disk([0, 1, 2, 3])
        rows = 40
        x_bf16 = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
        x_q = linear.cast_mxfp8(x_bf16)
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

        # Verify 96-row C decode_split_routes returns exact (live_row_lo, live_row_hi)
        live_rows = {0, 5, 31, 63, 64, 77, 95}
        tk = np.full((96, topk), -1, dtype=np.int32)
        for r in live_rows:
            tk[r] = [r % num_experts, (r + 1) % num_experts]
        assert pool._topk_stage_i32_host is not None
        pool._topk_stage_i32_host[: 96 * topk].copy_(torch.from_numpy(tk.reshape(-1)))
        res = pool._mod.decode_split_routes(
            int(pool._topk_stage_i32_host.data_ptr()),
            96 * topk,
            0,
            num_experts,
            int(v1.expert_to_slot_host.data_ptr()),
            int(v1._hit_i32_host.data_ptr()),
            int(v1._miss_i32_host.data_ptr()),
            int(v1._combine_pos_host.data_ptr()),
            int(pool.slot_probationary.ctypes.data),
            int(pool.slot_last_call.ctypes.data),
            int(pool.slot_score.ctypes.data),
            int(v1.expert_scores.ctypes.data),
            20,
            float(pool.max_score),
            topk,
            total_slots,
        )
        assert len(res) == 8
        _, _, _, max_live_row, _, _, lo, hi = res
        assert max_live_row == 96
        got_mask = (int(hi) << 64) | int(lo)
        assert got_mask == sum(1 << r for r in live_rows)
    finally:
        pool.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("pieces", [1, 192])
def test_slots_are_read_after_their_copies(tmp_path: Path, monkeypatch, pieces):
    """Slots in GPU memory are filled from staging on a stream of its own. A kernel
    launched as soon as a read is reported done must see the new expert, however far
    behind the copies are, and one piece of staging must be enough for every read."""
    from spark_ds41.tilelang.moe import MoeExpertsV41Plan

    num_experts, total_slots = 24, 8
    plan = MoeExpertsV41Plan(
        num_experts, 2, 256, 128, swiglu_limit=7.0, out_dtype=torch.bfloat16,
        num_slots=total_slots, narrow_codes=False, slot_map=True,
    )
    meta = ExpertPackMeta.from_plan(plan)
    weights = plan.prepare_weights(*_make_random_weights(num_experts, 256, 128, seed=77))
    path = pack_layer_experts(tmp_path / "order.bin", meta, *weights)
    body = np.fromfile(path, dtype=np.uint8)
    if body[: len(slot_cache.PACK_MAGIC)].tobytes() == slot_cache.PACK_MAGIC:
        body = body[slot_cache.PACK_HEADER_BYTES :]
    pack = torch.from_numpy(body[: num_experts * meta.expert_stride]).cuda()
    pack = pack.view(num_experts, meta.expert_stride)

    monkeypatch.setattr(slot_cache, "MAX_STAGING_PIECES", pieces)
    pool = GlobalExpertSlotPool(meta, total_slots=total_slots)
    assert pool._staging_pieces() == min(pieces, 2 * total_slots)
    try:
        view = pool.register_layer(meta=meta, pack_path=path, nowait_decode=False)
        layer = np.full(total_slots, view._ensure_file_registered(), dtype=np.int32)
        slots = np.arange(total_slots, dtype=np.int32)
        ballast = torch.empty(1 << 29, dtype=torch.uint8, device="cuda")
        wrong = []
        for first in range(0, 2 * num_experts, total_slots):
            experts = (np.arange(total_slots, dtype=np.int32) + first) % num_experts
            with torch.cuda.stream(pool._copy_stream):
                ballast[: 1 << 28].copy_(ballast[1 << 28 :])
            pool._mod.submit_pool_reads(
                pool._reader, layer.tobytes(), experts.tobytes(), slots.tobytes(), False
            )
            want = pack[torch.from_numpy(experts.astype(np.int64)).cuda()]
            for role, start, parts in (
                (pool._mod.ROLE_W13, 0, pool.weights[0]),
                (pool._mod.ROLE_W2, meta.w13_role_bytes, pool.weights[1]),
            ):
                pool.wait_role(role)
                tiles, tails, codes, _, _, base = parts
                for part in (tiles, codes, tails, base):
                    if part is None:
                        continue
                    got = part.view(torch.uint8).view(total_slots, -1)
                    wrong.append((got != want[:, start : start + got.shape[1]]).sum())
                    start += got.shape[1]
        assert torch.stack(wrong).tolist() == [0] * len(wrong)
        stats = pool._mod.stats(pool._reader)
        assert stats["copies_issued"] > 0
        assert stats["pending_w13"] == stats["pending_w2"] == 0
    finally:
        pool.close()


def test_touch_hits_credits_the_expert_in_decode():
    pool = object.__new__(GlobalExpertSlotPool)
    pool.max_score = 2.0
    pool.slot_last_call = np.zeros(4, dtype=np.int64)
    pool.slot_score = np.zeros(4, dtype=np.float32)
    view = SimpleNamespace(expert_scores=np.zeros(8, dtype=np.float32))
    pool.views = [view]

    exps, slots = np.array([3, 5]), np.array([0, 2])
    for tick, credit in ((1, 1.0), (2, 2.0), (3, 2.0)):
        pool.touch_hits(0, exps, slots, is_prefill=False, tick=tick)
        assert view.expert_scores.tolist() == [0, 0, 0, credit, 0, credit, 0, 0]
        assert pool.slot_score.tolist() == [credit, 0, credit, 0]


def _pair_pool(native=None) -> GlobalExpertSlotPool:
    """Two layers without a GPU. Layer 0 holds experts 0..15 in slots 0..15."""
    S, E = 16, 20
    pool = object.__new__(GlobalExpertSlotPool)
    pool.total_slots = S
    pool.device = torch.device("cpu")
    pool.fast_host_route = native is not None
    pool._reader = None
    pool._mod = native
    pool._free_slots = []
    pool.slot_ready_np = np.ones(S, dtype=np.uint8)
    pool.slot_owner_layer = np.zeros(S, dtype=np.int32)
    pool.slot_owner_expert = np.arange(S, dtype=np.int32)
    pool.slot_score = np.zeros(S, dtype=np.float32)
    pool.slot_last_call = np.ones(S, dtype=np.int64)
    pool.slot_alloc_tick = np.zeros(S, dtype=np.int64)
    pool.slot_probationary = np.zeros(S, dtype=np.bool_)
    pool.layer_slot_count = np.array([S, 0], dtype=np.int32)
    pool.layer_min_floor = np.zeros(2, dtype=np.int32)
    pool._bg_prev_owner = {}
    pool.bg_inflight_map = {}
    pool.max_score = 32.0
    pool.lru_window_frac = 0.5
    pool._n_target_views = 2
    pool.pair_gain = np.ones((2, 32), dtype=np.float32)
    pool.own_need = np.full((2, 32), -1.0, dtype=np.float32)
    pool.views = [
        SimpleNamespace(
            num_experts=E,
            nowait_decode=False,
            expert_to_slot_np=np.arange(E, dtype=np.int32),
            expert_scores=np.zeros(E, dtype=np.float32),
            pair_counts=None,
            pair_uses=None,
            pair_past=None,
            own_uses=None,
            pair_ptrs=(),
            pair_steps=0,
        )
        for _ in range(2)
    ]
    pool.views[0].expert_to_slot_np[S:] = -1
    pool.views[1].expert_to_slot_np[:] = -1
    pool._pair_seat_of = {}
    pool._seat_rows = np.zeros(slot_cache.PAIR_SEATS)
    pool._prompt_use = np.zeros((2, E), dtype=np.float32)
    pool._prompt_steps = np.zeros(2, dtype=np.int64)
    pool._prompt_held = {}
    return pool


@pytest.mark.parametrize("pair_eviction", [True, False])
def test_eviction_keeps_the_experts_that_run_together(pair_eviction: bool):
    """One text uses experts 0..7, another 8..15 and a little more. When the first
    comes back with experts 0 and 1, its other experts stay and the second text's go.
    By the use count alone it is the other way round."""
    pool = _pair_pool()
    rng = np.random.default_rng(3)
    for first in (0, 8):
        for _ in range(64):
            pool.update_pair_gain(0, first + rng.choice(8, (1, 4), replace=False))
    pool.update_pair_gain(0, np.array([[0, 1, 1, -1]]))
    gain = pool.pair_gain[0]
    assert gain[2:8].min() > 1.0 > gain[8:16].max()
    assert (pool.pair_gain[1] == 1.0).all()

    pool.slot_score[:8], pool.slot_score[8:] = 4.0, 5.0
    if not pair_eviction:
        pool.pair_gain = None
    _, victims = pool.allocate_slots(1, range(8), stream_synced=True, tick=2)
    assert sorted(victims) == list(range(8, 16) if pair_eviction else range(8))


def _load_native():
    try:
        return _native.load()
    except RuntimeError as exc:
        if "needs" not in str(exc):  # it did not build, or it is another version
            raise
        pytest.skip(str(exc))


def _open_reader(pool) -> None:
    """A reader for the 16 slots of ``_pair_pool``: the choice of victims in C asks for one."""
    role = np.zeros((3, 16 * 4096), dtype=np.uint8)
    piece = np.zeros(1 << 20, dtype=np.uint8)
    tiles, codes, base = (int(row.ctypes.data) for row in role)
    fields = (tiles, 4096, codes, 0, 0, 0, base, 4096, 4096)
    pool._reader = pool._mod.open_pool_reader(
        16, *fields, *fields, int(role.ctypes.data), int(pool.slot_ready_np.ctypes.data),
        16, int(piece.ctypes.data), 1, 0,  # meta staging slots; tile staging, no copy stream
    )
    pool._reader_memory = role, piece


@pytest.mark.parametrize("in_c", [False, True])
def test_eviction_when_a_layer_is_wider_than_the_weights(in_c: bool):
    """Layer 0 has more experts than the table of weights is wide. The ones outside it go
    by their use count alone, not by the next layer's weights."""
    pool = _pair_pool(_load_native() if in_c else None)
    wide = pool.views[0]
    wide.num_experts = 40
    wide.expert_scores = np.zeros(40, dtype=np.float32)
    wide.expert_to_slot_np = np.full(40, -1, dtype=np.int32)
    wide.expert_to_slot_np[24:] = np.arange(16)
    pool.slot_owner_expert[:] = np.arange(24, 40)  # the table has 32 columns
    pool.slot_score[:8], pool.slot_score[8:] = 5.0, 1.0
    pool.pair_gain[1] = 100.0
    if in_c:
        _open_reader(pool)

    pool.update_pair_gain(0, np.array([[30, 39]]))
    assert wide.pair_counts is None and (pool.pair_gain[0] == 1.0).all()
    _, victims = pool.allocate_slots(1, range(8), stream_synced=True, tick=2)
    assert sorted(victims) == list(range(8, 16))


@pytest.mark.parametrize("experts, width", [(20, 32), (1024, 1024), (1025, None)])
def test_pair_eviction_is_off_beyond_1024_experts(experts: int, width: int | None):
    meta = SimpleNamespace(num_experts=experts)
    pool = GlobalExpertSlotPool(
        meta, total_slots=16, device="cpu", allocate_on_init=False, defer_allocation=True,
        pair_eviction=True,
    )
    assert (None if pool.pair_gain is None else pool.pair_gain.shape[1]) == width


def _routes(rng, rows: int) -> np.ndarray:
    likely = 1.0 / np.arange(1, 21)
    return np.stack([rng.choice(20, 6, p=likely / likely.sum()) for _ in range(rows)])


def test_pair_gain_is_the_same_in_c_and_python():
    """Same weights and counts to the bit, for int32 and int64 routes, one to four
    requests, dead rows, padding, a step or a request without a live row, an unknown
    expert and the halving of the counts when an expert has 4,096 uses. The same again when a
    step is weighed first and counted later."""
    c, py = _pair_pool(_load_native()), _pair_pool()
    later = (_pair_pool(_load_native()), _pair_pool())
    rng = np.random.default_rng(5)
    counted = 0
    for step in range(1000):
        rows = rng.integers(1, 5, size=1 + step % 4)
        names = [f"r{step // 50 + i}" for i in range(rows.size)]
        ids = _routes(rng, int(rows.sum()) + step % 3)
        ids[rng.random(ids.shape) < 0.1] = -1
        if step == 7:
            ids[:] = -1
        elif step == 9:
            ids[0] = 25  # beyond the layer's 20 experts, inside the table
        elif step % 10 == 3:
            ids[: rows[0]] = -1
        counted += int((ids[: rows.sum()] >= 0).any(1).sum())
        for pool, dtype in ((c, np.int32 if step % 2 else np.int64), (py, np.int64)):
            pool.set_step_requests(names, rows)
            pool.update_pair_gain(0, ids.astype(dtype), weigh=step % 7 > 0)
        np.testing.assert_array_equal(c.pair_gain, py.pair_gain)
        np.testing.assert_array_equal(c.own_need, py.own_need)
        for pool in later:
            pool.set_step_requests(names, rows)
            if step % 7 > 0:
                pool.update_pair_gain(0, ids, count=False)
                np.testing.assert_array_equal(pool.pair_gain, c.pair_gain)
            pool.update_pair_gain(0, ids, weigh=False)
            np.testing.assert_array_equal(pool.pair_gain, c.pair_gain)
            np.testing.assert_array_equal(pool.own_need, c.own_need)
    a = c.views[0]
    assert a.pair_steps < counted
    for b in (pool.views[0] for pool in (py, *later)):
        assert a.pair_steps == b.pair_steps
        np.testing.assert_array_equal(a.pair_counts, b.pair_counts)
        np.testing.assert_array_equal(a.pair_uses, b.pair_uses)
        np.testing.assert_array_equal(a.pair_past, b.pair_past)
        np.testing.assert_array_equal(a.own_uses, b.own_uses)


def test_a_later_count_leaves_raised_weights_alone():
    """Copied text raises weights between the weighing and the count. Also where a layer runs
    some rows of several prompts, which are neither weighed nor counted."""
    for native in (_load_native(), None):
        pool = _pair_pool(native)
        ids = _routes(np.random.default_rng(6), 8)
        for rows in ([4, 4], [6, 6]):  # all rows of both requests, and some of them
            pool.set_step_requests(["a", "b"], np.array(rows))
            pool.update_pair_gain(0, ids, count=False)
            pool.pair_gain[0, 5:9] *= 4.0
            pool.own_need[0, 5:9] *= 4.0
            raised, needed = pool.pair_gain.copy(), pool.own_need.copy()
            pool.update_pair_gain(0, ids, weigh=False, weighed=True)
            np.testing.assert_array_equal(pool.pair_gain, raised)
            np.testing.assert_array_equal(pool.own_need, needed)
        pool.update_pair_gain(0, ids, weigh=False)  # a prompt step: no old weights
        assert (pool.pair_gain[0] == 1.0).all() and (pool.own_need[0] == -1.0).all()


@pytest.mark.parametrize("in_c", [False, True])
def test_pair_counts_are_halved_after_many_rows_and_never_overflow(in_c: bool):
    """A table of 16-bit counts: rows of rare experts halve it after PAIR_HALVE_ROWS, one expert
    in every row after PAIR_HALVE_USES, when its count with itself is near 13 a row."""
    rows, uses = slot_cache.PAIR_HALVE_ROWS, slot_cache.PAIR_HALVE_USES
    rare = np.arange(rows).reshape(-1, 1) % 16
    for ids, after in ((rare, rows), (np.zeros((uses, 1), dtype=np.int64), uses)):
        pool = _pair_pool(_load_native() if in_c else None)
        view = pool.views[0]
        pool.set_step_requests(["a"], np.array([after - 1]))
        pool.update_pair_gain(0, ids[: after - 1])
        assert view.pair_steps == after - 1
        top = int(view.pair_counts.max())
        pool.set_step_requests(["a"], np.array([1]))
        pool.update_pair_gain(0, ids[after - 1 : after])
        assert view.pair_steps == after // 2
        assert top // 2 <= view.pair_counts.max() <= (top + 13) // 2
        assert top == 13 * (uses - 1) - 78 if ids is not rare else top < uses
    assert 13 * uses + 13 < 1 << 16


@pytest.mark.parametrize("in_c", [False, True])
def test_pair_counts_do_not_depend_on_the_size_of_the_steps(in_c: bool):
    """The same 96 tokens in steps of 1, 3 and 32 rows, alone or beside another request,
    leave the same counts."""
    text, other = _routes(np.random.default_rng(1), 96), _routes(np.random.default_rng(2), 96)
    counts = {}
    for size in (1, 3, 32):
        for beside in (False, True):
            pool = _pair_pool(_load_native() if in_c else None)
            for at in range(0, 96, size):
                if beside:
                    pool.set_step_requests(["a", "b"], np.array([size, size]))
                    ids = np.concatenate([text[at : at + size], other[at : at + size]])
                else:
                    pool.set_step_requests(["a"], np.array([size]))
                    ids = text[at : at + size]
                pool.update_pair_gain(0, ids)
            counts[size, beside] = pool.views[0].pair_counts
    assert counts[1, False].any()
    for (size, beside), got in counts.items():
        np.testing.assert_array_equal(got, counts[1, beside])


@pytest.mark.parametrize("in_c", [False, True])
def test_a_prompt_step_counts_the_last_rows_of_each_request(in_c: bool):
    """At most PAIR_PROMPT_ROWS rows of each, and the weights stay as they are. A layer
    that ran only some rows of several prompts is not counted."""
    last = slot_cache.PAIR_PROMPT_ROWS
    a, b = _routes(np.random.default_rng(1), last + 40), _routes(np.random.default_rng(2), 30)
    both = np.concatenate([a, b])
    prompt, steps = (_pair_pool(_load_native() if in_c else None) for _ in range(2))
    prompt.set_step_requests(["a", "b"], np.array([len(a), len(b)]))
    prompt.update_pair_gain(0, both[:-1], weigh=False)
    assert prompt.views[0].pair_steps == 0
    prompt.update_pair_gain(0, both, weigh=False)
    assert (prompt.pair_gain == 1.0).all()
    steps.set_step_requests(["a", "b"], np.array([last, len(b)]))
    steps.update_pair_gain(0, both[40:])
    got, want = prompt.views[0], steps.views[0]
    assert got.pair_steps == want.pair_steps == last + len(b)
    np.testing.assert_array_equal(got.pair_counts, want.pair_counts)
    np.testing.assert_array_equal(got.pair_past, want.pair_past)


def test_pair_gain_is_the_mean_over_the_requests():
    """Two requests in one step weigh the experts as the mean of what each would alone."""
    rng = np.random.default_rng(4)
    seen, a, b = _routes(rng, 400), _routes(rng, 2), _routes(rng, 3)

    def gain(ids, rows):
        pool = _pair_pool()
        pool.set_step_requests(["earlier"], np.array([400]))
        pool.update_pair_gain(0, seen)
        pool.set_step_requests([f"r{i}" for i in range(len(rows))], np.array(rows))
        pool.update_pair_gain(0, ids)
        return pool.pair_gain[0].copy()

    np.testing.assert_allclose(
        gain(np.concatenate([a, b]), [2, 3]), (gain(a, [2]) + gain(b, [3])) / 2, rtol=1e-6
    )


@pytest.mark.parametrize("in_c", [False, True])
def test_what_most_prompts_use_keeps_some_weight(in_c: bool):
    """Experts 8..11 run in every prompt, 12..15 in the first only, and none of them in the long
    answer. From the second prompt on, 8..11 keep PROMPT_HELD_WEIGHT; one prompt tells nothing."""
    least = slot_cache.PROMPT_HELD_WEIGHT
    rng = np.random.default_rng(3)
    weights = []
    for prompts in ([[8, 9, 10, 11, 12, 13, 14, 15]], [[8, 9, 10, 11, 12, 13, 14, 15], [8, 9, 10, 11]]):
        pool = _pair_pool(_load_native() if in_c else None)
        for prompt in prompts:
            pool.count_prompt_experts(0, np.array(prompt))
        pool.set_step_requests(["other"], np.array([400]))
        pool.update_pair_gain(0, 8 + _routes(rng, 400) % 8)
        pool.set_step_requests(["answer"], np.array([4]))
        for _ in range(200):
            pool.update_pair_gain(0, _routes(rng, 4) % 8)
        weights.append(pool.pair_gain[0].copy())
    assert weights[0][8:16].max() < least
    np.testing.assert_array_equal(weights[1][8:12], np.float32(least))
    assert weights[1][12:16].max() < least < weights[1][:8].min()


def test_own_uses_come_up_with_the_rows_of_a_request():
    """A new request goes by the use count and half of its own uses. After OWN_ROWS rows, the
    prompt's among them, the use count says half as much, and after a long prompt nearly nothing."""
    pool, half = _pair_pool(), slot_cache.OWN_WEIGHT / 2
    pool.set_step_requests(["short", "long"], np.array([slot_cache.OWN_ROWS, 4000]))
    assert pool.common_share == 1.0 and pool.own_shares.tolist() == [half, half]
    pool.set_step_requests(["short", "long"], np.array([3, 5]))
    assert pool.common_share == pytest.approx(0.25, abs=1e-6)
    np.testing.assert_allclose(pool.own_shares, [1.5 * half, 2 * half], rtol=1e-6)
    pool.set_step_requests(["long"], np.array([5]))  # the other one has ended
    assert pool.common_share < 1e-6 and not pool._goes_by_own_uses()
    pool.set_step_requests(["long", "new"], np.array([5, 20]))
    assert pool.common_share == pytest.approx(0.5, abs=1e-6) and pool._goes_by_own_uses()
    np.testing.assert_allclose(pool.own_shares, [2 * half, half], rtol=1e-6)
    pool.set_step_requests((), np.zeros(0, dtype=np.int64))
    assert pool.common_share == 1.0 and pool.own_shares.size == 0


def test_a_step_of_new_requests_forgets_the_weights_of_ended_texts():
    """A new request beside one that goes on leaves them: that one's layers still need them."""
    pool = _pair_pool()
    pool.set_step_requests(["a"], np.array([3]))
    for names, kept in ((["a", "b"], True), (["b"], True), (["c", "d"], False)):
        pool.pair_gain[:] = 5.0
        pool.set_step_requests(names, np.ones(len(names), dtype=np.int64))
        assert (pool.pair_gain == (5.0 if kept else 1.0)).all()


def test_a_request_that_takes_a_seat_starts_without_rows_before_it():
    """Seats go to the requests used last. The warm-up's steps are not counted."""
    pool = _pair_pool()
    pool.set_step_requests((), np.zeros(0, dtype=np.int64))
    pool.update_pair_gain(0, np.array([[1, 2]]))
    assert not pool.views[0].pair_counts.any() and (pool.pair_gain == 1.0).all()
    for i in range(slot_cache.PAIR_SEATS):
        pool.set_step_requests([f"r{i}"], np.array([1]))
        pool.update_pair_gain(0, np.array([[1, 2]]))
    pool.set_step_requests(["r0", "new"], np.array([1, 1]))
    assert pool.pair_seats.tolist() == [0, 1]
    past, own = pool.views[0].pair_past, pool.views[0].own_uses
    assert past[0, -1].tolist() == [1, 2] and (past[1] == -1).all()
    assert past[2, -1].tolist() == [1, 2]
    assert own[0, 1] == own[2, 1] == 1.0 and not own[1].any()
    assert pool._seat_rows[:3].tolist() == [2.0, 1.0, 1.0]  # with the step that was just named
    assert pool.own_shares[1] == slot_cache.OWN_WEIGHT / 2 < pool.own_shares[0]


@pytest.mark.parametrize("in_c", [False, True])
def test_several_requests_go_by_their_own_uses(in_c: bool):
    """Each request's uses, halved every 24 of its rows, times its own weights, summed. One
    alone goes by the use count, but its uses are counted for the step that a second joins."""
    rng = np.random.default_rng(6)
    text = {"a": _routes(rng, 160) % 8, "b": 8 + _routes(rng, 160) % 8}
    pool = _pair_pool(_load_native() if in_c else None)
    past = {name: np.zeros(32) for name in text}
    for step in range(40):
        now = ["a", "b"] if step % 20 >= 10 else ["a"]
        rows = [1 + (step + i) % 4 for i in range(len(now))]
        ids = [text[name][step : step + n] for name, n in zip(now, rows)]
        weights = []
        for one, n, name in zip(ids, rows, now):  # what each would weigh alone, before it counts
            alone = copy.deepcopy(pool.views[0]) if pool.views[0].pair_counts is not None else None
            past[name] = past[name] * 0.5 ** (n / 24) + np.bincount(one.ravel(), minlength=32)
            if alone is not None:
                other = _pair_pool()
                other.views[0], other.pair_ends = alone, np.array([n], np.int32)
                other.pair_seats = np.zeros(1, np.int32)
                other.own_shares = np.ones(1, np.float32)
                other.update_pair_gain(0, one)
                weights.append(other.pair_gain[0].astype(np.float64))
        pool.set_step_requests(now, np.array(rows))
        assert pool._goes_by_own_uses() == (len(now) == 2)
        pool.update_pair_gain(0, np.concatenate(ids))
        if weights:
            shares = pool.own_shares.astype(np.float64)
            want = sum(part * past[name] * w for part, name, w in zip(shares, now, weights))
            np.testing.assert_allclose(pool.own_need[0], want, rtol=1e-4)
    assert (pool.own_need[1] == -1.0).all()  # that layer has not run


@pytest.mark.parametrize("requests", [1, 2])
def test_victims_by_own_uses_are_the_same_in_c_and_python(requests: int):
    """One request: the use count times the weights, whatever ``own_need`` holds. Two: their own
    uses beside what is left of the use count, but for the layer that has none (-1), which goes on
    by the use count."""
    c, py = _pair_pool(_load_native()), _pair_pool()
    _open_reader(c)
    rng = np.random.default_rng(8)
    differs = 0
    for _ in range(200):
        layer, score = rng.integers(0, 2, 16), rng.random(16) * 8
        gain, need = rng.random((2, 32)) * 3, rng.random((2, 32)) * 8
        need[1] = -1.0
        for pool in (c, py):
            # The experts of the turn before have taken five slots.
            pool.slot_owner_expert[:], pool.slot_probationary[:] = np.arange(16), False
            pool.slot_owner_layer[:], pool.slot_score[:] = layer, score
            pool.slot_ready_np[:] = pool.slot_last_call[:] = 1
            pool.layer_slot_count[:] = 16
            pool.lru_window_frac = 1.0  # no window: the values alone decide
            pool.pair_gain[:], pool.own_need[:] = gain, need
            pool.set_step_requests([f"r{i}" for i in range(requests)], np.ones(requests, np.int64))
            pool.pair_gain[:], pool.own_need[:] = gain, need  # new requests have reset them
        picked = [
            sorted(pool.allocate_slots(1, range(5), stream_synced=True, tick=2)[1])
            for pool in (c, py)
        ]
        assert picked[0] == picked[1]
        experts = np.arange(16)
        by_count = (score + 0.05) * gain[layer, experts]
        assert c.common_share == py.common_share
        both = need[layer, experts] + (score * c.common_share + 0.05) * gain[layer, experts]
        by_own = np.where(layer == 0, both, by_count)
        chance = np.minimum((by_own if requests == 2 else by_count) / 32.05, 1.0)
        ahead = np.where(layer == 0, 0.5, 1.0)  # layer 1 runs, layer 0 is next
        keep = 100 / (ahead + 1 / chance)
        assert picked[0] == sorted(np.argsort(keep)[:5].tolist())
        alone = 100 / (ahead + np.maximum(32.05 / by_count, 1.0))
        differs += picked[0] != sorted(np.argsort(alone)[:5].tolist())
    assert differs > 100 if requests == 2 else differs == 0


@pytest.mark.parametrize("in_c", [False, True])
def test_two_nodes_choose_the_same_victims(in_c: bool):
    """The same steps on two nodes, one of which counts the pairs later: requests that come, end
    and come back, long and short, 200 of them over 64 seats."""
    native = _load_native() if in_c else None
    nodes = [_pair_pool(native) for _ in range(2)]
    if in_c:
        for pool in nodes:
            _open_reader(pool)
    rng = np.random.default_rng(12)
    several = 0
    for step in range(600):
        names = [f"r{i}" for i in range(step // 3, step // 3 + 1 + step % 4)] + ["stays"] * (step % 5 > 0)
        # At most PAIR_PROMPT_ROWS a request: a longer one runs as a prompt, which only counts its last rows.
        rows = rng.integers(1, 6, len(names)) + 200 * (rng.random(len(names)) < 0.05)
        ids = _routes(rng, int(rows.sum()))
        missing = sorted(rng.choice(16, 3, replace=False).tolist())
        picked = []
        for pool, later in zip(nodes, (False, True)):
            pool.set_step_requests(names, rows)
            pool.update_pair_gain(0, ids, count=not later)
            pool.slot_score[:16] = np.random.default_rng(step).random(16) * 8
            pool.slot_owner_layer[:], pool.slot_owner_expert[:] = 0, np.arange(16)
            pool.slot_ready_np[:], pool.slot_probationary[:] = 1, False
            pool.layer_slot_count[:] = [16, 0]
            picked.append(pool.allocate_slots(1, missing, stream_synced=True, tick=step + 2))
            if later:
                pool.update_pair_gain(0, ids, weigh=False, weighed=True)
        assert picked[0] == picked[1]
        assert nodes[0].common_share == nodes[1].common_share
        np.testing.assert_array_equal(nodes[0].own_need, nodes[1].own_need)
        several += nodes[0]._goes_by_own_uses()
    np.testing.assert_array_equal(nodes[0]._seat_rows, nodes[1]._seat_rows)
    assert several > 300


def test_a_step_counts_the_rows_that_run_not_the_drafts_its_budget_left_out(monkeypatch):
    """Four requests with five drafts each, of which the budget admits three in all: the
    batch still says six rows each, the layers run seven rows and padding."""
    from spark_ds41.model.model_state import DeepseekV41ModelState

    pool = _pair_pool()
    pool.pause_first_fill = lambda: None
    pool.memory_slots = 0
    monkeypatch.setattr(GlobalExpertSlotPool, "_active_pool", pool)
    state = object.__new__(DeepseekV41ModelState)
    state.__dict__["_live_requests"] = set("abcd")
    state._prepare_slot_memory(
        SimpleNamespace(
            num_reqs=4,
            req_ids=list("abcd"),
            num_scheduled_tokens=np.full(4, 6),
            query_start_loc_np=np.array([0, 2, 4, 6, 7, 7, 7]),
            num_computed_prefill_tokens_np=np.full(4, 100),
            prefill_len_np=np.full(4, 100),
        )
    )
    assert pool.pair_ends.tolist() == [2, 4, 6, 7]
    ids = _routes(np.random.default_rng(5), 8)
    ids[7] = -1
    pool.pair_gain[0] = 7.0
    pool.update_pair_gain(0, ids)
    assert (pool.pair_gain[0] != 7.0).all()
    assert pool.views[0].pair_steps == 7
    # A layer that runs fewer rows than the requests have weighs nothing.
    pool.update_pair_gain(0, ids[:5])
    assert (pool.pair_gain[0] == 1.0).all() and pool.views[0].pair_steps == 7
