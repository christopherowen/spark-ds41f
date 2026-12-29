# SPDX-License-Identifier: Apache-2.0
"""Tests for TP1/TP2 on-demand fast vision offload, live rejected-draft heat
rollback wiring, Direct-to-SparkNet through slot_cache, and TP2 SP weight gating."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spark_ds41.expert_slots.cache import (
    ExpertPackMeta,
    GlobalExpertSlotPool,
    pack_layer_experts,
)
from spark_ds41.expert_slots.vision_offload import VisionTowerOffloader
from spark_ds41.tilelang import linear
from spark_ds41.tilelang.moe import MoeExpertsV41Plan


def _small_vision_config():
    return SimpleNamespace(
        vision_dim=256,
        vision_patch_size=16,
        vision_n_heads=4,
        vision_inter_dim=512,
        vision_n_layers=2,
        vision_downsample_ratio=2,
        vision_rope_theta=10000.0,
        vision_max_n_token=256,
        hidden_size=256,
        _name_or_path="unit-test-ds41-vl",
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_vision_offload_zero_ulp_parity_idle_zero_bytes_and_warm_reuse(tmp_path: Path):
    """Verify VisionTowerOffloader (1) produces strict 0-ULP (torch.equal) vision +
    aligner outputs vs resident weights, (2) holds 0 parameter bytes resident while
    idle, and (3) reuses the cached pack file on warm boot."""
    from spark_ds41.model.tilelang_vision import (
        DeepseekV4Aligner,
        DeepseekV4ViT,
        encode_images,
    )

    cfg = _small_vision_config()
    torch.manual_seed(1234)
    vision = DeepseekV4ViT(cfg, tp_size=1, tp_rank=0).to("cuda")
    aligner = DeepseekV4Aligner(cfg, tp_size=1, tp_rank=0).to("cuda")
    with torch.no_grad():
        for p in list(vision.parameters()) + list(aligner.parameters()):
            p.normal_(0.0, 0.02)

    # Two images: 4x4 and 6x4 patches
    vit_grid = [(4, 4), (6, 4)]
    total_patches = sum(h * w for h, w in vit_grid)
    patch_dim = 3 * cfg.vision_patch_size**2
    patches = torch.randn(total_patches, patch_dim, dtype=torch.bfloat16, device="cuda")

    vision._bind(vision.kernel_calls())
    aligner._bind(aligner.kernel_calls())
    # 1) Reference output from resident weights
    ref_embeds = [t.clone() for t in encode_images(vision, aligner, patches, vit_grid)]
    torch.cuda.synchronize()

    # 2) Offload to disk -> 0 bytes resident while idle
    offloader = VisionTowerOffloader(
        vision,
        aligner,
        cache_dir=tmp_path,
        tp_size=1,
        tp_rank=0,
        checkpoint_key="test-ckpt",
    )
    expected_bytes = offloader.total_param_bytes
    assert expected_bytes > 0
    freed = offloader.offload_to_disk()
    assert freed == expected_bytes
    assert offloader.is_offloaded is True
    assert offloader.pack_path.is_file()
    assert all(p.numel() == 0 for p in vision.parameters())
    assert all(p.numel() == 0 for p in aligner.parameters())
    # Dtype preserved on placeholders so vl_model can cast patches before materialize()
    assert aligner.w1.weight.dtype == torch.bfloat16

    # 3) On-demand materialize -> strict 0-ULP bit-identical outputs, then back to 0 bytes
    with offloader.materialize():
        got_embeds = [t.clone() for t in encode_images(vision, aligner, patches, vit_grid)]
    torch.cuda.synchronize()

    assert offloader.load_count == 1
    assert offloader.last_load_ms > 0.0
    assert len(got_embeds) == len(ref_embeds)
    for r_t, g_t in zip(ref_embeds, got_embeds, strict=True):
        assert torch.equal(r_t, g_t)
    # Released immediately after context exit
    assert all(p.numel() == 0 for p in vision.parameters())
    assert all(p.numel() == 0 for p in aligner.parameters())

    # 4) Warm boot reuse: reload same weights, verify pack file mtime unchanged on warm hit
    mtime_before = offloader.pack_path.stat().st_mtime_ns
    with offloader.materialize():
        warm_off = VisionTowerOffloader(
            vision,
            aligner,
            cache_dir=tmp_path,
            tp_size=1,
            tp_rank=0,
            checkpoint_key="test-ckpt",
        )
        assert warm_off.pack_path == offloader.pack_path
        # Verify existing pack spot-check succeeds without rewriting
        assert warm_off._verify_existing_pack(
            __import__(
                "spark_ds41.expert_slots.vision_offload", fromlist=["_compute_spot_digest_from_params"]
            )._compute_spot_digest_from_params(warm_off._specs)
        )
    assert offloader.pack_path.stat().st_mtime_ns == mtime_before


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_async_rejected_draft_rollback_mixed_short_prefill_and_spec_decode(
    tmp_path: Path,
):
    """Verify schedule_rejected_draft_rollback_gpu + apply_pending_rejected_draft_rollback
    handle mixed batches (req 0 short prefill num_rejected=0; req 1 spec decode
    num_rejected=2) cleanly without false-rolling-back prompt rows."""
    hidden = 256
    intermediate = 128
    topk = 2
    num_experts = 16
    total_slots = 12

    gen = torch.Generator(device="cuda").manual_seed(9501)
    w13 = torch.randint(0, 256, (num_experts, 2 * intermediate, hidden // 2), dtype=torch.uint8, device="cuda", generator=gen).view(torch.int8)
    s13 = torch.randint(125, 129, (num_experts, 2 * intermediate, hidden // 32), dtype=torch.uint8, device="cuda", generator=gen)
    w2 = torch.randint(0, 256, (num_experts, hidden, intermediate // 2), dtype=torch.uint8, device="cuda", generator=gen).view(torch.int8)
    s2 = torch.randint(125, 129, (num_experts, hidden, intermediate // 32), dtype=torch.uint8, device="cuda", generator=gen)

    pool_plan = MoeExpertsV41Plan(
        num_experts, topk, hidden, intermediate, swiglu_limit=7.0,
        out_dtype=torch.bfloat16, num_slots=total_slots, narrow_codes=False, slot_map=True,
    )
    pool_plan.declare_kernels()
    meta = ExpertPackMeta.from_plan(pool_plan)
    p0 = pack_layer_experts(tmp_path / "mix_l0.bin", meta, *pool_plan.prepare_weights(w13, s13, w2, s2))

    pool = GlobalExpertSlotPool(meta, total_slots=total_slots, prefill_protect_rows=8)
    try:
        v0 = pool.register_layer(meta=meta, pack_path=p0)
        v0.preload_experts_from_disk([0, 1, 2, 3, 4])
        for e in (0, 1, 2, 3, 4):
            s = int(v0.expert_to_slot_np[e])
            v0.expert_scores[e] = 2.0
            pool.slot_score[s] = 2.0
            pool.slot_last_call[s] = 40
        pool.call_counter = 100

        # Batch of 5 rows:
        #   Req 0 (rows 0..1): short prefill (2 tokens, num_rejected=0) -> experts [0,1], [1,2]
        #   Req 1 (rows 2..4): spec verify (1 verified + 2 drafts, num_rejected=2) ->
        #       row 2 (accepted): [0, 3]
        #       row 3 (REJECTED): [4, 9 (cold)]
        #       row 4 (REJECTED): [4, 10 (cold)]
        rows = 5
        x_q = linear.cast_mxfp8(torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda"))
        ids = torch.tensor([[0, 1], [1, 2], [0, 3], [4, 9], [4, 10]], dtype=torch.int32, device="cuda")
        tw = torch.softmax(torch.randn(rows, topk, dtype=torch.float32, device="cuda"), dim=-1)
        out = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")

        v0.run(pool_plan, x_q, ids, tw, out)
        assert pool.has_pending_step_heat_journal()

        fake_batch = SimpleNamespace(
            num_reqs=2,
            query_start_loc_np=np.array([0, 2, 5], dtype=np.int32),
            num_scheduled_tokens=np.array([2, 3], dtype=np.int32),
        )
        num_rejected_gpu = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
        pool.schedule_rejected_draft_rollback_gpu(num_rejected_gpu, fake_batch)
        n_rb = pool.apply_pending_rejected_draft_rollback()
        assert n_rb == 3  # experts 4, 9, 10 rolled back; short-prefill [0,1,2] & accepted [3] kept!

        decayed_2 = 2.0 * float(pool._decay)
        # Req 0 short prefill expert 2 kept its +1.0 heat!
        assert float(v0.expert_scores[2]) == pytest.approx(decayed_2 + 1.0, abs=1e-4)
        # Req 1 accepted expert 3 kept its +1.0 heat!
        assert float(v0.expert_scores[3]) == pytest.approx(decayed_2 + 1.0, abs=1e-4)
        # Req 1 rejected-only resident expert 4 reverted to pre-hit score & last_call!
        s4 = int(v0.expert_to_slot_np[4])
        assert float(v0.expert_scores[4]) == pytest.approx(decayed_2, abs=1e-4)
        assert int(pool.slot_last_call[s4]) == 40
        # Req 1 rejected-only cold misses 9 & 10 demoted to probationary!
        for ce in (9, 10):
            sc = int(v0.expert_to_slot_np[ce])
            assert sc >= 0 and bool(pool.slot_probationary[sc]) is True
    finally:
        pool.close()


def test_direct_roce_passthrough_through_slot_cache_and_tp2_sp_gate(monkeypatch):
    """Verify (1) TileLangExperts forwards _direct_roce_handle through slot_cache
    and marks _direct_roce_fired=True for target layers (never for nowait_decode),
    and (2) TP2 SP WO-B replication is gated off when expert_offload is enabled."""
    from spark_ds41 import cluster_features
    from spark_ds41.model.attention import DeepseekV4Attention
    from spark_ds41.tilelang.moe_experts import TileLangExperts

    # 1) Direct-to-SparkNet pass-through check on TileLangExperts.apply
    seen_handles = []

    class _FakeSlotCache:
        nowait_decode = False

        def run(self, plan, x, topk_ids, topk_weights, out, ws, shared, *, direct_roce=None, **kw):
            seen_handles.append(direct_roce)
            return out

    dummy_handle = object()
    fake_self = SimpleNamespace(
        _is_zero_shard=False,
        defer_combine=False,
        fold_shared=False,
        combine_addend=None,
        _slot_cache=_FakeSlotCache(),
        _plan=SimpleNamespace(_uses_column_strips=lambda _m: False),
        _next_lookahead=None,
        _direct_roce_handle=dummy_handle,
        _direct_roce_fired=False,
        _tails=(None, None),
        _bases=(None, None),
        _codes_2bit=(None, None),
        _narrow=(None, None),
        w1_scale=None,
        w2_scale=None,
    )
    x = torch.zeros((2, 16), dtype=torch.bfloat16)
    tw = torch.ones((2, 2), dtype=torch.float32)
    ti = torch.zeros((2, 2), dtype=torch.int32)
    out = torch.empty((2, 16), dtype=torch.bfloat16)
    monkeypatch.setattr(
        "spark_ds41.tilelang.moe_experts._provided_mxfp8", lambda t: t
    )
    ws2 = torch.empty((64,), dtype=torch.uint8)
    TileLangExperts.apply(fake_self, out, x, None, None, tw, ti, None, 8, None, None, None, None, ws2, None, None)
    assert seen_handles == [dummy_handle]
    assert fake_self._direct_roce_fired is True

    # 2) TP2 SP WO-B replication gate check
    fake_attn = SimpleNamespace(
        is_draft=False,
        is_ced_decoder=False,
        n_groups=16,
        n_local_groups=8,
        config=SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace(original_o_groups=16))),
    )
    monkeypatch.setattr(
        "spark_ds41.model.attention.get_tensor_model_parallel_world_size", lambda: 2
    )
    monkeypatch.setattr(
        cluster_features,
        "get_expert_offload_config",
        lambda *_a, **_kw: cluster_features.ExpertOffloadConfig(global_slots=10240),
    )
    assert DeepseekV4Attention._sp_wo_rank_groups(fake_attn) == ()

    # When offload is disabled, TP2 still returns normal groups
    monkeypatch.setattr(
        cluster_features,
        "get_expert_offload_config",
        lambda *_a, **_kw: cluster_features.ExpertOffloadConfig(),
    )
    assert DeepseekV4Attention._sp_wo_rank_groups(fake_attn) == (8, 8)
