# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the recurrent-depth loop adapter runtime (`spark_ds41.model.loop`)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file as save_safetensors


def _load_loop_module():
    path = Path(__file__).resolve().parents[2] / "spark_ds41" / "model" / "loop.py"
    spec = importlib.util.spec_from_file_location("spark_ds41_loop_under_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


loop_mod = _load_loop_module()


def test_config_from_env_inert_and_validation(monkeypatch):
    for var in (
        "VLLM_DS41_LOOP_DIR",
        "DSV41_LOOP_DIR",
        "VLLM_DS41_LOOP_DEPTH",
        "DSV41_LOOP_DEPTH",
        "VLLM_DS41_LOOP_ZERO",
        "DSV41_LOOP_ZERO",
        "VLLM_DS41_LOOP_CD_OMEGA",
        "DSV41_LOOP_CD_OMEGA",
        "VLLM_DS41_LOOP_CD_REF",
        "DSV41_LOOP_CD_REF",
        "VLLM_DS41_LOOP_ANCHOR_ONLY",
        "DSV41_LOOP_ANCHOR_ONLY",
    ):
        monkeypatch.delenv(var, raising=False)

    assert loop_mod.LoopRuntimeConfig.from_env() is None
    assert loop_mod.create_loop_runtime(5120, 4) is None

    monkeypatch.setenv("VLLM_DS41_LOOP_DEPTH", "2")
    with pytest.raises(ValueError, match="requires VLLM_DS41_LOOP_DIR"):
        loop_mod.LoopRuntimeConfig.from_env()

    monkeypatch.setenv("VLLM_DS41_LOOP_DIR", "/tmp/nonexistent")
    monkeypatch.setenv("VLLM_DS41_LOOP_CD_REF", "bad")
    with pytest.raises(ValueError, match="must be 'prev' or 'first'"):
        loop_mod.LoopRuntimeConfig.from_env()

    monkeypatch.setenv("VLLM_DS41_LOOP_CD_REF", "first")
    monkeypatch.setenv("VLLM_DS41_LOOP_CD_OMEGA", "0.3")
    monkeypatch.setenv("VLLM_DS41_LOOP_ZERO", "1")
    cfg = loop_mod.LoopRuntimeConfig.from_env()
    assert cfg is not None
    assert cfg.depth == 2
    assert cfg.zero is True
    assert cfg.cd_omega == pytest.approx(0.3)
    assert cfg.cd_ref == "first"


def test_entry_apply_chunked_parity_and_zero_identity():
    torch.manual_seed(0)
    t_len = loop_mod.ENTRY_CHUNK_TOKENS + 37
    hc, d, r = 4, 32, 8
    anchor = torch.randn(t_len, hc, d, dtype=torch.bfloat16)
    state = torch.randn(t_len, hc, d, dtype=torch.bfloat16)
    gs = torch.randn(hc, d, dtype=torch.float32) * 0.05
    gm = torch.randn(hc, d, dtype=torch.float32) * 0.05
    a = torch.randn(2 * d, r, dtype=torch.float32) * 0.1
    b = torch.randn(r, d, dtype=torch.float32) * 0.1

    out_chunked = loop_mod.entry_apply(anchor, state, gs, gm, a, b)
    out_full = loop_mod._entry_apply_chunk(anchor, state, gs, gm, a, b)
    assert torch.equal(out_chunked, out_full)

    zero_out = loop_mod.entry_apply(
        anchor,
        state,
        torch.zeros_like(gs),
        torch.zeros_like(gm),
        a,
        b,
        zero_short_circuit=False,
    )
    assert torch.equal(zero_out, anchor)


def test_loop_cd_chunked_parity_and_zero_omega():
    torch.manual_seed(1)
    t_len = loop_mod.ENTRY_CHUNK_TOKENS + 19
    hc, d = 4, 32
    final = torch.randn(t_len, hc, d, dtype=torch.bfloat16)
    ref = torch.randn(t_len, hc, d, dtype=torch.bfloat16)

    assert loop_mod.loop_cd(final, ref, 0.0) is final

    out = loop_mod.loop_cd(final, ref, 0.3)
    mf = final.to(torch.float32)
    rf = ref.to(torch.float32)
    pushed = mf + 0.3 * (mf - rf)
    expected = (pushed * (loop_mod._rms(mf) / loop_mod._rms(pushed))).to(final.dtype)
    assert torch.equal(out, expected)


def test_lora_and_grouped_wo_a_chunked_parity():
    torch.manual_seed(2)
    t_len = loop_mod.LORA_CHUNK_TOKENS + 29
    x = torch.randn(t_len, 48, dtype=torch.bfloat16)
    a = torch.randn(48, 8, dtype=torch.float32) * 0.1
    b = torch.randn(8, 64, dtype=torch.float32) * 0.1

    out = loop_mod.lora_delta(x, a, b, 2.0, torch.bfloat16)
    expected = (torch.matmul(torch.matmul(x.to(torch.float32), a), b) * 2.0).to(
        torch.bfloat16
    )
    assert torch.equal(out, expected)

    xg = torch.randn(t_len, 3, 32, dtype=torch.bfloat16)
    ag = torch.randn(3, 32, 4, dtype=torch.float32) * 0.1
    bg = torch.randn(3, 4, 24, dtype=torch.float32) * 0.1
    out_g = loop_mod.grouped_wo_a_lora_delta(xg, ag, bg, 2.0, torch.bfloat16)
    exp_g = (
        torch.bmm(torch.bmm(xg.to(torch.float32).transpose(0, 1), ag), bg).transpose(
            0, 1
        )
        * 2.0
    ).to(torch.bfloat16)
    assert torch.equal(out_g, exp_g)


def _write_synthetic_sushi_bundle(tmp_path: Path) -> Path:
    torch.manual_seed(3)
    d, hc, r_e, r_l = 32, 4, 8, 4
    q_rank, kv_dim = 16, 12
    o_groups, heads_per_group, head_dim = 8, 2, 8
    n_heads = o_groups * heads_per_group
    group_in, group_out = heads_per_group * head_dim, 12
    shared_inter = 18

    entry_tensors: dict[str, torch.Tensor] = {}
    for p in (1, 2):
        entry_tensors[f"entry.p{p}.gs"] = torch.randn(hc, d, dtype=torch.float32) * 0.05
        entry_tensors[f"entry.p{p}.gm"] = torch.randn(hc, d, dtype=torch.float32) * 0.05
        entry_tensors[f"entry.p{p}.a"] = (
            torch.randn(2 * d, r_e, dtype=torch.float32) * 0.1
        )
        entry_tensors[f"entry.p{p}.b"] = torch.randn(r_e, d, dtype=torch.float32) * 0.1
    save_safetensors(entry_tensors, str(tmp_path / "entry.safetensors"))

    targets = ["wq_a", "wkv", "wq_b", "wo_a", "wo_b", "shexp_w1", "shexp_w3", "shexp_w2"]
    for sub, lid in (("core", 24), ("coda", 36)):
        sub_dir = tmp_path / sub
        sub_dir.mkdir(parents=True, exist_ok=True)
        p = f"layers.{lid}"
        ad: dict[str, torch.Tensor] = {
            f"{p}.attn.wq_a.lora_a": torch.randn(d, r_l) * 0.1,
            f"{p}.attn.wq_a.lora_b": torch.randn(r_l, q_rank) * 0.1,
            f"{p}.attn.wkv.lora_a": torch.randn(d, r_l) * 0.1,
            f"{p}.attn.wkv.lora_b": torch.randn(r_l, kv_dim) * 0.1,
            f"{p}.attn.wq_b.lora_a": torch.randn(q_rank, r_l) * 0.1,
            f"{p}.attn.wq_b.lora_b": torch.randn(r_l, n_heads * head_dim) * 0.1,
            f"{p}.attn.wo_b.lora_a": torch.randn(o_groups * group_out, r_l) * 0.1,
            f"{p}.attn.wo_b.lora_b": torch.randn(r_l, d) * 0.1,
            f"{p}.ffn.shared_experts.w1.lora_a": torch.randn(d, r_l) * 0.1,
            f"{p}.ffn.shared_experts.w1.lora_b": torch.randn(r_l, shared_inter) * 0.1,
            f"{p}.ffn.shared_experts.w3.lora_a": torch.randn(d, r_l) * 0.1,
            f"{p}.ffn.shared_experts.w3.lora_b": torch.randn(r_l, shared_inter) * 0.1,
            f"{p}.ffn.shared_experts.w2.lora_a": torch.randn(shared_inter, r_l) * 0.1,
            f"{p}.ffn.shared_experts.w2.lora_b": torch.randn(r_l, d) * 0.1,
        }
        for g in range(o_groups):
            ad[f"{p}.attn.wo_a.g{g}.lora_a"] = torch.randn(group_in, r_l) * 0.1
            ad[f"{p}.attn.wo_a.g{g}.lora_b"] = torch.randn(r_l, group_out) * 0.1
        save_safetensors(ad, str(sub_dir / "adapter.safetensors"))
        (sub_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "adapter_layers": [lid],
                    "wo_a_groups": o_groups,
                    "targets": targets,
                }
            )
        )

    (tmp_path / "loop.json").write_text(
        json.dumps(
            {
                "format": "sushi-dsv41-loop-v1",
                "core": [24, 36],
                "passes": 3,
                "hidden": d,
                "hc_mult": hc,
                "entry_rank": r_e,
                "lora_rank": r_l,
                "lora_scale": 2.0,
                "control": False,
            }
        )
    )
    return tmp_path


def test_tp3_trimmed_group_sharding_and_zero_anchor_modes(tmp_path: Path):
    bundle_dir = _write_synthetic_sushi_bundle(tmp_path)
    bundle = loop_mod.load_loop_bundle(bundle_dir)
    raw = bundle.core_lora[24]

    # TP=3 over o_groups=8 pads to 9 -> per-rank group counts (3, 3, 2).
    o_groups_total = 8
    padded_local_groups = 3
    group_counts = (3, 3, 2)
    tp_world = 3

    torch.manual_seed(7)
    t_len = 5
    x_wo_a = torch.randn(t_len, o_groups_total, 16, dtype=torch.bfloat16)
    x_wo_b = torch.randn(t_len, o_groups_total * 12, dtype=torch.bfloat16)
    x_w2 = torch.randn(t_len, 18, dtype=torch.bfloat16)

    full_wo_a = loop_mod.grouped_wo_a_lora_delta(
        x_wo_a, raw.wo_a[0], raw.wo_a[1], bundle.lora_scale, torch.bfloat16
    )
    full_wo_b = loop_mod.lora_delta(
        x_wo_b, raw.wo_b[0], raw.wo_b[1], bundle.lora_scale, torch.bfloat16
    )
    full_w2 = loop_mod.lora_delta(
        x_w2, raw.w2[0], raw.w2[1], bundle.lora_scale, torch.bfloat16
    )

    wo_a_parts = []
    wo_b_sum = torch.zeros_like(full_wo_b, dtype=torch.float32)
    w2_sum = torch.zeros_like(full_w2, dtype=torch.float32)

    for rank, g_cnt in enumerate(group_counts):
        g_start = rank * padded_local_groups
        sharded = loop_mod.ShardedLayerLoRA(
            raw,
            scale=bundle.lora_scale,
            tp_rank=rank,
            tp_size=tp_world,
            group_start=g_start,
            group_count=g_cnt,
            heads_per_group=2,
            head_dim=8,
            o_lora_rank=12,
            shexp_local_inter=6,
            device=torch.device("cpu"),
        )
        assert sharded.wo_a is not None
        assert sharded.wo_a[0].shape[0] == g_cnt
        wo_a_parts.append(
            loop_mod.grouped_wo_a_lora_delta(
                x_wo_a[:, g_start : g_start + g_cnt],
                sharded.wo_a[0],
                sharded.wo_a[1],
                sharded.scale,
                torch.bfloat16,
            )
        )
        assert sharded.wo_b is not None
        wo_b_sum += loop_mod.lora_delta(
            x_wo_b[:, g_start * 12 : (g_start + g_cnt) * 12],
            sharded.wo_b[0],
            sharded.wo_b[1],
            sharded.scale,
            torch.float32,
        )
        assert sharded.w2 is not None
        w2_sum += loop_mod.lora_delta(
            x_w2[:, rank * 6 : (rank + 1) * 6],
            sharded.w2[0],
            sharded.w2[1],
            sharded.scale,
            torch.float32,
        )

    assert torch.equal(torch.cat(wo_a_parts, dim=1), full_wo_a)
    assert torch.allclose(wo_b_sum.to(torch.bfloat16), full_wo_b, atol=1e-2, rtol=1e-2)
    assert torch.allclose(w2_sum.to(torch.bfloat16), full_w2, atol=1e-2, rtol=1e-2)

    zero_bundle = loop_mod.load_loop_bundle(bundle_dir, zero=True)
    assert zero_bundle.entries[1].is_zero is True
    assert torch.count_nonzero(zero_bundle.core_lora[24].wq_a[1]) == 0

    anc_entry = bundle.entries[1].anchor_only()
    assert torch.count_nonzero(anc_entry.gs) == 0
    assert torch.count_nonzero(anc_entry.a[:32]) == 0
    assert torch.count_nonzero(anc_entry.a[32:]) > 0


def test_dequant_mxfp8_and_lora_delta_mxfp8_parity():
    torch.manual_seed(11)
    rows = loop_mod.LORA_CHUNK_TOKENS + 23
    padded = rows + 13
    k = 192  # 6 blocks of 32; 4 * ceil(6/4) = 8 scale bytes/row (2 padding bytes)
    n_blocks = k // 32

    vals_f32 = (torch.randint(-7, 8, (padded, k), dtype=torch.int32).to(torch.float32)) * 0.25
    values = vals_f32.to(torch.float8_e4m3fn)
    # Mix normal UE8M0 exponents (124..130) plus e=0 (subnormal 2^-127) and non-zero padding bytes
    scales = torch.full((padded, 8), 200, dtype=torch.uint8)
    exps = torch.randint(124, 131, (padded, n_blocks), dtype=torch.uint8)
    exps[0, 0] = 0
    scales[:, :n_blocks] = exps

    deq = loop_mod.dequant_mxfp8_f32(values, scales, rows)
    assert deq.shape == (rows, k)
    expected_scales = torch.pow(2.0, exps[:rows].to(torch.float32) - 127.0)
    expected = (
        values[:rows].to(torch.float32).view(rows, n_blocks, 32)
        * expected_scales.unsqueeze(-1)
    ).view(rows, k)
    assert torch.equal(deq, expected)

    a = torch.randn(k, 16, dtype=torch.float32) * 0.05
    b = torch.randn(16, 48, dtype=torch.float32) * 0.05
    out_mxfp8 = loop_mod.lora_delta_mxfp8(
        values, scales, rows, a, b, 2.0, torch.bfloat16
    )
    out_ref = loop_mod.lora_delta_f32(expected, a, b, 2.0, torch.bfloat16)
    assert torch.equal(out_mxfp8, out_ref)

    # Also verify small decode path (rows <= LORA_CHUNK_TOKENS) and scale=1.0 folded path
    out_dec = loop_mod.lora_delta_mxfp8(
        values, scales, 17, a, b * 2.0, 1.0, torch.bfloat16
    )
    assert torch.equal(out_dec, out_ref[:17])


def test_five_target_fused_adapter_load_and_scale_folding(tmp_path: Path):
    torch.manual_seed(13)
    d, hc, r_e, r_l = 32, 4, 8, 8
    q_rank, kv_dim = 16, 12
    o_groups, heads_per_group, head_dim, group_out = 8, 2, 8, 12
    n_heads = o_groups * heads_per_group
    shared_inter = 18

    save_safetensors(
        {
            "entry.p1.gs": torch.randn(hc, d, dtype=torch.float32) * 0.05,
            "entry.p1.gm": torch.randn(hc, d, dtype=torch.float32) * 0.05,
            "entry.p1.a": torch.randn(2 * d, r_e, dtype=torch.float32) * 0.1,
            "entry.p1.b": torch.randn(r_e, d, dtype=torch.float32) * 0.1,
        },
        str(tmp_path / "entry.safetensors"),
    )
    five_targets = ["wq_a", "wkv", "wq_b", "wo_b", "shexp_w2"]
    sub_dir = tmp_path / "core"
    sub_dir.mkdir(parents=True, exist_ok=True)
    p = "layers.24"
    save_safetensors(
        {
            f"{p}.attn.wq_a.lora_a": torch.randn(d, r_l) * 0.1,
            f"{p}.attn.wq_a.lora_b": torch.randn(r_l, q_rank) * 0.1,
            f"{p}.attn.wkv.lora_a": torch.randn(d, r_l) * 0.1,
            f"{p}.attn.wkv.lora_b": torch.randn(r_l, kv_dim) * 0.1,
            f"{p}.attn.wq_b.lora_a": torch.randn(q_rank, r_l) * 0.1,
            f"{p}.attn.wq_b.lora_b": torch.randn(r_l, n_heads * head_dim) * 0.1,
            f"{p}.attn.wo_b.lora_a": torch.randn(o_groups * group_out, r_l) * 0.1,
            f"{p}.attn.wo_b.lora_b": torch.randn(r_l, d) * 0.1,
            f"{p}.ffn.shared_experts.w2.lora_a": torch.randn(shared_inter, r_l) * 0.1,
            f"{p}.ffn.shared_experts.w2.lora_b": torch.randn(r_l, d) * 0.1,
        },
        str(sub_dir / "adapter.safetensors"),
    )
    (sub_dir / "adapter_config.json").write_text(
        json.dumps({"adapter_layers": [24], "targets": five_targets})
    )
    (tmp_path / "loop.json").write_text(
        json.dumps(
            {
                "format": "sushi-dsv41-loop-v1",
                "core": [24, 36],
                "passes": 2,
                "hidden": d,
                "hc_mult": hc,
                "entry_rank": r_e,
                "lora_rank": r_l,
                "lora_scale": 2.0,
                "control": False,
            }
        )
    )

    bundle = loop_mod.load_loop_bundle(tmp_path)
    raw = bundle.core_lora[24]
    assert raw.wo_a is None and raw.w1 is None and raw.w3 is None
    assert raw.wq_a is not None and raw.wkv is not None and raw.wq_b is not None
    assert raw.wo_b is not None and raw.w2 is not None

    sharded = loop_mod.ShardedLayerLoRA(
        raw,
        scale=2.0,
        tp_rank=0,
        tp_size=1,
        group_start=0,
        group_count=o_groups,
        heads_per_group=heads_per_group,
        head_dim=head_dim,
        o_lora_rank=group_out,
        shexp_local_inter=shared_inter,
        device=torch.device("cpu"),
    )
    assert sharded.scale == 1.0 and sharded.raw_scale == 2.0
    assert sharded.wo_a is None and sharded.w1 is None and sharded.w3 is None
    x = torch.randn(5, d, dtype=torch.bfloat16)
    assert torch.equal(
        loop_mod.lora_delta(x, sharded.wq_a[0], sharded.wq_a[1], sharded.scale, torch.bfloat16),
        loop_mod.lora_delta(x, raw.wq_a[0], raw.wq_a[1], 2.0, torch.bfloat16),
    )


def test_pp2_stage_classification_and_stage_missing_layers(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace

    bundle_dir = _write_synthetic_sushi_bundle(tmp_path)
    bundle = loop_mod.load_loop_bundle(bundle_dir)

    assert loop_mod.classify_pp_stage(bundle, 0, 40) == "active"
    assert loop_mod.classify_pp_stage(bundle, 0, 20) == "prelude_only"
    assert loop_mod.classify_pp_stage(bundle, 20, 40) == "active"

    # Splitting core [24, 36) or dropping adapted coda layer 36 must fail fast.
    with pytest.raises(ValueError, match="single PP stage"):
        loop_mod.classify_pp_stage(bundle, 20, 30)
    with pytest.raises(ValueError, match="single PP stage"):
        loop_mod.classify_pp_stage(bundle, 20, 36)

    monkeypatch.setenv("VLLM_DS41_LOOP_DIR", str(bundle_dir))
    monkeypatch.setenv("VLLM_DS41_LOOP_DEPTH", "3")

    # PP=2 Stage 0 [0, 20): layers[20:] are missing-stage sentinels with no .attn
    rt_s0 = loop_mod.create_loop_runtime(32, 4)
    assert rt_s0 is not None
    stage0_model = SimpleNamespace(
        start_layer=0,
        end_layer=20,
        layers=[object() for _ in range(40)],
    )
    assert rt_s0.bind_to_model(stage0_model, tp_rank=0, tp_size=2) == ""
    assert rt_s0.weights_bound is True
    assert rt_s0.device_entries == {}

    # PP=2 Stage 1 [20, 40): layers[:20] are missing-stage sentinels; [20, 40) bind cleanly
    def _make_live_layer():
        attn = SimpleNamespace(
            n_local_groups=8,
            _padded_local_groups=8,
            _heads_per_group=2,
            n_local_heads=16,
            head_dim=8,
            o_lora_rank=12,
        )
        shexp = SimpleNamespace(
            gate_up_proj=SimpleNamespace(output_size_per_partition=36)
        )
        return SimpleNamespace(
            attn_norm=SimpleNamespace(weight=torch.ones(32)),
            attn=attn,
            ffn=SimpleNamespace(shared_experts=shexp),
        )

    rt_s1 = loop_mod.create_loop_runtime(32, 4)
    assert rt_s1 is not None
    stage1_layers = [object() if i < 20 else _make_live_layer() for i in range(40)]
    stage1_model = SimpleNamespace(start_layer=20, end_layer=40, layers=stage1_layers)
    msg = rt_s1.bind_to_model(stage1_model, tp_rank=0, tp_size=1)
    assert "spark_ds41 loop bound" in msg
    assert hasattr(stage1_layers[24].attn, "_dsv41_lora")
    assert hasattr(stage1_layers[36].attn, "_dsv41_lora")


def test_tp_signature_consistency_and_mismatch_detection(tmp_path: Path, monkeypatch):
    bundle_dir = _write_synthetic_sushi_bundle(tmp_path)
    monkeypatch.setenv("VLLM_DS41_LOOP_DIR", str(bundle_dir))
    monkeypatch.setenv("VLLM_DS41_LOOP_DEPTH", "3")
    monkeypatch.setenv("VLLM_DS41_LOOP_CD_OMEGA", "0.3")
    monkeypatch.delenv("VLLM_DS41_LOOP_MTP_DELTA", raising=False)

    loop_mod.validate_tp_signatures([("inert",), ("inert",), ("inert",), ("inert",)])

    rt0 = loop_mod.create_loop_runtime(32, 4)
    sig0 = loop_mod.loop_tp_signature(rt0, stage_role="active")
    loop_mod.validate_tp_signatures([sig0, sig0, sig0, sig0])

    # Worker missing VLLM_DS41_LOOP_DEPTH -> ("inert",) mismatch caught before NCCL hang
    with pytest.raises(RuntimeError, match="TP configuration mismatch"):
        loop_mod.validate_tp_signatures([sig0, ("inert",), sig0, sig0])

    # Worker missing VLLM_DS41_LOOP_CD_OMEGA=0.3 -> caught immediately
    monkeypatch.setenv("VLLM_DS41_LOOP_CD_OMEGA", "0.0")
    rt_bad_omega = loop_mod.create_loop_runtime(32, 4)
    sig_bad_omega = loop_mod.loop_tp_signature(rt_bad_omega, stage_role="active")
    with pytest.raises(RuntimeError, match="tp_rank=2"):
        loop_mod.validate_tp_signatures([sig0, sig0, sig_bad_omega, sig0])

    # Worker with stale entry.safetensors weights -> caught by entry digest
    assert rt0 is not None
    rt0.bundle.entries[1].gs.add_(0.25)
    sig_stale = loop_mod.loop_tp_signature(rt0, stage_role="active")
    with pytest.raises(RuntimeError, match="TP configuration mismatch"):
        loop_mod.validate_tp_signatures([sig0, sig_stale])


def test_optional_mtp_delta_loading_and_algebraic_parity(tmp_path: Path, monkeypatch):
    bundle_dir = _write_synthetic_sushi_bundle(tmp_path)
    in_dim, out_dim, rank = 96, 32, 6
    torch.manual_seed(29)
    a_svd_t2 = torch.randn(rank, in_dim, dtype=torch.float32) * 0.05
    b_svd_t2 = torch.randn(out_dim, rank, dtype=torch.float32) * 0.05
    a_svd_t3_cd = torch.randn(rank, in_dim, dtype=torch.float32) * 0.07
    b_svd_t3_cd = torch.randn(out_dim, rank, dtype=torch.float32) * 0.07

    # Inert when no sidecar file exists
    monkeypatch.setenv("VLLM_DS41_LOOP_DIR", str(bundle_dir))
    monkeypatch.setenv("VLLM_DS41_LOOP_DEPTH", "2")
    monkeypatch.setenv("VLLM_DS41_LOOP_CD_OMEGA", "0.0")
    monkeypatch.delenv("VLLM_DS41_LOOP_ZERO", raising=False)
    monkeypatch.delenv("VLLM_DS41_LOOP_MTP_DELTA", raising=False)
    assert loop_mod.load_optional_mtp_delta(in_dim, out_dim, torch.device("cpu")) is None

    save_safetensors(
        {"mtp_main_proj_a": a_svd_t2, "mtp_main_proj_b": b_svd_t2},
        str(bundle_dir / "mtp_main_proj_delta_t2.safetensors"),
    )
    save_safetensors(
        {"mtp_main_proj_a": a_svd_t3_cd, "mtp_main_proj_b": b_svd_t3_cd},
        str(bundle_dir / "mtp_main_proj_delta_t3_cd.safetensors"),
    )

    # Inert at depth=1 (stock) and when VLLM_DS41_LOOP_ZERO=1 (Gate B) or MTP_DELTA=off
    monkeypatch.setenv("VLLM_DS41_LOOP_DEPTH", "1")
    assert loop_mod.load_optional_mtp_delta(in_dim, out_dim, torch.device("cpu")) is None

    monkeypatch.setenv("VLLM_DS41_LOOP_DEPTH", "2")
    monkeypatch.setenv("VLLM_DS41_LOOP_ZERO", "1")
    assert loop_mod.load_optional_mtp_delta(in_dim, out_dim, torch.device("cpu")) is None
    monkeypatch.delenv("VLLM_DS41_LOOP_ZERO", raising=False)

    monkeypatch.setenv("VLLM_DS41_LOOP_MTP_DELTA", "off")
    assert loop_mod.load_optional_mtp_delta(in_dim, out_dim, torch.device("cpu")) is None
    monkeypatch.delenv("VLLM_DS41_LOOP_MTP_DELTA", raising=False)

    # Depth=2 loads t2 sidecar and matches x @ (b_svd @ a_svd)^T
    mtp_t2 = loop_mod.load_optional_mtp_delta(in_dim, out_dim, torch.device("cpu"))
    assert mtp_t2 is not None
    assert mtp_t2[0].shape == (in_dim, rank) and mtp_t2[1].shape == (rank, out_dim)
    x = torch.randn(11, in_dim, dtype=torch.bfloat16)
    delta = loop_mod.lora_delta(x, mtp_t2[0], mtp_t2[1], 1.0, torch.float32)
    expected = x.to(torch.float32) @ (b_svd_t2 @ a_svd_t2).t()
    assert torch.allclose(delta, expected, atol=1e-5, rtol=1e-5)

    # Depth=3 + cd_omega=0.3 prefers mtp_main_proj_delta_t3_cd.safetensors
    monkeypatch.setenv("VLLM_DS41_LOOP_DEPTH", "3")
    monkeypatch.setenv("VLLM_DS41_LOOP_CD_OMEGA", "0.3")
    mtp_t3 = loop_mod.load_optional_mtp_delta(in_dim, out_dim, torch.device("cpu"))
    assert mtp_t3 is not None
    assert torch.equal(mtp_t3[0], a_svd_t3_cd.t().contiguous())
    assert torch.equal(mtp_t3[1], b_svd_t3_cd.t().contiguous())


def test_rms_entry_and_loop_cd_survive_extreme_bf16_and_sink_cancellation():
    """Large finite BF16 residuals (> sqrt(FLT_MAX) = 1.844e19) and dominant
    sink-channel cancellation in loop_cd must never overflow x*x to Inf/NaN."""
    torch.manual_seed(37)
    t_len, hc, d, r = 5, 4, 64, 8
    anchor = torch.full((t_len, hc, d), 2.0e24, dtype=torch.bfloat16)
    state = torch.full((t_len, hc, d), 1.5e24, dtype=torch.bfloat16)
    gs = torch.randn(hc, d, dtype=torch.float32) * 0.1
    gm = torch.randn(hc, d, dtype=torch.float32) * 0.1
    a = torch.randn(2 * d, r, dtype=torch.float32) * 0.1
    b = torch.randn(r, d, dtype=torch.float32) * 0.1

    rms_val = loop_mod._rms(anchor.to(torch.float32))
    assert torch.isfinite(rms_val).all()
    assert torch.allclose(
        rms_val,
        torch.full_like(rms_val, float(anchor[0, 0, 0].to(torch.float32))),
        rtol=1e-3,
    )

    out_entry = loop_mod.entry_apply(anchor, state, gs, gm, a, b)
    assert torch.isfinite(out_entry).all()

    out_cd_huge = loop_mod.loop_cd(anchor, state, 0.3)
    assert torch.isfinite(out_cd_huge).all()

    # Pathological cancellation on sink channel 0: pushed[..., 0] -> 0 while
    # other channels hold O(1), which previously exploded _rms(mf)/_rms(pushed).
    omega = 0.3
    mf_cancel = torch.ones((t_len, hc, d), dtype=torch.bfloat16)
    rf_cancel = torch.ones((t_len, hc, d), dtype=torch.bfloat16)
    mf_cancel[:, :, 0] = 100000.0
    rf_cancel[:, :, 0] = float(100000.0 * (1.0 + 1.0 / omega))
    out_cancel = loop_mod.loop_cd(mf_cancel, rf_cancel, omega)
    assert torch.isfinite(out_cancel).all()
    assert out_cancel[:, :, 1:].abs().max().item() <= loop_mod.LOOP_CD_MAX_GAIN * 2.0

    # Multi-column 5120-wide row in (sqrt(FLT_MAX / 5120) = 2.58e17, 1.0e18]
    # must rescale cleanly instead of overflowing sum(x * x) to +Inf.
    wide_mid = torch.full((2, hc, 5120), 5.0e17, dtype=torch.bfloat16)
    rms_wide = loop_mod._rms(wide_mid.to(torch.float32))
    assert torch.isfinite(rms_wide).all()
    assert torch.allclose(
        rms_wide,
        torch.full_like(rms_wide, float(wide_mid[0, 0, 0].to(torch.float32))),
        rtol=1e-3,
    )


def test_loop_modified_model_modules_compile_cleanly():
    """Ensure all loop-touched spark_ds41 modules parse/compile without SyntaxError."""
    pkg_root = Path(loop_mod.__file__).resolve().parents[1]
    for rel in (
        "model/loop.py",
        "model/model.py",
        "model/attention.py",
        "model/moe.py",
        "model/vl_model.py",
        "tilelang/loop.py",
        "tilelang/wo.py",
    ):
        target = pkg_root / rel
        compile(target.read_bytes(), str(target), "exec")


def test_dequant_mxfp8_guards_ue8m0_nan_code_0xff_and_e4m3_nan():
    """UE8M0 byte 0xFF (255) paired with zero E4M3 elements and E4M3 NaN codes
    (0x7F/0xFF) must never emit NaN or Inf during MXFP8 LoRA dequantization."""
    rows, k = 4, 64
    n_blocks = k // 32
    raw_bytes = torch.zeros((rows, k), dtype=torch.uint8)
    raw_bytes[0, 1] = 0x38  # normal finite E4M3 (1.0)
    raw_bytes[1, 3] = 0x7F  # E4M3 positive NaN
    raw_bytes[2, 5] = 0xFF  # E4M3 negative NaN
    values = raw_bytes.view(torch.float8_e4m3fn)

    scales = torch.full((rows, n_blocks), 255, dtype=torch.uint8)
    deq = loop_mod.dequant_mxfp8_f32(values, scales, rows)
    assert torch.isfinite(deq).all()
    assert deq[0, 0].item() == 0.0

    a = torch.randn(k, 8, dtype=torch.float32) * 0.01
    b = torch.randn(8, 16, dtype=torch.float32) * 0.01
    delta = loop_mod.lora_delta_mxfp8(
        values, scales, rows, a, b, 1.0, torch.bfloat16
    )
    assert torch.isfinite(delta).all()


def test_tilelang_cuda_loop_kernels_parity_and_cudagraph():
    """Pure TileLang CUDA loop kernels must match the CPU reference (0-ULP on
    all 256x256 FP8xUE8M0 codes for dequant_mxfp8_f32, Gate B bitwise identity,
    extreme BF16 + sink cancellation safety) and replay cleanly in CUDAGraph."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from spark_ds41.tilelang import loop as tl_loop

    assert len(tl_loop.kernel_calls(256)) == 10
    device = torch.device("cuda:0")
    torch.manual_seed(43)

    # 1. Exhaustive 256 x 256 FP8 E4M3 x UE8M0 bit-exact parity vs CPU reference
    vals_cpu = torch.arange(256, dtype=torch.uint8).repeat(256, 1).view(
        torch.float8_e4m3fn
    )
    scales_cpu = (
        torch.arange(256, dtype=torch.uint8).unsqueeze(1).expand(256, 8).contiguous()
    )
    deq_cpu = loop_mod.dequant_mxfp8_f32(vals_cpu, scales_cpu, 256)
    deq_gpu = loop_mod.dequant_mxfp8_f32(
        vals_cpu.to(device), scales_cpu.to(device), 256
    )
    assert torch.equal(deq_cpu, deq_gpu.cpu())

    # 2. Normal parity, Gate B zero-identity, extreme BF16, and CUDA graph capture
    t_len, hc, d, r = 9, 4, 256, 16
    anc_cpu = torch.randn(t_len, hc, d, dtype=torch.bfloat16)
    st_cpu = torch.randn(t_len, hc, d, dtype=torch.bfloat16)
    gs_cpu = torch.randn(hc, d, dtype=torch.float32) * 0.1
    gm_cpu = torch.randn(hc, d, dtype=torch.float32) * 0.1
    a_cpu = torch.randn(2 * d, r, dtype=torch.float32) * 0.05
    b_cpu = torch.randn(r, d, dtype=torch.float32) * 0.05

    ref_entry = loop_mod.entry_apply(anc_cpu, st_cpu, gs_cpu, gm_cpu, a_cpu, b_cpu)
    ref_cd = loop_mod.loop_cd(anc_cpu, st_cpu, 0.3)

    anc = anc_cpu.to(device)
    st = st_cpu.to(device)
    gs = gs_cpu.to(device)
    gm = gm_cpu.to(device)
    a = a_cpu.to(device)
    b = b_cpu.to(device)

    gpu_entry = loop_mod.entry_apply(anc, st, gs, gm, a, b)
    gpu_cd = loop_mod.loop_cd(anc, st, 0.3)
    assert torch.allclose(
        gpu_entry.cpu().float(), ref_entry.float(), atol=2e-2, rtol=1e-2
    )
    assert torch.allclose(gpu_cd.cpu().float(), ref_cd.float(), atol=2e-2, rtol=1e-2)

    zero_gpu = loop_mod.entry_apply(
        anc, st, torch.zeros_like(gs), torch.zeros_like(gm), a, b
    )
    assert torch.equal(zero_gpu, anc)

    # Extreme BF16 (> sqrt(FLT_MAX)) + NaN in state + sink cancellation on GPU
    anc_huge = torch.full((4, hc, d), 2.5e38, dtype=torch.bfloat16, device=device)
    st_nan = anc_huge.clone()
    st_nan[1, 2, 7] = float("nan")
    assert torch.isfinite(loop_mod.entry_apply(anc_huge, st_nan, gs, gm, a, b)).all()

    mf_c = torch.ones((4, hc, d), dtype=torch.bfloat16, device=device)
    rf_c = torch.ones((4, hc, d), dtype=torch.bfloat16, device=device)
    mf_c[:, :, 0] = 60000.0
    rf_c[:, :, 0] = float(60000.0 * (1.0 + 1.0 / 0.3))
    out_c = loop_mod.loop_cd(mf_c, rf_c, 0.3)
    assert torch.isfinite(out_c).all()

    # CUDA graph capture + replay
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_entry = loop_mod.entry_apply(anc, st, gs, gm, a, b)
        g_cd = loop_mod.loop_cd(g_entry, st, 0.3)
    g.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(g_entry, gpu_entry)
    assert torch.isfinite(g_cd).all()
