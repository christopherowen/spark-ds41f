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
