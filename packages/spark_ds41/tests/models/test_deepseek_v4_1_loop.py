# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Comprehensive unit and pure-TileLang kernel verification tests for the
per-request row-masked DeepSeek-V4.1 recurrent-depth loop adapter."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from spark_ds41.direct_io import loop_endpoint, weightless
from spark_ds41.model import ced as ced_mod
from spark_ds41.model import dspark as dspark_mod
from spark_ds41.model import loop as loop_mod
from spark_ds41.model import model as model_mod
from spark_ds41.model import model_state as model_state_mod
from spark_ds41.model.engram import _PaddedColumnParallelLinear
from spark_ds41.model.quant_config import DeepseekV41FP8Config
from spark_ds41.tilelang import loop as tilelang_loop
from spark_ds41.worker.late_admission import LayerProgress
from vllm.sampling_params import SamplingParams

_PKG_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Helpers: synthetic AC7.1 sushi-dsv41-loop-v1 export builder & FP32 refs
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_sushi_export(
    base_dir: Path,
    *,
    hidden: int = 128,
    hc_mult: int = 4,
    q_lora_rank: int = 64,
    kv_width: int = 32,
    n_heads: int = 8,
    qk_head_dim: int = 16,
    v_head_dim: int = 8,
    shexp_inter: int = 96,
    core_start: int = 24,
    core_end: int = 36,
    coda_layers: tuple[int, ...] = (36, 37),
    entry_rank: int = 16,
    lora_rank: int = 16,
    lora_alpha: float = 16.0,
    passes: int = 2,
    eight_target: bool = False,
    seed: int = 1234,
) -> Path:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    base_dir.mkdir(parents=True, exist_ok=True)

    entry_tensors: dict[str, torch.Tensor] = {}
    for q in range(1, passes):
        entry_tensors[f"entry.p{q}.gs"] = (
            torch.randn((hc_mult, hidden), generator=gen, dtype=torch.float32) * 0.2
        )
        entry_tensors[f"entry.p{q}.gm"] = (
            torch.randn((hc_mult, hidden), generator=gen, dtype=torch.float32) * 0.2
        )
        entry_tensors[f"entry.p{q}.a"] = (
            torch.randn(
                (2 * hidden, entry_rank), generator=gen, dtype=torch.float32
            )
            * 0.05
        )
        entry_tensors[f"entry.p{q}.b"] = (
            torch.randn(
                (entry_rank, hidden), generator=gen, dtype=torch.float32
            )
            * 0.05
        )
    entry_path = base_dir / "entry.safetensors"
    save_file(entry_tensors, str(entry_path))
    entry_sha = _sha256(entry_path)

    targets = ["wq_a", "wkv", "wq_b", "wo_b", "shexp_w2"]
    if eight_target:
        targets.extend(["wo_a", "w1", "w3"])

    def _write_sub_adapter(name: str, layer_ids: list[int]) -> None:
        sub = base_dir / name
        sub.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, torch.Tensor] = {}
        q_out = n_heads * qk_head_dim
        v_out = n_heads * v_head_dim
        wo_mid = max(32, v_out // 2)
        for lid in layer_ids:
            spec_dims = {
                "attn.wq_a": (hidden, q_lora_rank),
                "attn.wkv": (hidden, kv_width),
                "attn.wq_b": (q_lora_rank, q_out),
                "attn.wo_b": (8 * wo_mid if eight_target else v_out, hidden),
                "ffn.shared_experts.w2": (shexp_inter, hidden),
            }
            if eight_target:
                for g in range(8):
                    spec_dims[f"attn.wo_a.g{g}"] = (v_out // 8, wo_mid)
                spec_dims["ffn.shared_experts.w1"] = (hidden, shexp_inter)
                spec_dims["ffn.shared_experts.w3"] = (hidden, shexp_inter)
            for mod_suffix, (in_f, out_f) in spec_dims.items():
                # sushi-dsv41-loop-v1 layout: lora_a [in_f, rank], lora_b [rank, out_f].
                a = (
                    torch.randn((in_f, lora_rank), generator=gen, dtype=torch.float32)
                    * 0.05
                ).to(torch.bfloat16)
                b = (
                    torch.randn((lora_rank, out_f), generator=gen, dtype=torch.float32)
                    * 0.05
                ).to(torch.bfloat16)
                tensors[f"layers.{lid}.{mod_suffix}.lora_a"] = a
                tensors[f"layers.{lid}.{mod_suffix}.lora_b"] = b
        st_path = sub / "adapter.safetensors"
        save_file(tensors, str(st_path))
        cfg_obj = {
            "format": "sushi-peft-v1",
            "rank": lora_rank,
            "alpha": lora_alpha,
            "targets": targets,
            "adapter_layers": layer_ids,
            "adapter_sha256": _sha256(st_path),
        }
        (sub / "adapter_config.json").write_text(json.dumps(cfg_obj, indent=2))

    _write_sub_adapter("core", list(range(core_start, core_end)))
    _write_sub_adapter("coda", list(coda_layers))

    loop_meta = {
        "format": "sushi-dsv41-loop-v1",
        "core": [core_start, core_end],
        "passes": passes,
        "hidden": hidden,
        "hc_mult": hc_mult,
        "entry_rank": entry_rank,
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "lora_scale": lora_alpha / lora_rank,
        "lora_round": "trainer",
        "delta_rms_match": False,
        "control": False,
        "entry_sha256": entry_sha,
    }
    (base_dir / "loop.json").write_text(json.dumps(loop_meta, indent=2))
    return base_dir


def _encode_mxfp8_block32(x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16 [M, K] into clean Block-32 E4M3 uint8 + UE8M0 scale uint8."""
    m, k = x_bf16.shape
    assert k % 32 == 0
    xf = x_bf16.float().view(m, k // 32, 32)
    amax = xf.abs().amax(dim=-1)
    # Choose power-of-two scale >= amax / 256 in normal range.
    exp = torch.clamp(torch.ceil(torch.log2(torch.clamp(amax / 224.0, min=2.0**-30))), -120, 120)
    scales_u8 = (exp.to(torch.int32) + 127).to(torch.uint8)
    scale_f32 = torch.pow(2.0, scales_u8.to(torch.float32) - 127.0).unsqueeze(-1)
    q_f8 = (xf / scale_f32).to(torch.float8_e4m3fn)
    return q_f8.view(torch.uint8).reshape(m, k).contiguous(), scales_u8.contiguous()


def _decode_mxfp8_block32_f32(xq_u8: torch.Tensor, xs_u8: torch.Tensor) -> torch.Tensor:
    m, k = xq_u8.shape
    xs_trim = xs_u8[:, : k // 32]
    bad_scale = xs_trim == 0xFF
    s_bits = torch.where(
        xs_trim == 0,
        torch.full_like(xs_trim, 0x00400000, dtype=torch.int32),
        xs_trim.to(torch.int32) << 23,
    )
    scale_f = s_bits.view(torch.float32).repeat_interleave(32, dim=1)
    bad_val = (xq_u8 & 0x7F) == 0x7F
    safe_u8 = torch.where(bad_val, torch.zeros_like(xq_u8), xq_u8)
    val_f = safe_u8.view(torch.float8_e4m3fn).to(torch.float32)
    prod = val_f * scale_f
    bad = bad_val | bad_scale.repeat_interleave(32, dim=1) | (~torch.isfinite(prod))
    return torch.where(bad, torch.zeros_like(prod), prod)


def _fp32_entry_ref(
    anchor_h: torch.Tensor,
    s_curr: torch.Tensor,
    gs: torch.Tensor,
    gm: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    loop_rows: torch.Tensor,
    *,
    anchor_only: bool,
    eps: float = 1e-6,
) -> torch.Tensor:
    t, hc, d = anchor_h.shape

    def _safe_rms(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        vf = v.float()
        vf_clean = torch.where(torch.isfinite(vf), vf, torch.zeros_like(vf))
        amax = vf_clean.abs().amax(dim=-1, keepdim=True)
        zero_or_bad = (~torch.isfinite(amax)) | (amax == 0.0)
        safe_amax = torch.where(zero_or_bad, torch.ones_like(amax), amax)
        u = torch.where(zero_or_bad, torch.zeros_like(vf_clean), vf_clean / safe_amax)
        mean_sq = (u * u).mean(dim=-1, keepdim=True)
        eps_scaled = eps / (safe_amax * safe_amax)
        rms = torch.where(
            zero_or_bad,
            torch.full_like(amax, math.sqrt(eps)),
            safe_amax * torch.sqrt(mean_sq + eps_scaled),
        )
        normed = torch.where(
            zero_or_bad,
            torch.zeros_like(u),
            u * torch.rsqrt(mean_sq + eps_scaled),
        )
        return normed, rms

    norm_a, rms_a = _safe_rms(anchor_h)
    anc_clean = torch.where(
        torch.isfinite(anchor_h.float()),
        anchor_h.float(),
        torch.zeros_like(anchor_h.float()),
    )
    out = anchor_h.clone()
    active = loop_rows[:t] != 0
    if not bool(active.any()):
        return out
    af = a.float()
    bf = b.to(torch.bfloat16).float()
    gm_f = gm.float()
    if anchor_only:
        a_anc = (af[d:, :] if af.shape[0] == 2 * d else af).to(torch.bfloat16).float()
        for c in range(hc):
            mid = torch.einsum(
                "td,dr->tr", norm_a[:, c, :].to(torch.bfloat16).float(), a_anc
            ).to(torch.bfloat16).float()
            delta = torch.einsum("tr,rh->th", mid, bf)
            combined = (anc_clean[:, c, :] + gm_f[c].unsqueeze(0) * delta).clamp(
                -3.3895313892515355e38, 3.3895313892515355e38
            ).to(torch.bfloat16)
            out[active, c, :] = combined[active]
    else:
        norm_s, _ = _safe_rms(s_curr)
        tanh_gs = torch.tanh(gs.float())
        af_bf16 = af.to(torch.bfloat16).float()
        for c in range(hc):
            ns_c = norm_s[:, c, :]
            rms_ns = torch.sqrt((ns_c * ns_c).mean(dim=-1, keepdim=True) + eps)
            s_hat = ns_c * (rms_a[:, c, :] / rms_ns)
            s_hat = torch.where(torch.isfinite(s_hat), s_hat, anc_clean[:, c, :])
            tgs_c = tanh_gs[c].unsqueeze(0)
            diff = s_hat - anc_clean[:, c, :]
            interp = torch.where(
                torch.isfinite(diff),
                anc_clean[:, c, :] + tgs_c * diff,
                (1.0 - tgs_c) * anc_clean[:, c, :] + tgs_c * s_hat,
            )
            base_c = torch.where(tgs_c == 0.0, anc_clean[:, c, :], interp)
            pair = torch.cat([ns_c, norm_a[:, c, :]], dim=-1).to(torch.bfloat16).float()
            mid = torch.einsum("tk,kr->tr", pair, af_bf16).to(torch.bfloat16).float()
            delta = torch.einsum("tr,rh->th", mid, bf)
            combined = (base_c + gm_f[c].unsqueeze(0) * delta).clamp(
                -3.3895313892515355e38, 3.3895313892515355e38
            ).to(torch.bfloat16)
            out[active, c, :] = combined[active]
    return out


# ---------------------------------------------------------------------------
# 1. Pure-TileLang & Zero-BLAS AST / Source Audit
# ---------------------------------------------------------------------------


def test_pure_tilelang_and_zero_blas_ast_audit():
    loop_files = [
        _PKG_ROOT / "spark_ds41/tilelang/loop.py",
        _PKG_ROOT / "spark_ds41/model/loop.py",
        _PKG_ROOT / "spark_ds41/direct_io/loop_endpoint.py",
    ]
    all_scoped_files = [
        *loop_files,
        _PKG_ROOT / "spark_ds41/model/model_state.py",
        _PKG_ROOT / "spark_ds41/model/ced.py",
        _PKG_ROOT / "spark_ds41/model/model.py",
        _PKG_ROOT / "spark_ds41/model/attention.py",
        _PKG_ROOT / "spark_ds41/model/moe.py",
        _PKG_ROOT / "spark_ds41/tilelang/wo.py",
        _PKG_ROOT / "spark_ds41/model/dspark.py",
        _PKG_ROOT / "spark_ds41/runner/mixin.py",
        _PKG_ROOT / "spark_ds41/spec_decode/adaptive_verification.py",
        _PKG_ROOT / "spark_ds41/worker/late_admission.py",
        _PKG_ROOT / "tests/test_loop_endpoint.py",
        _PKG_ROOT / "tests/models/test_deepseek_v4_1_loop.py",
    ]

    allowed_decorators_in_loop = {
        "tilelang.jit",
        "T.prim_func",
        "T.macro",
        "cache",
        "dataclass",
        "classmethod",
        "staticmethod",
        "property",
    }
    forbidden_blas_attrs = {"matmul", "bmm", "mm", "addmm", "addmm_", "baddbmm", "linear"}

    def _dec_name(node: ast.AST) -> str:
        if isinstance(node, ast.Call):
            node = node.func
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            return f"{node.value.id}.{node.attr}"
        return ast.dump(node)

    for path in loop_files:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
                raise AssertionError(f"{path}: matrix-multiply @ operator is forbidden")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in forbidden_blas_attrs:
                    raise AssertionError(
                        f"{path}: BLAS call .{node.func.attr}() is forbidden in loop execution"
                    )
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                for dec in node.decorator_list:
                    dname = _dec_name(dec)
                    assert dname in allowed_decorators_in_loop, (
                        f"{path}: unexpected decorator {dname!r} on {node.name}"
                    )

    # Verify tilelang/loop.py actually defines @tilelang.jit kernels.
    tl_tree = ast.parse((_PKG_ROOT / "spark_ds41/tilelang/loop.py").read_text())
    tl_jit_funcs = [
        node.name
        for node in ast.walk(tl_tree)
        if isinstance(node, ast.FunctionDef)
        and any(_dec_name(d) == "tilelang.jit" for d in node.decorator_list)
    ]
    assert set(tl_jit_funcs) >= {
        "loop_lora_down_bf16_kernel",
        "loop_lora_down_mxfp8_kernel",
        "loop_lora_up_add_kernel",
        "loop_entry_norm_anchor_kernel",
        "loop_entry_norm_pair_kernel",
        "loop_entry_up_combine_kernel",
        "loop_cd_kernel",
        "loop_row_select_kernel",
        "loop_mask_slots_kernel",
    }

    for path in all_scoped_files:
        assert path.is_file(), f"Missing expected file {path}"
        ast.parse(path.read_text(), filename=str(path))


# ---------------------------------------------------------------------------
# 2. LoopConfig, Checkpoint Validation (5-target AC7.1 + 8-target), CLI, PP=2
# ---------------------------------------------------------------------------


def test_loop_config_checkpoint_validation_and_cli(tmp_path, monkeypatch):
    ac71_dir = _build_sushi_export(tmp_path / "ac71_5target", eight_target=False)
    bundle5 = loop_mod.load_loop_bundle(ac71_dir)
    assert bundle5.core_start == 24
    assert bundle5.core_end == 36
    assert bundle5.coda_end == 38
    assert set(bundle5.core_lora[24].target_names()) == {
        "wq_a",
        "wkv",
        "wq_b",
        "wo_b",
        "shexp_w2",
    }
    assert set(bundle5.coda_lora[37].target_names()) == {
        "wq_a",
        "wkv",
        "wq_b",
        "wo_b",
        "shexp_w2",
    }
    assert 38 not in bundle5.coda_lora and 39 not in bundle5.coda_lora

    # 8-target backwards compatibility
    dir8 = _build_sushi_export(tmp_path / "compat_8target", eight_target=True)
    bundle8 = loop_mod.load_loop_bundle(dir8)
    assert set(bundle8.core_lora[24].target_names()) == {
        "wq_a",
        "wkv",
        "wq_b",
        "wo_a",
        "wo_b",
        "shexp_w1",
        "shexp_w3",
        "shexp_w2",
    }

    # CLI validator: python3 -m spark_ds41.model.loop <dir>
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "spark_ds41.model.loop",
            str(ac71_dir),
            "--hidden-size",
            "128",
            "--num-layers",
            "40",
        ],
        cwd=str(_PKG_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "core = [24, 36), coda_end = 38" in proc.stdout
    assert "['shexp_w2', 'wkv', 'wo_b', 'wq_a', 'wq_b']" in proc.stdout
    assert "pp2 [0, 20) -> prelude_only, [20, 40) -> full" in proc.stdout

    # Fail-closed SHA-256 verification on entry.safetensors and adapter.safetensors
    bad_entry_dir = _build_sushi_export(tmp_path / "bad_entry_sha")
    meta = json.loads((bad_entry_dir / "loop.json").read_text())
    meta["entry_sha256"] = "0" * 64
    (bad_entry_dir / "loop.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="SHA-256"):
        loop_mod.load_loop_bundle(bad_entry_dir)

    bad_adapter_dir = _build_sushi_export(tmp_path / "bad_adapter_sha")
    acfg = json.loads((bad_adapter_dir / "core" / "adapter_config.json").read_text())
    acfg["adapter_sha256"] = "f" * 64
    (bad_adapter_dir / "core" / "adapter_config.json").write_text(json.dumps(acfg))
    with pytest.raises(ValueError, match="SHA-256"):
        loop_mod.load_loop_bundle(bad_adapter_dir)

    # LoopConfig.from_env & LoopRuntime.is_1pass_anchor
    monkeypatch.setenv("VLLM_DS41_LOOP_DIR", str(ac71_dir))
    monkeypatch.setenv("VLLM_DS41_LOOP_DEPTH", "2")
    monkeypatch.setenv("VLLM_DS41_LOOP_ANCHOR_ONLY", "1")
    monkeypatch.setenv("VLLM_DS41_LOOP_ANCHOR_1PASS", "1")
    monkeypatch.setenv("VLLM_DS41_LOOP_CD_OMEGA", "0.0")
    rt_1p = loop_mod.create_loop_runtime(128, 4, max_tokens=64)
    assert rt_1p is not None
    assert rt_1p.is_1pass_anchor is True
    assert rt_1p.step_active is False
    assert rt_1p.step_all_loop is False

    monkeypatch.setenv("VLLM_DS41_LOOP_ANCHOR_1PASS", "0")
    rt_2p = loop_mod.create_loop_runtime(128, 4, max_tokens=64)
    assert rt_2p is not None
    assert rt_2p.is_1pass_anchor is False


def test_classify_pp_stage_and_prelude_zero_overhead(tmp_path):
    ac71_dir = _build_sushi_export(tmp_path / "pp_stage")
    bundle = loop_mod.load_loop_bundle(ac71_dir)
    cfg = loop_mod.LoopConfig(
        loop_dir=str(ac71_dir),
        depth=2,
        anchor_only=True,
        anchor_1pass=True,
    )

    assert loop_mod.classify_pp_stage(0, 20, bundle) == "prelude_only"
    assert loop_mod.classify_pp_stage(20, 40, bundle) == "full"
    assert loop_mod.classify_pp_stage(0, 40, bundle) == "full"
    assert loop_mod.classify_pp_stage(bundle, 0, 20) == "prelude_only"
    assert loop_mod.classify_pp_stage(bundle, 20, 40) == "full"

    # Any cut inside [core_start - 1, coda_end) = [23, 38) must raise ValueError.
    for bad_start, bad_end in [(0, 24), (0, 30), (0, 37), (24, 40), (25, 40), (20, 36)]:
        with pytest.raises(ValueError):
            loop_mod.classify_pp_stage(bad_start, bad_end, bundle)

    # Prelude-only stage loads 0 weights.
    rt = loop_mod.LoopRuntime(cfg, bundle, max_tokens=32)
    prelude_model = SimpleNamespace(start_layer=0, end_layer=20, layers=[])
    msg = rt.bind_to_model(prelude_model, tp_rank=0, tp_size=4)
    assert msg == ""
    assert len(rt.sharded_layers) == 0
    assert len(rt.device_entries) == 0


# ---------------------------------------------------------------------------
# 3. Uneven TP=3 and TP=5 Sharding (including n_local_groups == 0 & rotation)
# ---------------------------------------------------------------------------


def _mock_layer_modules_for_tp(
    *,
    attn_shard_rank: int,
    moe_shard_rank: int,
    tp_size: int,
    hidden: int = 128,
    q_lora_rank: int = 64,
    n_kv_groups: int = 8,
    heads_per_group: int = 1,
    qk_head_dim: int = 16,
    v_head_dim: int = 32,
    shexp_inter: int = 2304,
):
    padded_groups = math.ceil(n_kv_groups / tp_size)
    group_start = attn_shard_rank * padded_groups
    group_end = min(n_kv_groups, group_start + padded_groups)
    n_local_groups = max(0, group_end - group_start)

    quantum = 64
    padded_moe = math.ceil(math.ceil(shexp_inter / tp_size) / quantum) * quantum
    moe_start = moe_shard_rank * padded_moe
    moe_end = min(shexp_inter, moe_start + padded_moe)
    local_moe = max(0, moe_end - moe_start)

    attn = SimpleNamespace(
        _attn_shard_rank=attn_shard_rank,
        _padded_local_groups=padded_groups,
        n_local_groups=n_local_groups,
        n_local_heads=n_local_groups * heads_per_group,
        n_kv_heads=n_kv_groups,
        num_heads=n_kv_groups * heads_per_group,
        n_groups=n_kv_groups,
        head_dim=qk_head_dim,
        o_lora_rank=v_head_dim * heads_per_group,
        qk_head_dim=qk_head_dim,
        v_head_dim=v_head_dim,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=24,
        qk_rope_head_dim=8,
        attn_norm=SimpleNamespace(weight=torch.ones(hidden, dtype=torch.bfloat16)),
    )
    shexp = SimpleNamespace(
        _moe_shard_rank=moe_shard_rank,
        _padded_intermediate_per_rank=padded_moe,
        intermediate_size=shexp_inter,
        gate_up_proj=SimpleNamespace(output_size_per_partition=2 * local_moe),
        down_proj=SimpleNamespace(input_size_per_partition=local_moe),
    )
    ffn = SimpleNamespace(
        _moe_shard_rank=moe_shard_rank,
        padded_intermediate_per_rank=padded_moe,
        _zero_ffn_shard=(local_moe == 0),
        shared_experts=shexp,
    )
    return attn, ffn


@pytest.mark.parametrize("tp_size,rank", [(1, 0), (2, 1), (6, 0), (6, 5)])
@pytest.mark.parametrize("anchor_only", [False, True])
def test_loop_binding_releases_checkpoint(tmp_path, tp_size, rank, anchor_only):
    import weakref

    path = _build_sushi_export(tmp_path / "weights", v_head_dim=32, shexp_inter=2304)
    bundle = loop_mod.load_loop_bundle(path)
    cfg = loop_mod.LoopConfig(str(path), depth=2, anchor_only=anchor_only)
    runtime = loop_mod.LoopRuntime(cfg, bundle, max_tokens=8)
    signature = loop_mod.loop_tp_signature(runtime, stage_role="full")
    layers = {}
    for lid in (*bundle.core_lora, *bundle.coda_lora):
        attn, ffn = _mock_layer_modules_for_tp(
            attn_shard_rank=rank, moe_shard_rank=rank, tp_size=tp_size
        )
        ffn.shared_experts.act_fn = SimpleNamespace(forward_mxfp8=lambda x: x)
        ffn.shared_experts.down_proj.tilelang_mxfp8_input = True
        layers[lid] = SimpleNamespace(attn_norm=attn.attn_norm, attn=attn, ffn=ffn)
    model = SimpleNamespace(start_layer=0, end_layer=40, layers=layers)
    runtime.bind_to_model(model, rank, tp_size)
    assert runtime.bind_to_model(model, rank, tp_size) == ""
    assert loop_mod.loop_tp_signature(runtime, stage_role="full") == signature
    assert runtime.bundle.coda_end == 38
    assert not runtime.bundle.entries
    assert not runtime.bundle.core_lora and not runtime.bundle.coda_lora

    # A caller sharing the checkpoint still owns an intact copy.
    raw = bundle.entries[1]
    ref = raw.anchor_only() if anchor_only else raw
    entry = runtime.entry_for_pass(1)
    assert torch.equal(entry.gm, ref.gm)
    assert torch.equal(entry.tanh_gs, ref.tanh_gs)
    assert torch.equal(entry.a_bf16, ref.a_anchor_bf16 if anchor_only else ref.a_bf16)
    assert torch.equal(entry.b_bf16, ref.b_bf16)
    assert entry.a_bf16.untyped_storage().nbytes() == entry.a_bf16.nbytes
    assert not hasattr(entry, "a") and not hasattr(entry, "b")
    refs = [weakref.ref(t) for t in (raw.a, raw.b, *bundle.core_lora[24].wkv)]
    del raw, ref, bundle
    assert all(r() is None for r in refs)

    shard = runtime.sharded_layers[24]
    assert shard.wqakv is not None
    assert shard.wq_a is None and shard.wkv is None
    bf16, mxfp8 = set(), set()
    shard.collect_kernel_shapes(bf16, mxfp8)
    assert (2304 // tp_size, 16, 128) in mxfp8
    assert not bf16.intersection(mxfp8)
    assert len(mxfp8) == (2 if shard.wo_b is not None else 1)


@pytest.mark.parametrize("target", ["wq_a", "wkv"])
def test_loop_partial_targets_keep_bf16_fallback(target):
    attn, ffn = _mock_layer_modules_for_tp(
        attn_shard_rank=0, moe_shard_rank=0, tp_size=1
    )
    pair = (torch.ones(128, 16), torch.ones(16, 64))
    raw = loop_mod.LayerLoRA(
        **{target: pair}, w2=(torch.ones(2304, 16), torch.ones(16, 128))
    )
    shard = loop_mod.ShardedLayerLoRA.from_layer_modules(
        raw, scale=2, attn=attn, ffn=ffn, tp_rank=0, tp_size=1,
        device=torch.device("cpu"),
    )
    assert shard.wqakv is None and getattr(shard, target) is not None
    bf16, mxfp8 = set(), set()
    shard.collect_kernel_shapes(bf16, mxfp8)
    assert bf16 == {(128, 16, 64), (2304, 16, 128)}
    assert not mxfp8


def test_loop_eight_targets_keep_bf16_down_projections(tmp_path):
    path = _build_sushi_export(
        tmp_path / "weights", eight_target=True, v_head_dim=32, shexp_inter=2304
    )
    bundle = loop_mod.load_loop_bundle(path)
    attn, ffn = _mock_layer_modules_for_tp(
        attn_shard_rank=0, moe_shard_rank=0, tp_size=1, v_head_dim=128
    )
    ffn.shared_experts.act_fn = SimpleNamespace(forward_mxfp8=lambda x: x)
    ffn.shared_experts.down_proj.tilelang_mxfp8_input = True
    shard = loop_mod.ShardedLayerLoRA.from_layer_modules(
        bundle.core_lora[24],
        scale=bundle.lora_scale,
        attn=attn,
        ffn=ffn,
        tp_rank=0,
        tp_size=1,
        device=torch.device("cpu"),
    )
    bf16, mxfp8 = set(), set()
    shard.collect_kernel_shapes(bf16, mxfp8)
    # WO-A and gate/up LoRA force BF16 even on MXFP8-capable modules.
    assert (1024, 16, 128) in bf16
    assert (2304, 16, 128) in bf16
    assert not mxfp8


@pytest.mark.parametrize("tp_size", [3, 5])
def test_uneven_tp_sharding_and_zero_head_trailing_rank(tmp_path, tp_size):
    hidden = 128
    q_lora_rank = 64
    kv_width = 32
    n_heads = 8
    qk_head_dim = 16
    v_head_dim = 32
    shexp_inter = 2304
    ac71_dir = _build_sushi_export(
        tmp_path / f"tp{tp_size}",
        hidden=hidden,
        q_lora_rank=q_lora_rank,
        kv_width=kv_width,
        n_heads=n_heads,
        qk_head_dim=qk_head_dim,
        v_head_dim=v_head_dim,
        shexp_inter=shexp_inter,
    )
    bundle = loop_mod.load_loop_bundle(ac71_dir)
    raw = bundle.core_lora[24]
    scale = bundle.lora_scale

    m = 5
    gen = torch.Generator(device="cpu").manual_seed(99 + tp_size)
    x_attn = torch.randn((m, hidden), generator=gen, dtype=torch.bfloat16)
    x_q = torch.randn((m, q_lora_rank), generator=gen, dtype=torch.bfloat16)
    x_v = torch.randn((m, n_heads * v_head_dim), generator=gen, dtype=torch.bfloat16)
    x_shexp = torch.randn((m, shexp_inter), generator=gen, dtype=torch.bfloat16)
    xq_v, xs_v = _encode_mxfp8_block32(x_v)
    xq_sh, xs_sh = _encode_mxfp8_block32(x_shexp)
    loop_rows = torch.tensor([1, 0, 1, 1, 0], dtype=torch.int32)

    # Full unsharded reference (TP=1)
    attn_full, ffn_full = _mock_layer_modules_for_tp(
        attn_shard_rank=0,
        moe_shard_rank=0,
        tp_size=1,
        shexp_inter=shexp_inter,
    )
    sh_full = loop_mod.ShardedLayerLoRA.from_layer_modules(
        raw,
        scale=scale,
        attn=attn_full,
        ffn=ffn_full,
        tp_rank=0,
        tp_size=1,
        device=torch.device("cpu"),
    )
    ref_wqakv = torch.zeros((m, q_lora_rank + kv_width), dtype=torch.bfloat16)
    loop_mod.apply_wqa_wkv_lora_inplace(x_attn, ref_wqakv, q_lora_rank, sh_full, loop_rows)

    ref_wqb = torch.zeros((m, n_heads * qk_head_dim), dtype=torch.bfloat16)
    assert sh_full.wq_b is not None
    loop_mod.apply_bf16_lora_inplace(x_q, sh_full.wq_b[0], sh_full.wq_b[1], loop_rows, ref_wqb)

    ref_wob = torch.zeros((m, hidden), dtype=torch.bfloat16)
    assert sh_full.wo_b is not None
    loop_mod.apply_mxfp8_lora_inplace(xq_v, xs_v, m, sh_full.wo_b[0], sh_full.wo_b[1], loop_rows, ref_wob)

    ref_shexp = torch.zeros((m, hidden), dtype=torch.bfloat16)
    assert sh_full.shexp_w2 is not None
    loop_mod.apply_mxfp8_lora_inplace(xq_sh, xs_sh, m, sh_full.shexp_w2[0], sh_full.shexp_w2[1], loop_rows, ref_shexp)

    # Rotate logical shards across physical TP ranks to exercise placement.py rotation!
    q_shards: dict[int, torch.Tensor] = {}
    wob_sum = torch.zeros((m, hidden), dtype=torch.float32)
    shexp_sum = torch.zeros((m, hidden), dtype=torch.float32)

    for tp_rank in range(tp_size):
        attn_shard = (tp_rank + 2) % tp_size
        moe_shard = (tp_rank + 1) % tp_size
        attn_r, ffn_r = _mock_layer_modules_for_tp(
            attn_shard_rank=attn_shard,
            moe_shard_rank=moe_shard,
            tp_size=tp_size,
            shexp_inter=shexp_inter,
        )
        sh_r = loop_mod.ShardedLayerLoRA.from_layer_modules(
            raw,
            scale=scale,
            attn=attn_r,
            ffn=ffn_r,
            tp_rank=tp_rank,
            tp_size=tp_size,
            device=torch.device("cpu"),
        )
        # Replicated wqakv MUST ALWAYS be loaded even when n_local_groups == 0!
        assert sh_r.wqakv is not None
        got_wqakv = torch.zeros((m, q_lora_rank + kv_width), dtype=torch.bfloat16)
        loop_mod.apply_wqa_wkv_lora_inplace(x_attn, got_wqakv, q_lora_rank, sh_r, loop_rows)
        assert torch.equal(got_wqakv, ref_wqakv)

        if attn_r.n_local_groups == 0:
            assert tp_size == 5 and attn_shard == 4
            assert sh_r.wq_b is None
            assert sh_r.wo_a is None
            assert sh_r.wo_b is None
        else:
            assert sh_r.wq_b is not None and sh_r.wo_b is not None
            local_q = torch.zeros(
                (m, attn_r.n_local_heads * qk_head_dim), dtype=torch.bfloat16
            )
            loop_mod.apply_bf16_lora_inplace(
                x_q, sh_r.wq_b[0], sh_r.wq_b[1], loop_rows, local_q
            )
            q_shards[attn_shard] = local_q

            v_width = attn_r.n_local_heads * v_head_dim
            assert sh_r.wo_b[0].shape == (v_width, bundle.lora_rank)
            v_start = attn_shard * attn_r._padded_local_groups * v_head_dim
            local_wob = torch.zeros((m, hidden), dtype=torch.bfloat16)
            loop_mod.apply_mxfp8_lora_inplace(
                xq_v[:, v_start : v_start + v_width].contiguous(),
                xs_v[:, v_start // 32 : (v_start + v_width) // 32].contiguous(),
                m,
                sh_r.wo_b[0],
                sh_r.wo_b[1],
                loop_rows,
                local_wob,
            )
            wob_sum += local_wob.float()

        assert sh_r.shexp_w2 is not None
        local_moe = ffn_r.shared_experts.down_proj.input_size_per_partition
        if tp_size == 5 and moe_shard == 4:
            assert local_moe == 256  # trimmed [2048:2304]
        moe_start = moe_shard * ffn_r.padded_intermediate_per_rank
        local_shexp = torch.zeros((m, hidden), dtype=torch.bfloat16)
        loop_mod.apply_mxfp8_lora_inplace(
            xq_sh[:, moe_start : moe_start + local_moe].contiguous(),
            xs_sh[:, moe_start // 32 : (moe_start + local_moe) // 32].contiguous(),
            m,
            sh_r.shexp_w2[0],
            sh_r.shexp_w2[1],
            loop_rows,
            local_shexp,
        )
        shexp_sum += local_shexp.float()

    cat_q = torch.cat([q_shards[s] for s in sorted(q_shards)], dim=1)
    assert torch.equal(cat_q, ref_wqb)
    assert torch.equal(wob_sum[loop_rows == 0], torch.zeros_like(wob_sum[loop_rows == 0]))
    torch.testing.assert_close(
        wob_sum.to(torch.bfloat16), ref_wob, atol=2e-2, rtol=2e-2
    )
    assert torch.equal(shexp_sum[loop_rows == 0], torch.zeros_like(shexp_sum[loop_rows == 0]))
    torch.testing.assert_close(
        shexp_sum.to(torch.bfloat16), ref_shexp, atol=2e-2, rtol=2e-2
    )


# ---------------------------------------------------------------------------
# 4. DSpark Separate loop_main_proj (TP=3 1728-row padding, can_run, mixed batch)
# ---------------------------------------------------------------------------


@contextmanager
def _mock_tp_env(monkeypatch, tp_rank: int, tp_size: int):
    import spark_ds41.model.engram as engram_mod
    import vllm.distributed as vdist
    import vllm.distributed.parallel_state as pstate
    import vllm.model_executor.layers.linear as vlinear

    monkeypatch.setattr(
        pstate,
        "_TP",
        SimpleNamespace(world_size=tp_size, rank_in_group=tp_rank, cpu_group=None),
    )
    for mod in (vdist, pstate, vlinear, engram_mod, dspark_mod):
        if hasattr(mod, "get_tensor_model_parallel_world_size"):
            monkeypatch.setattr(mod, "get_tensor_model_parallel_world_size", lambda: tp_size)
        if hasattr(mod, "get_tensor_model_parallel_rank"):
            monkeypatch.setattr(mod, "get_tensor_model_parallel_rank", lambda: tp_rank)
    yield


def test_dspark_padded_tp3_loop_main_proj_and_mixed_batch_isolation(monkeypatch):
    # Real dimensions: [5120, 15360] F8_E4M3 + [160, 480] F8_E8M0 -> TP=3 pads 5120 -> 5184 (1728 rows/rank, 54 scale blocks/rank).
    out_dim, in_dim = 5120, 15360
    torch.manual_seed(2026)
    folded_w = torch.randint(1, 100, (out_dim, in_dim), dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    folded_s = torch.randint(120, 130, (out_dim // 32, in_dim // 32), dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )
    folded = {
        "mtp.0.main_proj.weight": folded_w,
        "mtp.0.main_proj.scale": folded_s,
    }

    quant_cfg = DeepseekV41FP8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[32, 32],
    )

    for rank in range(3):
        with _mock_tp_env(monkeypatch, tp_rank=rank, tp_size=3):
            base_proj = _PaddedColumnParallelLinear(
                in_dim,
                out_dim,
                bias=False,
                return_bias=False,
                quant_config=quant_cfg,
                prefix="model.main_proj",
                gather_output=True,
            )
            assert base_proj.weight.shape == (1728, in_dim)
            assert base_proj.weight_scale_inv.shape == (54, in_dim // 32)
            base_proj.weight.data.view(torch.uint8).fill_(7)
            base_proj.weight_scale_inv.data.view(torch.uint8).fill_(127)
            orig_w_bytes = base_proj.weight.data.view(torch.uint8).clone()
            orig_s_bytes = base_proj.weight_scale_inv.data.view(torch.uint8).clone()

            dspark_model = object.__new__(dspark_mod.DSparkDeepseekV4Model)
            nn.Module.__init__(dspark_model)
            dspark_model.hidden_size = out_dim
            dspark_model._main_proj_tp = True
            dspark_model._main_proj_cls = _PaddedColumnParallelLinear
            dspark_model._main_proj_input_size = in_dim
            dspark_model._main_proj_prefix = "model.loop_main_proj"
            dspark_model._quant_config = quant_cfg
            dspark_model.main_proj = base_proj
            dspark_model.loop_main_proj = None
            dspark_model._loop_runtime = None

            process_calls: list[nn.Module] = []
            qm_cls = type(base_proj.quant_method)
            if not hasattr(qm_cls, "_orig_test_pwl"):
                qm_cls._orig_test_pwl = qm_cls.process_weights_after_loading
            orig_process = qm_cls._orig_test_pwl

            def _spy_process(self_qm, layer):
                process_calls.append(layer)
                if callable(orig_process):
                    orig_process(self_qm, layer)

            monkeypatch.setattr(
                qm_cls,
                "process_weights_after_loading",
                _spy_process,
            )

            loop_proj = dspark_model.bind_loop_main_proj(
                "weight_scale_inv", folded_tensors=folded
            )
            assert loop_proj is not None
            assert loop_proj is dspark_model.loop_main_proj
            assert loop_proj is not dspark_model.main_proj
            assert process_calls == [loop_proj]

            # Stock self.main_proj MUST remain 100% untouched!
            assert torch.equal(base_proj.weight.data.view(torch.uint8), orig_w_bytes)
            assert torch.equal(
                base_proj.weight_scale_inv.data.view(torch.uint8), orig_s_bytes
            )

            assert loop_proj.weight.shape == (1728, in_dim)
            assert loop_proj.weight_scale_inv.shape == (54, in_dim // 32)
            row_s = rank * 1728
            valid_rows = min(1728, out_dim - row_s)
            assert torch.equal(
                loop_proj.weight.data.view(torch.uint8)[:valid_rows],
                folded_w.view(torch.uint8)[row_s : row_s + valid_rows],
            )
            valid_blocks = valid_rows // 32
            assert torch.equal(
                loop_proj.weight_scale_inv.data.view(torch.uint8)[:valid_blocks],
                folded_s.view(torch.uint8)[
                    row_s // 32 : row_s // 32 + valid_blocks
                ],
            )
            if rank == 2:
                # Rank 2 owns 1664 logical rows + 64 zero-padded tail rows!
                assert valid_rows == 1664
                assert int(loop_proj.weight.data.view(torch.uint8)[1664:].abs().sum()) == 0
                assert (
                    int(loop_proj.weight_scale_inv.data.view(torch.uint8)[52:].abs().sum())
                    == 0
                )

    # Verify DSparkContextCudaGraphs.can_run & combine_hidden_states 0-ULP isolation
    loop_rt = SimpleNamespace(
        step_active=False,
        step_all_loop=False,
        rows=torch.tensor([0, 1, 0, 1, 0], dtype=torch.int32),
        step_rows=lambda n: loop_rt.rows[:n],
    )
    ctx_graph = object.__new__(dspark_mod.DSparkContextCudaGraphs)
    ctx_graph.model = SimpleNamespace(_get_loop_runtime=lambda: loop_rt)
    ctx_graph.manager = SimpleNamespace(
        dispatch=lambda *a: "desc_4",
        graphs={"desc_4": object()},
    )
    assert ctx_graph.can_run(4) is True
    loop_rt.step_active = True
    assert ctx_graph.can_run(4) is False
    loop_rt.step_active = False
    assert ctx_graph.can_run(4) is True

    # combine_hidden_states 0-ULP stock/weightless preservation in mixed batches
    d_small = 128
    w_base = torch.randn((d_small, 3 * d_small), dtype=torch.bfloat16) * 0.1
    w_loop = torch.randn((d_small, 3 * d_small), dtype=torch.bfloat16) * 0.1
    base_calls = 0
    loop_calls = 0

    def _run_base(x):
        nonlocal base_calls
        base_calls += 1
        return torch.einsum("ti,oi->to", x.float(), w_base.float()).to(torch.bfloat16)

    def _run_loop(x):
        nonlocal loop_calls
        loop_calls += 1
        return torch.einsum("ti,oi->to", x.float(), w_loop.float()).to(torch.bfloat16)

    comb_model = object.__new__(dspark_mod.DSparkDeepseekV4Model)
    nn.Module.__init__(comb_model)
    comb_model.hidden_size = d_small
    comb_model.main_proj = _run_base
    comb_model.loop_main_proj = _run_loop
    comb_model.main_norm = lambda x, out=None: (x * 0.5).to(torch.bfloat16)
    comb_model._context_kv_projections = []
    comb_model._loop_runtime = loop_rt

    aux = torch.randn((5, 3 * d_small), dtype=torch.bfloat16)

    loop_rt.step_active = False
    out_stock = comb_model.combine_hidden_states(aux)
    assert base_calls == 1 and loop_calls == 0

    loop_rt.step_active = True
    loop_rt.step_all_loop = True
    out_all_loop = comb_model.combine_hidden_states(aux)
    assert base_calls == 1 and loop_calls == 1

    loop_rt.step_active = True
    loop_rt.step_all_loop = False
    out_mixed = comb_model.combine_hidden_states(aux)
    assert base_calls == 2 and loop_calls == 2

    # 0-ULP bitwise equality for unmarked stock/weightless rows AND marked loop rows!
    assert torch.equal(out_mixed[[0, 2, 4]], out_stock[[0, 2, 4]])
    assert torch.equal(out_mixed[[1, 3]], out_all_loop[[1, 3]])


# ---------------------------------------------------------------------------
# 5. Pure-TileLang Kernel Verification (sm_121a compile, exact math, batch
#    invariance, mixed-batch 0-ULP isolation, outlier & cross-row NaN firewall)
# ---------------------------------------------------------------------------


def test_tilelang_kernels_compile_cleanly_for_sm121a():
    assert tilelang_loop.required_workspace_bytes(16384) == 64 * 1024 * 1024

    # Real AC7.1 TP=4 shapes including q_lora_rank=1280 (wqakv n=1792, wq_b k=1280).
    calls = tilelang_loop.build_loop_kernel_calls(
        bf16_lora_shapes={(5120, 128, 1792), (1280, 64, 8192)},
        mxfp8_lora_shapes={(2048, 64, 5120), (576, 64, 5120)},
        hidden_size=5120,
        hc_mult=4,
        entry_rank=128,
        anchor_only=False,
        enable_cd=True,
        enable_2pass=True,
        enable_dspark_select=True,
    )
    calls_1pass = tilelang_loop.build_loop_kernel_calls(
        bf16_lora_shapes=set(),
        mxfp8_lora_shapes=set(),
        hidden_size=5120,
        hc_mult=4,
        entry_rank=128,
        anchor_only=True,
        enable_cd=False,
        enable_2pass=False,
        enable_dspark_select=False,
    )
    all_calls = [*calls, *calls_1pass]
    assert len(all_calls) >= 16

    target = {"kind": "cuda", "arch": "sm_121a"}
    seen: set[tuple[int, tuple, tuple]] = set()
    for fn, args, kwargs in all_calls:
        key = (id(fn), args, tuple(sorted(kwargs.items())))
        if key in seen:
            continue
        seen.add(key)
        prev_target = getattr(fn, "target", None)
        try:
            fn.target = target
            compiled = fn(*args, **kwargs)
            assert compiled is not None
        finally:
            if prev_target is not None:
                fn.target = prev_target


def test_lora_bf16_mxfp8_wqakv_and_entry_exact_math_and_0ulp_anchor_equivalence():
    torch.manual_seed(42)
    m = 9
    loop_rows = torch.tensor([1, 0, 1, 1, 0, 1, 0, 0, 1], dtype=torch.int32)
    active = loop_rows != 0

    # 1) BF16 LoRA + stacked wqakv (k=1280, r_total=128, n=1792)
    k_bf16, r_tot, n_out = 1280, 128, 1792
    x_bf16 = torch.randn((m, k_bf16), dtype=torch.bfloat16) * 0.25
    a_bf16 = torch.randn((k_bf16, r_tot), dtype=torch.bfloat16) * 0.05
    b_bf16 = torch.zeros((r_tot, n_out), dtype=torch.bfloat16)
    b_bf16[:64, :1280] = torch.randn((64, 1280), dtype=torch.bfloat16) * 0.05
    b_bf16[64:, 1280:] = torch.randn((64, 512), dtype=torch.bfloat16) * 0.05
    base_out = torch.randn((m, n_out), dtype=torch.bfloat16)
    got_bf16 = base_out.clone()
    tilelang_loop.loop_lora_bf16_add_inplace(x_bf16, a_bf16, b_bf16, loop_rows, got_bf16)

    mid_ref = torch.einsum("mk,kr->mr", x_bf16.float(), a_bf16.float()).to(torch.bfloat16)
    delta_ref = torch.einsum("mr,rn->mn", mid_ref.float(), b_bf16.float())
    exp_bf16 = base_out.clone()
    exp_bf16[active] = (base_out[active].float() + delta_ref[active]).to(torch.bfloat16)
    assert torch.equal(got_bf16[~active], base_out[~active])
    torch.testing.assert_close(got_bf16[active], exp_bf16[active], atol=2e-2, rtol=2e-2)

    # 2) MXFP8 Block-32 LoRA with padded scale row stride (k=576 -> 18 blocks, stride=20!)
    k_fp8, r_fp8, n_fp8 = 576, 64, 256
    x_src = torch.randn((m, k_fp8), dtype=torch.bfloat16) * 0.3
    xq_u8, xs_contig = _encode_mxfp8_block32(x_src)
    xs_padded_buf = torch.full((m, 20), 0xFF, dtype=torch.uint8)
    xs_padded_buf[:, :18] = xs_contig
    xs_strided = xs_padded_buf[:, :18]
    assert xs_strided.stride(0) == 20

    a_fp8 = torch.randn((k_fp8, r_fp8), dtype=torch.bfloat16) * 0.05
    b_fp8 = torch.randn((r_fp8, n_fp8), dtype=torch.bfloat16) * 0.05
    base_fp8 = torch.randn((m, n_fp8), dtype=torch.bfloat16)
    got_fp8_contig = base_fp8.clone()
    got_fp8_strided = base_fp8.clone()
    tilelang_loop.loop_lora_mxfp8_add_inplace(
        xq_u8, xs_contig, m, a_fp8, b_fp8, loop_rows, got_fp8_contig
    )
    tilelang_loop.loop_lora_mxfp8_add_inplace(
        xq_u8, xs_strided, m, a_fp8, b_fp8, loop_rows, got_fp8_strided
    )
    assert torch.equal(got_fp8_contig, got_fp8_strided)
    assert torch.equal(got_fp8_contig[~active], base_fp8[~active])

    x_dec_bf16 = _decode_mxfp8_block32_f32(xq_u8, xs_contig).to(torch.bfloat16)
    mid_fp8 = torch.einsum("mk,kr->mr", x_dec_bf16.float(), a_fp8.float()).to(torch.bfloat16)
    delta_fp8 = torch.einsum("mr,rn->mn", mid_fp8.float(), b_fp8.float())
    exp_fp8 = base_fp8.clone()
    exp_fp8[active] = (base_fp8[active].float() + delta_fp8[active]).to(torch.bfloat16)
    torch.testing.assert_close(
        got_fp8_contig[active], exp_fp8[active], atol=2e-2, rtol=2e-2
    )

    # 3) WorkspaceEntry full 5120-dim 2-Pass vs FP32 reference AND 0-ULP 1-Pass Anchor-Only equivalence!
    d_full, hc, r_ent = 5120, 4, 128
    t_ent = 4
    rows_ent = torch.tensor([1, 0, 1, 0], dtype=torch.int32)
    anchor_h = torch.randn((t_ent, hc, d_full), dtype=torch.bfloat16) * 0.5
    s_curr = torch.randn((t_ent, hc, d_full), dtype=torch.bfloat16) * 0.5
    gs = torch.randn((hc, d_full), dtype=torch.float32) * 0.3
    gm = torch.randn((hc, d_full), dtype=torch.float32) * 0.3
    a_full = torch.randn((2 * d_full, r_ent), dtype=torch.float32) * 0.03
    b_full = torch.randn((r_ent, d_full), dtype=torch.float32) * 0.03

    ew_2pass = loop_mod.WorkspaceEntry(gs=gs, gm=gm, a=a_full, b=b_full)
    got_2pass = loop_mod.entry_apply_with_weights(
        anchor_h, s_curr, ew_2pass, rows_ent, anchor_only=False
    )
    ref_2pass = _fp32_entry_ref(
        anchor_h, s_curr, gs, gm, a_full, b_full, rows_ent, anchor_only=False
    )
    assert torch.equal(got_2pass[rows_ent == 0], s_curr[rows_ent == 0])
    torch.testing.assert_close(
        got_2pass[rows_ent != 0], ref_2pass[rows_ent != 0], atol=2e-2, rtol=2e-2
    )

    # When gs == 0 and A[:5120, :] == 0, 2-Pass and 1-Pass Anchor-Only MUST be 0-ULP bitwise identical!
    a_zero_s = a_full.clone()
    a_zero_s[:d_full, :].zero_()
    ew_zero_s = loop_mod.WorkspaceEntry(
        gs=torch.zeros_like(gs), gm=gm, a=a_zero_s, b=b_full
    )
    ew_1pass = ew_zero_s.anchor_only()
    out_via_2pass = loop_mod.entry_apply_with_weights(
        anchor_h, s_curr, ew_zero_s, rows_ent, anchor_only=False, out=anchor_h.clone()
    )
    out_via_1pass = loop_mod.entry_apply_with_weights(
        anchor_h, anchor_h, ew_1pass, rows_ent, anchor_only=True, out=anchor_h.clone()
    )
    assert torch.equal(out_via_2pass, out_via_1pass)


def test_batch_invariance_0_ulp_m1_vs_m9_mixed_batch():
    torch.manual_seed(777)
    target_idx = 5
    m_batch = 9
    rows_m1 = torch.tensor([1], dtype=torch.int32)
    rows_m9 = torch.tensor([0, 1, 0, 0, 1, 1, 0, 1, 0], dtype=torch.int32)

    # Inject NaNs in unmarked rows of the M=9 batch to prove zero cross-row interference!
    k, r, n = 1536, 64, 512
    x_m9 = torch.randn((m_batch, k), dtype=torch.bfloat16)
    x_m9[0, :] = float("nan")
    x_m9[3, :] = float("inf")
    x_m1 = x_m9[target_idx : target_idx + 1].clone()
    a = torch.randn((k, r), dtype=torch.bfloat16) * 0.05
    b = torch.randn((r, n), dtype=torch.bfloat16) * 0.05
    base_m9 = torch.randn((m_batch, n), dtype=torch.bfloat16)
    base_m1 = base_m9[target_idx : target_idx + 1].clone()

    out_m1 = base_m1.clone()
    out_m9 = base_m9.clone()
    tilelang_loop.loop_lora_bf16_add_inplace(x_m1, a, b, rows_m1, out_m1)
    tilelang_loop.loop_lora_bf16_add_inplace(x_m9, a, b, rows_m9, out_m9)
    assert torch.equal(out_m1[0], out_m9[target_idx])

    # MXFP8 LoRA batch invariance
    xq_m9, xs_m9 = _encode_mxfp8_block32(
        torch.where(torch.isfinite(x_m9), x_m9, torch.zeros_like(x_m9))
    )
    xs_m9[0, :] = 0xFF
    xq_m9[3, :] = 0x7F
    xq_m1 = xq_m9[target_idx : target_idx + 1].clone()
    xs_m1 = xs_m9[target_idx : target_idx + 1].clone()
    fp8_m1 = base_m1.clone()
    fp8_m9 = base_m9.clone()
    tilelang_loop.loop_lora_mxfp8_add_inplace(xq_m1, xs_m1, 1, a, b, rows_m1, fp8_m1)
    tilelang_loop.loop_lora_mxfp8_add_inplace(xq_m9, xs_m9, m_batch, a, b, rows_m9, fp8_m9)
    assert torch.equal(fp8_m1[0], fp8_m9[target_idx])

    # WorkspaceEntry (both 2-Pass and 1-Pass Anchor-Only) batch invariance
    d, hc, r_e = 256, 4, 32
    anc_m9 = torch.randn((m_batch, hc, d), dtype=torch.bfloat16)
    s_m9 = torch.randn((m_batch, hc, d), dtype=torch.bfloat16)
    anc_m9[2] = float("nan")
    s_m9[6] = float("nan")
    anc_m1 = anc_m9[target_idx : target_idx + 1].clone()
    s_m1 = s_m9[target_idx : target_idx + 1].clone()
    ew = loop_mod.WorkspaceEntry(
        gs=torch.randn((hc, d), dtype=torch.float32) * 0.2,
        gm=torch.randn((hc, d), dtype=torch.float32) * 0.2,
        a=torch.randn((2 * d, r_e), dtype=torch.float32) * 0.05,
        b=torch.randn((r_e, d), dtype=torch.float32) * 0.05,
    )
    for anchor_only in (False, True):
        ew_use = ew.anchor_only() if anchor_only else ew
        e_m1 = loop_mod.entry_apply_with_weights(
            anc_m1, s_m1, ew_use, rows_m1, anchor_only=anchor_only
        )
        e_m9 = loop_mod.entry_apply_with_weights(
            anc_m9, s_m9, ew_use, rows_m9, anchor_only=anchor_only
        )
        assert torch.equal(e_m1[0], e_m9[target_idx])

    # loop_cd batch invariance
    cd_m1 = loop_mod.loop_cd(s_m1, anc_m1, 0.35, rows_m1)
    cd_m9 = loop_mod.loop_cd(s_m9, anc_m9, 0.35, rows_m9)
    assert torch.equal(cd_m1[0], cd_m9[target_idx])


def test_outlier_1e30_and_cross_row_nan_firewall_inside_16_row_tile():
    torch.manual_seed(31415)
    d, hc, r = 256, 4, 32
    ew = loop_mod.WorkspaceEntry(
        gs=torch.randn((hc, d), dtype=torch.float32) * 0.2,
        gm=torch.randn((hc, d), dtype=torch.float32) * 0.3,
        a=torch.randn((2 * d, r), dtype=torch.float32) * 0.05,
        b=torch.randn((r, d), dtype=torch.float32) * 0.05,
    )

    # 1) BF16 outlier 1e30 (and 3e38) must NOT overflow amax-scaled RMS norm to NaN!
    anc_out = torch.randn((2, hc, d), dtype=torch.bfloat16)
    s_out = torch.randn((2, hc, d), dtype=torch.bfloat16)
    anc_out[0, 1, 7] = torch.tensor(1.0e30, dtype=torch.float32).to(torch.bfloat16)
    s_out[0, 2, 13] = torch.tensor(3.0e38, dtype=torch.float32).to(torch.bfloat16)
    rows_2 = torch.tensor([1, 1], dtype=torch.int32)

    for anchor_only in (False, True):
        ew_use = ew.anchor_only() if anchor_only else ew
        res = loop_mod.entry_apply_with_weights(
            anc_out, s_out, ew_use, rows_2, anchor_only=anchor_only
        )
        assert torch.isfinite(res).all()
        ref = _fp32_entry_ref(
            anc_out,
            s_out,
            ew_use.gs,
            ew_use.gm,
            ew_use.a,
            ew_use.b,
            rows_2,
            anchor_only=anchor_only,
        )
        torch.testing.assert_close(res, ref, atol=2e-2, rtol=2e-2)

    # 2) Cross-row NaN firewall inside a single 16-row BLOCK_M=16 tile:
    # Inject NaN in row 3 under BOTH loop_rows[3] == 1 and loop_rows[3] == 0.
    m_tile = 16
    clean_x = torch.randn((m_tile, d), dtype=torch.bfloat16)
    clean_xq, clean_xs = _encode_mxfp8_block32(clean_x)
    clean_anc = torch.randn((m_tile, hc, d), dtype=torch.bfloat16)
    clean_s = torch.randn((m_tile, hc, d), dtype=torch.bfloat16)
    a_l = torch.randn((d, r), dtype=torch.bfloat16) * 0.05
    b_l = torch.randn((r, d), dtype=torch.bfloat16) * 0.05
    base_out = torch.randn((m_tile, d), dtype=torch.bfloat16)
    sibling_idx = [i for i in range(m_tile) if i != 3]

    for poisoned_mark in (0, 1):
        loop_rows = torch.ones((m_tile,), dtype=torch.int32)
        loop_rows[3] = poisoned_mark
        loop_rows[10] = 0

        ref_bf16 = base_out.clone()
        tilelang_loop.loop_lora_bf16_add_inplace(clean_x, a_l, b_l, loop_rows, ref_bf16)

        poison_x = clean_x.clone()
        poison_x[3, 5] = float("nan")
        poison_x[3, 19] = float("-inf")
        got_bf16 = base_out.clone()
        tilelang_loop.loop_lora_bf16_add_inplace(poison_x, a_l, b_l, loop_rows, got_bf16)
        assert torch.isfinite(got_bf16).all()
        assert torch.equal(got_bf16[sibling_idx], ref_bf16[sibling_idx])

        ref_fp8 = base_out.clone()
        tilelang_loop.loop_lora_mxfp8_add_inplace(
            clean_xq, clean_xs, m_tile, a_l, b_l, loop_rows, ref_fp8
        )
        poison_xq = clean_xq.clone()
        poison_xs = clean_xs.clone()
        poison_xq[3, 0] = 0x7F
        poison_xq[3, 1] = 0xFF
        poison_xs[3, 2] = 0xFF
        got_fp8 = base_out.clone()
        tilelang_loop.loop_lora_mxfp8_add_inplace(
            poison_xq, poison_xs, m_tile, a_l, b_l, loop_rows, got_fp8
        )
        assert torch.isfinite(got_fp8).all()
        assert torch.equal(got_fp8[sibling_idx], ref_fp8[sibling_idx])

        for anchor_only in (False, True):
            ew_use = ew.anchor_only() if anchor_only else ew
            ref_ent = loop_mod.entry_apply_with_weights(
                clean_anc, clean_s, ew_use, loop_rows, anchor_only=anchor_only
            )
            poison_anc = clean_anc.clone()
            poison_s = clean_s.clone()
            poison_anc[3, 0, 2] = float("nan")
            poison_s[3, 2, 9] = float("nan")
            got_ent = loop_mod.entry_apply_with_weights(
                poison_anc, poison_s, ew_use, loop_rows, anchor_only=anchor_only
            )
            assert torch.isfinite(got_ent[sibling_idx]).all()
            assert torch.equal(got_ent[sibling_idx], ref_ent[sibling_idx])


# ---------------------------------------------------------------------------
# 6. End-to-End Mixed-Batch 1-Pass & 2-Pass Model Forward 0-ULP Stock Isolation
#    (including Pass-1 slot_mapping=-1 guard, Pass-0 carry restore, L35 lookahead)
# ---------------------------------------------------------------------------


class _DummyMHC:
    supports_async_sinkhorn = False
    supports_fused_aux = False

    def post(self, x, residual, post_mix, res_mix):
        if residual is None:
            return x
        return (residual.float() + post_mix.float() * x.float()).to(torch.bfloat16)

    def collapse(self, streams, pre_mix=None, out=None, **kwargs):
        if pre_mix is None:
            res = streams.float().mean(dim=1).to(torch.bfloat16)
        else:
            w = pre_mix.float().unsqueeze(-1)
            res = (streams.float() * w).sum(dim=1).to(torch.bfloat16)
        if out is not None:
            out.copy_(res)
            return out
        return res


class _DummyLayer(nn.Module):
    def __init__(self, idx: int, hidden: int, hc_mult: int, kv_writes: list):
        super().__init__()
        self.idx = idx
        self.hidden_size = hidden
        self.hc_mult = hc_mult
        self.mhc = _DummyMHC()
        self.engram = None
        self.attn_norm = SimpleNamespace(
            weight=torch.ones(hidden, dtype=torch.bfloat16)
        )
        base_swa = SimpleNamespace(prefix=f"layers.{idx}.swa")
        pass1_swa = SimpleNamespace(prefix=f"layers.{idx}.swa.pass1")
        indexer = (
            SimpleNamespace(k_cache=SimpleNamespace(prefix=f"layers.{idx}.idx_k"))
            if idx in (2, 4)
            else None
        )
        self.attn = SimpleNamespace(
            _base_swa_cache_layer=base_swa,
            swa_cache_layer=base_swa,
            pass_swa_caches=[pass1_swa],
            indexer=indexer,
            compress_ratio=0,
            candidate_source_layer=-1,
            is_index_source=True,
            _dsv41_lora_active=False,
        )
        self._fused_experts = SimpleNamespace(_next_lookahead=("pred_l36", "cache_l36"))
        self.ffn = SimpleNamespace(
            experts=SimpleNamespace(
                routed_experts=SimpleNamespace(
                    quant_method=SimpleNamespace(
                        moe_kernel=SimpleNamespace(fused_experts=self._fused_experts)
                    )
                )
            ),
            shared_experts=None,
        )
        self._kv_writes = kv_writes
        self._lookahead_seen_by_pass: list[object] = []

    def forward(
        self,
        carry,
        positions,
        input_ids,
        *unused,
        **kwargs,
    ):
        res, rm, pm, pre, h = carry
        cur = self.mhc.post(h, res, pm, rm)
        t = cur.shape[0]
        if pre is None:
            pre = torch.full((t, self.hc_mult), 0.25, dtype=torch.float32)

        # Record live slot_mapping seen during this layer execution.
        if model_mod.is_forward_context_available():
            meta_dict = model_mod.get_forward_context().attn_metadata
            if isinstance(meta_dict, dict):
                swa_meta = meta_dict.get(self.attn.swa_cache_layer.prefix)
                if swa_meta is not None:
                    self._kv_writes.append(
                        (
                            self.idx,
                            self.attn.swa_cache_layer.prefix,
                            swa_meta.slot_mapping[:t].clone(),
                        )
                    )
                if self.attn.indexer is not None:
                    im = meta_dict.get(self.attn.indexer.k_cache.prefix)
                    if im is not None:
                        self._kv_writes.append(
                            (
                                self.idx,
                                self.attn.indexer.k_cache.prefix,
                                im.slot_mapping[:t].clone(),
                            )
                        )
        self._lookahead_seen_by_pass.append(self._fused_experts._next_lookahead)

        # Apply deterministic transformation; when LoRA is active, mutate ONLY marked loop_rows!
        scale = 1.0 + 0.03 * (self.idx + 1)
        delta = (cur.float() * (0.05 * (self.idx + 1))).to(torch.bfloat16)
        if getattr(self.attn, "_dsv41_lora_active", False):
            rt = loop_mod.get_active_loop_runtime()
            assert rt is not None
            rows_mask = rt.current_rows(t) != 0
            lora_bump = torch.full_like(delta, 0.125 * (self.idx + 1))
            delta = torch.where(rows_mask[:, None, None], delta + lora_bump, delta)

        new_pre = pre + 0.01 * (self.idx + 1)
        new_pm = torch.full((t, self.hc_mult, 1), scale * 0.1, dtype=torch.float32)
        return delta, cur, new_pm, torch.ones_like(new_pm), new_pre


@pytest.mark.parametrize("anchor_1pass", [True, False])
def test_model_forward_mixed_batch_0_ulp_stock_isolation_and_slot_masking(
    monkeypatch, anchor_1pass
):
    monkeypatch.setattr(
        model_mod,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(model_mod.l2_prefetch, "ENABLED", False)
    monkeypatch.setattr(
        model_mod.torch.cuda, "is_current_stream_capturing", lambda: False
    )

    hidden, hc_mult, num_layers = 64, 4, 6
    core_start, core_end, coda_end = 2, 4, 5
    t_tokens = 6
    # Rows 0, 2, 5 are stock/weightless (0); rows 1, 3, 4 are loop (1).
    loop_rows_full = torch.tensor([0, 1, 0, 1, 1, 0], dtype=torch.int32)
    unmarked = loop_rows_full == 0
    marked = loop_rows_full != 0

    torch.manual_seed(808)
    init_streams = torch.randn((t_tokens, hc_mult, hidden), dtype=torch.bfloat16)
    ids = torch.arange(t_tokens)
    positions = torch.arange(t_tokens)

    ew = loop_mod.WorkspaceEntry(
        gs=torch.randn((hc_mult, hidden), dtype=torch.float32) * 0.2,
        gm=torch.randn((hc_mult, hidden), dtype=torch.float32) * 0.3,
        a=torch.randn((2 * hidden, 16), dtype=torch.float32) * 0.05,
        b=torch.randn((16, hidden), dtype=torch.float32) * 0.05,
    )
    if anchor_1pass:
        ew = ew.anchor_only()

    bundle = loop_mod.LoopAdapterBundle(
        core_start=core_start,
        core_end=core_end,
        passes=2,
        hidden_size=hidden,
        hc_mult=hc_mult,
        entry_rank=16,
        lora_rank=8,
        lora_scale=2.0,
        control=False,
        entries={1: ew},
        core_lora={},
        coda_lora={},
        coda_end=coda_end,
    )
    lcfg = loop_mod.LoopConfig(
        loop_dir="/tmp/unused",
        depth=2,
        cd_omega=0.0 if anchor_1pass else 0.25,
        anchor_only=anchor_1pass,
        anchor_1pass=anchor_1pass,
    )
    rt = loop_mod.LoopRuntime(lcfg, bundle, max_tokens=16)
    rt.weights_bound = True
    rt.device_entries = {1: ew}

    def _run_model(step_active: bool, step_all_loop: bool, rows_vec: torch.Tensor):
        kv_writes: list = []
        layers = nn.ModuleList(
            _DummyLayer(i, hidden, hc_mult, kv_writes) for i in range(num_layers)
        )
        orig_slots = torch.arange(100, 100 + t_tokens, dtype=torch.int64)
        attn_meta: dict[str, SimpleNamespace] = {}
        for i in range(num_layers):
            attn_meta[f"layers.{i}.swa"] = SimpleNamespace(
                slot_mapping=orig_slots.clone()
            )
            attn_meta[f"layers.{i}.swa.pass1"] = SimpleNamespace(
                slot_mapping=orig_slots.clone()
            )
            attn_meta[f"layers.{i}.idx_k"] = SimpleNamespace(
                slot_mapping=orig_slots.clone()
            )

        monkeypatch.setattr(model_mod, "is_forward_context_available", lambda: True)
        monkeypatch.setattr(
            model_mod,
            "get_forward_context",
            lambda: SimpleNamespace(attn_metadata=attn_meta),
        )

        rt.rows[:t_tokens] = rows_vec
        rt.step_active = step_active
        rt.step_all_loop = step_all_loop
        loop_mod.set_active_loop_runtime(rt if step_active else None)

        target = SimpleNamespace(
            embed_input_ids=lambda _: init_streams.clone(),
            prefill_sp_min_rows=0,
            disk_engram=False,
            engram_hash=None,
            start_layer=0,
            end_layer=num_layers,
            ced_decoder_start=1,
            layers=layers,
            aux_hidden_state_layers=set(),
            _sink_columns=None,
            _graph_out=lambda index, rows: None,
            glp=None,
            loop_runtime=rt,
            topk_indices_buffer=None,
            config=SimpleNamespace(hidden_size=hidden),
            norm=lambda x: x,
            _mask_core_pass_slot_mappings=lambda cs, ce, fl, cl: (
                model_mod.DeepseekV4Model._mask_core_pass_slot_mappings(
                    target, cs, ce, fl, cl
                )
            ),
            _get_layer_fused_experts=model_mod.DeepseekV4Model._get_layer_fused_experts,
        )
        out = model_mod.DeepseekV4Model.forward(
            target, ids, positions, None, ced_indices=None
        )
        return out, kv_writes, layers, attn_meta, orig_slots

    out_disabled, _, _, _, _ = _run_model(
        step_active=False,
        step_all_loop=False,
        rows_vec=torch.zeros_like(loop_rows_full),
    )
    out_all_loop, _, _, _, _ = _run_model(
        step_active=True,
        step_all_loop=True,
        rows_vec=torch.ones_like(loop_rows_full),
    )
    out_mixed, kv_writes, layers, attn_meta, orig_slots = _run_model(
        step_active=True,
        step_all_loop=False,
        rows_vec=loop_rows_full,
    )

    # Unmarked stock/weightless rows MUST be 0-ULP bitwise identical to disabled loop!
    assert torch.equal(out_mixed[unmarked], out_disabled[unmarked])
    # Marked loop rows MUST be 0-ULP bitwise identical to all-loop!
    assert torch.equal(out_mixed[marked], out_all_loop[marked])
    assert not torch.equal(out_mixed[marked], out_disabled[marked])

    if not anchor_1pass:
        # Verify Pass-1 mixed-batch slot_mapping guard masked unmarked rows to -1
        # on BOTH pass_swa_caches[0] AND L24 indexer k_cache, and restored original
        # slot_mapping tensors immediately after L35!
        pass1_swa_writes = [
            slots for _, pfx, slots in kv_writes if pfx.endswith(".swa.pass1")
        ]
        assert len(pass1_swa_writes) == (core_end - core_start)
        for slots in pass1_swa_writes:
            assert (slots[unmarked] == -1).all()
            assert torch.equal(slots[marked], orig_slots[marked])

        idx_k_writes = [
            slots for lid, pfx, slots in kv_writes if lid == core_start and pfx.endswith(".idx_k")
        ]
        # Pass 0 saw unmasked slots; Pass 1 saw masked (-1 on unmarked rows) slots!
        assert len(idx_k_writes) == 2
        assert torch.equal(idx_k_writes[0], orig_slots)
        assert (idx_k_writes[1][unmarked] == -1).all()
        assert torch.equal(idx_k_writes[1][marked], orig_slots[marked])

        # Original slot_mapping restored after core Pass 1 (so Coda L36 saw full slots).
        for meta in attn_meta.values():
            assert torch.equal(meta.slot_mapping, orig_slots)

        # Verify L35 (core_end - 1) lookahead was suppressed on Pass 0 and restored on Pass 1!
        l35 = layers[core_end - 1]
        assert l35._lookahead_seen_by_pass == [None, ("pred_l36", "cache_l36")]
        assert l35._fused_experts._next_lookahead == ("pred_l36", "cache_l36")


# ---------------------------------------------------------------------------
# 7. CED Per-Request Window, ModelState Eager/Dummy Guards, OnlineStepCostModel
#    & LayerProgress Per-Step Gating
# ---------------------------------------------------------------------------


def test_ced_per_request_loop_window_preserves_stock_128_window(monkeypatch):
    monkeypatch.setenv("VLLM_DS41_LOOP_CED_REPLAY_WINDOW", "512")
    assert ced_mod.PromptReplay.from_environment().loop_tokens == 512

    # 3 requests in batch: req 0 stock (400 toks), req 1 loop (600 toks), req 2 weightless (400 toks).
    q_lens = [400, 600, 400]
    keep_full = [False, False, False]
    capacities = (128, 256, 512, 768, 1024, 1536, 2048)
    req_windows = [128, 512, 128]

    plan = ced_mod.plan_ced(q_lens, keep_full, capacities, req_windows=req_windows)
    assert plan is not None
    # Stock & weightless keep 128 rows each; loop keeps 512 rows -> 128 + 512 + 128 = 768 rows!
    assert plan.num_tokens == 128 + 512 + 128
    assert plan.capacity == 768
    assert plan.max_query_len == 512

    floors, limits = ced_mod.replay_rows(
        query_lengths=q_lens,
        computed=[0, 0, 0],
        prefill_lens=q_lens,
        prefix_start=[0, 0, 0],
        keep_full=keep_full,
        req_windows=req_windows,
    )
    assert floors == [400 - 128, 600 - 512, 400 - 128]
    assert limits == [128, 512, 128]


def test_model_state_loop_tracking_eager_and_dummy_cudagraph_guard():
    MS = model_state_mod.DeepseekV41ModelState
    state = object.__new__(MS)
    state.loop_runtime = SimpleNamespace(
        step_active=True,
        step_all_loop=True,
        rows=torch.ones(32, dtype=torch.int32),
        step_rows=lambda n: state.loop_runtime.rows[:n],
    )
    state._loop_req_ids = set()
    state._loop_rows_dirty_len = 16
    state.steering = None
    state._steer_req_ids = set()
    state.ced = None
    state.ced_state = None
    state.lookback_token_ids = None
    state.disk_engram_models = ()

    # Track add/remove semantics via loop_endpoint.is_marked
    sp_stock = SamplingParams()
    sp_weightless = SamplingParams(extra_args={"weightless_steer": True})
    sp_loop = SamplingParams(extra_args={"ds41_loop": True})
    assert not loop_endpoint.is_marked(sp_stock)
    assert not loop_endpoint.is_marked(sp_weightless)
    assert loop_endpoint.is_marked(sp_loop)

    state._loop_req_ids.add("req-loop")
    assert state.requires_eager_execution(SimpleNamespace(req_ids=["req-stock"])) is False
    assert (
        state.requires_eager_execution(SimpleNamespace(req_ids=["req-weightless"]))
        is False
    )
    assert (
        state.requires_eager_execution(
            SimpleNamespace(req_ids=["req-stock", "req-loop"])
        )
        is True
    )
    assert (
        state.can_use_single_request_prefill_graph(
            num_reqs=1,
            num_tokens=256,
            req_ids=["req-loop"],
        )
        is False
    )

    # Verify prepare_dummy_inputs clears step_active, step_all_loop, and rows to zero
    # so ZERO loop kernels can ever be captured into stock/weightless CUDA graphs!
    state.loop_runtime.step_active = True
    state.loop_runtime.step_all_loop = True
    state.loop_runtime.rows.fill_(1)
    orig_super = model_state_mod.DefaultModelState.prepare_dummy_inputs
    model_state_mod.DefaultModelState.prepare_dummy_inputs = (
        lambda self_s, num_reqs, num_tokens: {}
    )
    try:
        state.prepare_dummy_inputs(1, 16)
    finally:
        model_state_mod.DefaultModelState.prepare_dummy_inputs = orig_super
    assert state.loop_runtime.step_active is False
    assert state.loop_runtime.step_all_loop is False
    assert int(state.loop_runtime.rows.abs().sum()) == 0


def test_mixed_endpoint_masks_follow_scheduled_requests(monkeypatch):
    from spark_ds41.tilelang import glp_rows

    def mark_rows(rows, idx_mapping, query_start_loc, marks):
        rows.zero_()
        for i, slot in enumerate(idx_mapping):
            rows[query_start_loc[i] : query_start_loc[i + 1]] = marks[slot]

    monkeypatch.setattr(glp_rows, "mark_rows", mark_rows)

    def buffer():
        marks = np.zeros(4, dtype=np.int32)
        return SimpleNamespace(np=marks, copy_to_uva=lambda: torch.from_numpy(marks))

    def runtime():
        rows = torch.zeros(16, dtype=torch.int32)
        return SimpleNamespace(rows=rows, step_rows=lambda n: rows[:n], loop_steps=0)

    cls = model_state_mod.DeepseekV41ModelState
    state = cls.__new__(cls)
    state.rope_state = state.prompt_embeds_state = state.ced_state = None
    state.supports_mm_inputs = False
    state.lookback_token_ids = state._ced_streaming_prefix_start = None
    state.disk_engram_models = ()
    state._ced_prompt_logprobs = set()
    state._ced_prefix_start = {}
    state._ced_recovery_prompt_end = {}
    state._prefill_tokens = {}
    state.single_request_prefill_cudagraph_tokens = 4
    state.steering, state.loop_runtime = runtime(), runtime()
    state.steered_requests, state.loop_requests = buffer(), buffer()
    state._steered_req_ids, state._loop_req_ids = set(), set()

    def add(slot, name, **flags):
        state.add_request(
            slot,
            SimpleNamespace(
                req_id=name,
                prefill_token_ids=None,
                num_computed_tokens=0,
                sampling_params=SamplingParams(extra_args=flags),
            ),
        )

    class Batch(SimpleNamespace):
        @property
        def idx_mapping_np(self):
            pytest.fail("Endpoint dispatch should use live IDs, not gather slot flags")

    def step(ids, slots, starts):
        batch = Batch(
            req_ids=ids,
            num_reqs=len(ids),
            num_tokens_after_padding=starts[-1] + 1,
            idx_mapping=torch.tensor(slots),
            query_start_loc=torch.tensor(starts),
        )
        eager = state.requires_eager_execution(batch)
        state.prepare_inputs(batch, None)
        assert state.loop_runtime.step_active == eager
        return eager

    add(0, "stock")
    assert not step(["stock"], [0], [0, 1])
    add(3, "weightless", weightless_steer=True)
    add(1, "loop", ds41_loop=True)
    assert step(["weightless", "loop", "stock"], [3, 1, 0], [0, 2, 5, 6])
    assert not state.loop_runtime.step_all_loop
    assert state.steering.rows[:7].tolist() == [1, 1, 0, 0, 0, 0, 0]
    assert state.loop_runtime.rows[:7].tolist() == [0, 0, 1, 1, 1, 0, 0]

    # The loop remains resident but does not participate in this step.
    assert not step(["stock", "weightless"], [0, 3], [0, 1, 2])
    assert not state.loop_runtime.rows.any()
    assert state.steering.rows[:3].tolist() == [0, 1, 0]
    assert state.can_use_single_request_prefill_graph(1, 4, ["weightless"])
    assert step(["loop"], [1], [0, 4])
    assert state.loop_runtime.step_all_loop
    assert not state.steering.rows.any()
    assert state.loop_runtime.loop_steps == 2

    state.remove_request("loop")
    state.remove_request("weightless")
    add(1, "new-stock")
    assert not step(["new-stock"], [1], [0, 1])
    assert not state.loop_runtime.step_all_loop
    assert not state.loop_runtime.rows.any()
    assert not state.steering.step_active
    assert state.loop_runtime.loop_steps == 2


def test_late_admission_per_step_gating():
    recorded: list[int] = []

    class _FakeEvent:
        def record(self):
            recorded.append(1)

    loop_rt = SimpleNamespace(step_active=False)
    layers = nn.ModuleList([nn.Identity() for _ in range(4)])
    fake_model = SimpleNamespace(layers=layers, loop_runtime=loop_rt)
    prog = LayerProgress(fake_model, layer=2, event_factory=_FakeEvent)

    # Pure stock / weightless step (step_active=False): ALWAYS records even if flag were set!
    layers[2](torch.zeros(1))
    assert len(recorded) == 1
    layers[2]._skip_late_admission_record = True
    loop_rt.step_active = False
    layers[2](torch.zeros(1))
    assert len(recorded) == 2

    # Active 2-Pass loop step (step_active=True): skips Pass 0 (_skip=True), records Pass 1 (_skip=False)!
    loop_rt.step_active = True
    layers[2]._skip_late_admission_record = True
    layers[2](torch.zeros(1))
    assert len(recorded) == 2
    layers[2]._skip_late_admission_record = False
    layers[2](torch.zeros(1))
    assert len(recorded) == 3


@pytest.mark.parametrize("m", [1, 4, 17])
def test_non_packed_column_sliced_and_m1_views_preserve_exact_math_and_unmarked_rows(m: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device="cpu").manual_seed(20261209 + m)

    loop_rows_wide = torch.zeros((m * 2,), dtype=torch.int32)
    for r in range(m):
        loop_rows_wide[r * 2] = 1 if (r % 2 == 0) else 0
    loop_rows_strided = loop_rows_wide[::2].to(device)  # stride(0) == 2 even on M=1!
    loop_rows_packed = loop_rows_strided.contiguous()
    if m == 1:
        assert loop_rows_strided.stride(0) == 2

    # 1) BF16 LoRA on column-sliced qr_kv (stride(0) > n, is_contiguous()==True on M=1!)
    k_bf16, r_lora, n_out, n_pad = 256, 64, 192, 64
    x_wide = torch.randn((m, k_bf16 + 32), generator=gen, dtype=torch.bfloat16).to(device)
    x_sliced = x_wide[:, :k_bf16]
    a_bf16 = (torch.randn((k_bf16, r_lora), generator=gen, dtype=torch.bfloat16) * 0.05).to(device)
    b_bf16 = (torch.randn((r_lora, n_out), generator=gen, dtype=torch.bfloat16) * 0.05).to(device)
    out_full = torch.randn((m, n_out + n_pad), generator=gen, dtype=torch.bfloat16).to(device)
    out_tail_before = out_full[:, n_out:].clone()
    out_unmarked_before = out_full[:, :n_out].clone()
    out_ref = out_full[:, :n_out].contiguous().clone()

    if m == 1:
        assert out_full[:, :n_out].is_contiguous() is True
        assert out_full[:, :n_out].stride(0) == n_out + n_pad

    tilelang_loop.loop_lora_bf16_add_inplace(
        x_sliced, a_bf16, b_bf16, loop_rows_strided, out_full[:, :n_out]
    )
    tilelang_loop.loop_lora_bf16_add_inplace(
        x_sliced.contiguous(), a_bf16, b_bf16, loop_rows_packed, out_ref
    )
    assert torch.equal(out_full[:, :n_out], out_ref)
    assert torch.equal(out_full[:, n_out:], out_tail_before)
    for r in range(m):
        if int(loop_rows_packed[r].item()) == 0:
            assert torch.equal(out_full[r, :n_out], out_unmarked_before[r])

    # 2) MXFP8 LoRA on column-sliced out and padded values/scales
    k_fp8 = 256
    xq_wide = torch.randint(0, 120, (m + 2, k_fp8 + 32), generator=gen, dtype=torch.uint8).to(device)
    xs_wide = torch.randint(120, 132, (m + 2, (k_fp8 // 32) + 4), generator=gen, dtype=torch.uint8).to(device)
    a_fp8 = (torch.randn((k_fp8, r_lora), generator=gen, dtype=torch.bfloat16) * 0.05).to(device)
    out_fp8_full = torch.randn((m, n_out + n_pad), generator=gen, dtype=torch.bfloat16).to(device)
    out_fp8_ref = out_fp8_full[:, :n_out].contiguous().clone()
    tilelang_loop.loop_lora_mxfp8_add_inplace(
        xq_wide[:m, :k_fp8], xs_wide[:m, : k_fp8 // 32], m, a_fp8, b_bf16, loop_rows_strided, out_fp8_full[:, :n_out]
    )
    tilelang_loop.loop_lora_mxfp8_add_inplace(
        xq_wide[:m, :k_fp8].contiguous(),
        xs_wide[:m, : k_fp8 // 32].contiguous(),
        m,
        a_fp8,
        b_bf16,
        loop_rows_packed,
        out_fp8_ref,
    )
    assert torch.equal(out_fp8_full[:, :n_out], out_fp8_ref)

    # 3) WorkspaceEntry (1-pass anchor_only and 2-pass) on 3D [M, hc, D] where M=1 has stride (hc*D, 1)
    hc, d_entry, r_entry = 4, 128, 64
    anchor = torch.randn((m, hc, d_entry), generator=gen, dtype=torch.bfloat16).to(device)
    state = torch.randn((m, hc, d_entry), generator=gen, dtype=torch.bfloat16).to(device)
    tanh_gs = (torch.randn((hc, d_entry), generator=gen, dtype=torch.float32) * 0.2).to(device)
    gm = (torch.randn((hc, d_entry), generator=gen, dtype=torch.float32) * 0.2).to(device)
    a_ent = (torch.randn((2 * d_entry, r_entry), generator=gen, dtype=torch.bfloat16) * 0.05).to(device)
    b_ent = (torch.randn((r_entry, d_entry), generator=gen, dtype=torch.bfloat16) * 0.05).to(device)
    for anc_only in (True, False):
        got_ent = tilelang_loop.loop_entry_apply(
            anchor, state, tanh_gs, gm, a_ent, b_ent, loop_rows_strided, anchor_only=anc_only
        )
        for r in range(m):
            if int(loop_rows_packed[r].item()) == 0:
                assert torch.equal(got_ent[r], state[r])

    # 4) LoopCD, row_select, and mask_slots on non-packed views
    cd_out = tilelang_loop.loop_cd_apply(anchor, state, loop_rows_strided, omega=0.5)
    for r in range(m):
        if int(loop_rows_packed[r].item()) == 0:
            assert torch.equal(cd_out[r], anchor[r])

    sel_base = out_full[:, :n_out].clone()
    sel_other = torch.randn((m, n_out + n_pad), generator=gen, dtype=torch.bfloat16).to(device)[:, :n_out]
    tilelang_loop.loop_row_select_bf16(sel_base, sel_other, loop_rows_strided, out=out_full[:, :n_out])
    for r in range(m):
        expected_row = sel_other[r] if int(loop_rows_packed[r].item()) != 0 else sel_base[r]
        assert torch.equal(out_full[r, :n_out], expected_row)

    slots_wide = torch.arange(m * 2, dtype=torch.int64, device=device)
    out_slots_wide = torch.zeros(m * 2, dtype=torch.int64, device=device)
    tilelang_loop.loop_mask_slots(slots_wide[::2], loop_rows_strided, out=out_slots_wide[::2])
    for r in range(m):
        expected_slot = int(slots_wide[r * 2].item()) if int(loop_rows_packed[r].item()) != 0 else -1
        assert int(out_slots_wide[r * 2].item()) == expected_slot


def test_mxfp8_lora_part_buffer_never_aliases_preallocated_workspace(monkeypatch):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device="cpu").manual_seed(998877)
    m, k, r_lora, n_out = 32, 4096, 64, 256  # k=4096 => split_k=8

    # Simulate wo.py / moe.py placing (xq, sf) at offset 0 of current_preallocated_workspace()!
    fake_ws = torch.zeros((4 * 1024 * 1024,), dtype=torch.uint8, device=device)
    xq_bytes = m * k
    sf_bytes = m * (k // 32)
    xq_src = torch.randint(1, 120, (m, k), generator=gen, dtype=torch.uint8).to(device)
    sf_src = torch.randint(122, 130, (m, k // 32), generator=gen, dtype=torch.uint8).to(device)
    fake_ws[:xq_bytes].copy_(xq_src.view(-1))
    fake_ws[xq_bytes : xq_bytes + sf_bytes].copy_(sf_src.view(-1))
    xq_ws = fake_ws[:xq_bytes].view(m, k)
    sf_ws = fake_ws[xq_bytes : xq_bytes + sf_bytes].view(m, k // 32)

    try:
        import vllm.v1.worker.workspace as ws_mod

        monkeypatch.setattr(ws_mod, "current_preallocated_workspace", lambda: fake_ws)
    except Exception:
        pass

    tilelang_loop.reserve_loop_workspace(m, device=device)
    a = (torch.randn((k, r_lora), generator=gen, dtype=torch.bfloat16) * 0.05).to(device)
    b = (torch.randn((r_lora, n_out), generator=gen, dtype=torch.bfloat16) * 0.05).to(device)
    loop_rows = torch.ones((m,), dtype=torch.int32, device=device)
    base_out = torch.randn((m, n_out), generator=gen, dtype=torch.bfloat16).to(device)

    out_ws_1 = base_out.clone()
    out_ws_2 = base_out.clone()
    out_ref = base_out.clone()
    tilelang_loop.loop_lora_mxfp8_add_inplace(xq_ws, sf_ws, m, a, b, loop_rows, out_ws_1)
    tilelang_loop.loop_lora_mxfp8_add_inplace(xq_ws, sf_ws, m, a, b, loop_rows, out_ws_2)
    tilelang_loop.loop_lora_mxfp8_add_inplace(xq_src.clone(), sf_src.clone(), m, a, b, loop_rows, out_ref)

    # Workspace-resident (xq, sf) must remain 100% untouched and outputs 0-ULP deterministic!
    assert torch.equal(xq_ws, xq_src)
    assert torch.equal(sf_ws, sf_src)
    assert torch.equal(out_ws_1, out_ref)
    assert torch.equal(out_ws_2, out_ref)


def test_glp_steer_into_mhc_post_pdl_chain_is_race_free():
    if not torch.cuda.is_available():
        pytest.skip("PDL stream serialization race test requires CUDA GPU")
    from spark_ds41.tilelang import glp as tl_glp
    from spark_ds41.tilelang import mhc as tl_mhc

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(20261210)
    tokens, hc_mult, hidden = 48, 4, 5120
    # Mixed batch: loop rows (unsteered), weightless rows (steered), stock rows (unsteered)
    steer_rows = torch.zeros((tokens,), dtype=torch.int32, device=device)
    steer_rows[16:36] = 1

    parts_init = torch.randn((1, tokens, hidden), generator=gen, dtype=torch.bfloat16).to(device)
    res_init = torch.randn((tokens, hc_mult, hidden), generator=gen, dtype=torch.bfloat16).to(device)
    post_init = (torch.randn((tokens, hc_mult), generator=gen, dtype=torch.float32) * 1.5).to(device)
    comb_init = (torch.randn((tokens, hc_mult, hc_mult), generator=gen, dtype=torch.float32) * 0.5).to(device)
    raw_dir = torch.randn((hidden,), generator=gen, dtype=torch.float32)
    direction = (raw_dir / torch.linalg.norm(raw_dir)).to(device)
    alpha = torch.tensor([2.0], dtype=torch.float32, device=device)

    # Synchronized reference between glp_steer and standalone mhc_post (L23 -> L24 loop boundary)
    res_ref = res_init.clone()
    post_ref = post_init.clone()
    comb_ref = comb_init.clone()
    out_ref = torch.empty_like(res_ref)
    tl_glp.glp_steer(parts_init, res_ref, post_ref, comb_ref, steer_rows, direction, alpha, True)
    torch.cuda.synchronize()
    tl_mhc._mhc_post(parts_init[0], res_ref, post_ref, comb_ref, out_ref)
    torch.cuda.synchronize()

    # Back-to-back unsynchronized PDL chain launches across 32 trials must match 0-ULP!
    for _ in range(32):
        res_cur = res_init.clone()
        post_cur = post_init.clone()
        comb_cur = comb_init.clone()
        out_cur = torch.empty_like(res_cur)
        tl_glp.glp_steer(parts_init, res_cur, post_cur, comb_cur, steer_rows, direction, alpha, True)
        tl_mhc._mhc_post(parts_init[0], res_cur, post_cur, comb_cur, out_cur)
        assert torch.equal(out_cur, out_ref)
