# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for general non-looping DeepSeek-V4.1 TileLang LoRA adapter support."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from spark_ds41.model import lora as lora_mod
from spark_ds41.tilelang import lora as tilelang_lora
from spark_ds41.tilelang import wo as tilelang_wo


def _write_peft_dir(
    root: Path,
    *,
    rank: int = 16,
    lora_alpha: float | None = 32.0,
    hidden: int = 128,
    q_rank: int = 64,
    kv_rank: int = 32,
    n_heads: int = 8,
    head_dim: int = 32,
    n_groups: int = 4,
    o_lora_rank: int = 32,
    inter: int = 64,
    layers: tuple[int, ...] = (0, 2),
    target_modules: list[str] | None = None,
    fan_in_fan_out: bool = False,
    with_sha256: bool = False,
    filename: str = "adapter_model.safetensors",
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(42)
    tensors: dict[str, torch.Tensor] = {}

    def _pair(in_dim: int, out_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
        a = torch.randn((rank, in_dim), generator=gen, dtype=torch.float32) * 0.05
        b = torch.randn((out_dim, rank), generator=gen, dtype=torch.float32) * 0.05
        return a, b

    for lid in layers:
        pfx = f"base_model.model.model.layers.{lid}."
        a, b = _pair(hidden, q_rank)
        tensors[f"{pfx}self_attn.q_a_proj.lora_A.weight"] = a
        tensors[f"{pfx}self_attn.q_a_proj.lora_B.weight"] = b

        a, b = _pair(hidden, kv_rank)
        tensors[f"{pfx}self_attn.kv_a_proj_with_mqa.lora_A.weight"] = a
        tensors[f"{pfx}self_attn.kv_a_proj_with_mqa.lora_B.weight"] = b

        a, b = _pair(q_rank, n_heads * head_dim)
        tensors[f"{pfx}self_attn.q_b_proj.lora_A.weight"] = a
        tensors[f"{pfx}self_attn.q_b_proj.lora_B.weight"] = b

        grp_in = (n_heads * head_dim) // n_groups
        for g in range(n_groups):
            a, b = _pair(grp_in, o_lora_rank)
            tensors[f"{pfx}self_attn.o_a_proj.g{g}.lora_A.weight"] = a
            tensors[f"{pfx}self_attn.o_a_proj.g{g}.lora_B.weight"] = b

        a, b = _pair(n_groups * o_lora_rank, hidden)
        tensors[f"{pfx}self_attn.o_b_proj.lora_A.weight"] = a
        tensors[f"{pfx}self_attn.o_b_proj.lora_B.weight"] = b

        mlp_pfx = "mlp" if lid == 0 else "mlp.shared_experts"
        for proj, (idim, odim) in (
            ("gate_proj", (hidden, inter)),
            ("up_proj", (hidden, inter)),
            ("down_proj", (inter, hidden)),
        ):
            a, b = _pair(idim, odim)
            tensors[f"{pfx}{mlp_pfx}.{proj}.lora_A.weight"] = a
            tensors[f"{pfx}{mlp_pfx}.{proj}.lora_B.weight"] = b

    st_path = root / filename
    save_file(tensors, str(st_path))

    cfg: dict[str, object] = {"r": rank, "fan_in_fan_out": fan_in_fan_out}
    if lora_alpha is not None:
        cfg["lora_alpha"] = lora_alpha
    if target_modules is not None:
        cfg["target_modules"] = target_modules
    if with_sha256:
        cfg["adapter_sha256"] = hashlib.sha256(st_path.read_bytes()).hexdigest()
    (root / "adapter_config.json").write_text(json.dumps(cfg))
    return root


def _make_dummy_layer(
    *,
    hidden: int = 128,
    q_rank: int = 64,
    kv_rank: int = 32,
    n_groups: int = 4,
    heads_per_group: int = 2,
    head_dim: int = 32,
    o_lora_rank: int = 32,
    inter: int = 64,
    tp_rank: int = 0,
    tp_size: int = 1,
    padded_groups: int | None = None,
    local_groups: int | None = None,
    dense_mlp: bool = False,
    shexp_mxfp8: bool = True,
    device: torch.device = torch.device("cpu"),
) -> nn.Module:
    p_groups = n_groups // tp_size if padded_groups is None else padded_groups
    l_groups = p_groups if local_groups is None else local_groups
    local_inter = inter // tp_size

    class _DummyAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1, device=device), requires_grad=False)
            self.hidden_size = hidden
            self.q_lora_rank = q_rank
            self.kv_lora_rank = kv_rank
            self.n_groups = n_groups
            self.n_local_groups = l_groups
            self._padded_local_groups = p_groups
            self._heads_per_group = heads_per_group
            self.n_local_heads = l_groups * heads_per_group
            self.head_dim = head_dim
            self.o_lora_rank = o_lora_rank
            self._attn_shard_rank = tp_rank
            self._dsv41_lora_active = False
            self._dsv41_lora = None
            self._dsv41_lora_runtime = None

    class _DummyMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = SimpleNamespace(
                output_size_per_partition=2 * local_inter
            )
            self.down_proj = SimpleNamespace(
                input_size_per_partition=local_inter,
                tilelang_mxfp8_input=shexp_mxfp8,
                reduce_results=tp_size > 1,
                tp_size=tp_size,
            )
            self.act_fn = SimpleNamespace(
                forward_mxfp8=(lambda x: x) if shexp_mxfp8 else None
            )
            self._padded_intermediate_per_rank = local_inter
            self._dsv41_lora_active = False
            self._dsv41_lora = None
            self._dsv41_lora_runtime = None

    class _DummyFFN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.shared_experts = _DummyMLP()
            self.n_shared_experts = 1
            self.padded_intermediate_per_rank = local_inter
            self._moe_shard_rank = tp_rank

    class _DummyLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = _DummyAttn()
            self.ffn = _DummyMLP() if dense_mlp else _DummyFFN()

    return _DummyLayer()


def test_lora_config_env_fail_closed(monkeypatch):
    monkeypatch.delenv("VLLM_DS41_LORA_DIR", raising=False)
    monkeypatch.delenv("VLLM_DS41_LORA_MODEL", raising=False)
    assert lora_mod.LoRAConfig.from_env() is None

    monkeypatch.setenv("VLLM_DS41_LORA_DIR", "/tmp/some-dir")
    with pytest.raises(ValueError, match="VLLM_DS41_LORA_MODEL"):
        lora_mod.LoRAConfig.from_env()

    monkeypatch.delenv("VLLM_DS41_LORA_DIR", raising=False)
    monkeypatch.setenv("VLLM_DS41_LORA_MODEL", "ds41-lora")
    with pytest.raises(ValueError, match="VLLM_DS41_LORA_DIR"):
        lora_mod.LoRAConfig.from_env()

    monkeypatch.setenv("VLLM_DS41_LORA_DIR", "/tmp/some-dir")
    cfg = lora_mod.LoRAConfig.from_env()
    assert cfg == lora_mod.LoRAConfig(lora_dir="/tmp/some-dir", lora_model="ds41-lora")


def test_peft_and_flat_loading_orientation_scaling_and_cli(tmp_path, capsys):
    peft_dir = _write_peft_dir(
        tmp_path / "peft",
        rank=16,
        lora_alpha=32.0,
        layers=(0, 3),
        target_modules=[
            "q_a_proj",
            "kv_a_proj_with_mqa",
            "q_b_proj",
            "o_a_proj",
            "o_b_proj",
            "shared_experts.gate_proj",
            "shared_experts.up_proj",
            "shared_experts.down_proj",
        ],
        with_sha256=True,
    )
    bundle = lora_mod.load_lora_bundle(peft_dir, expected_hidden_size=128, num_layers=8)
    assert bundle.lora_rank == 16
    assert bundle.lora_alpha == 32.0
    assert bundle.lora_scale == pytest.approx(2.0)
    assert bundle.hidden_size == 128
    assert sorted(bundle.layers) == [0, 3]
    assert set(bundle.target_modules) == {
        "wq_a",
        "wkv",
        "wq_b",
        "wo_a",
        "wo_b",
        "w1",
        "w3",
        "w2",
    }
    # PEFT [r, in] / [out, r] transposed cleanly to [in, r] / [r, out].
    l0 = bundle.layers[0]
    assert l0.wq_a is not None and l0.wq_a[0].shape == (128, 16) and l0.wq_a[1].shape == (16, 64)
    assert l0.wkv is not None and l0.wkv[0].shape == (128, 16) and l0.wkv[1].shape == (16, 32)
    assert l0.wo_a is not None and l0.wo_a[0].shape == (4, 64, 16) and l0.wo_a[1].shape == (4, 16, 32)
    assert l0.wo_b is not None and l0.wo_b[0].shape == (128, 16) and l0.wo_b[1].shape == (16, 128)
    assert l0.w1 is not None and l0.w1[0].shape == (128, 16) and l0.w1[1].shape == (16, 64)

    # Default scale=1.0 when lora_alpha is omitted, plus adapter.safetensors fallback.
    default_scale_dir = _write_peft_dir(
        tmp_path / "default_scale",
        rank=16,
        lora_alpha=None,
        layers=(1,),
        filename="adapter.safetensors",
    )
    b_def = lora_mod.load_lora_bundle(default_scale_dir)
    assert b_def.lora_scale == pytest.approx(1.0)
    assert b_def.lora_alpha == pytest.approx(16.0)

    # Flat safetensors convention ([in, r] / [r, out], short target names, 3D wo_a).
    flat_dir = tmp_path / "flat"
    flat_dir.mkdir()
    save_file(
        {
            "layers.1.wq_a.lora_a": torch.randn((128, 16), dtype=torch.bfloat16),
            "layers.1.wq_a.lora_b": torch.randn((16, 64), dtype=torch.bfloat16),
            "layers.1.o_proj.lora_a": torch.randn((128, 16), dtype=torch.bfloat16),
            "layers.1.o_proj.lora_b": torch.randn((16, 128), dtype=torch.bfloat16),
            "layers.1.wo_a.lora_a": torch.randn((4, 64, 16), dtype=torch.bfloat16),
            "layers.1.wo_a.lora_b": torch.randn((4, 16, 32), dtype=torch.bfloat16),
            "layers.1.shexp_w2.lora_a": torch.randn((64, 16), dtype=torch.bfloat16),
            "layers.1.shexp_w2.lora_b": torch.randn((16, 128), dtype=torch.bfloat16),
        },
        str(flat_dir / "adapter.safetensors"),
    )
    (flat_dir / "adapter_config.json").write_text(
        json.dumps({"r": 16, "lora_alpha": 8.0})
    )
    b_flat = lora_mod.load_lora_bundle(flat_dir)
    assert b_flat.lora_scale == pytest.approx(0.5)
    assert set(b_flat.layers[1].target_names()) == {"wq_a", "wo_a", "wo_b", "w2"}

    # CLI validator runs without a GPU.
    lora_mod.main([str(peft_dir), "--num-layers", "8", "--hidden-size", "128"])
    out = capsys.readouterr().out
    assert "rank = 16" in out and "layers = 2 [0, 3]" in out


def test_fail_closed_validation_errors(tmp_path):
    # Unsupported target module key.
    bad_key_dir = tmp_path / "bad_key"
    bad_key_dir.mkdir()
    save_file(
        {
            "model.layers.0.mlp.experts.0.gate_proj.lora_A.weight": torch.zeros((16, 128)),
            "model.layers.0.mlp.experts.0.gate_proj.lora_B.weight": torch.zeros((64, 16)),
        },
        str(bad_key_dir / "adapter_model.safetensors"),
    )
    (bad_key_dir / "adapter_config.json").write_text(json.dumps({"r": 16}))
    with pytest.raises(ValueError, match="unsupported LoRA target"):
        lora_mod.load_lora_bundle(bad_key_dir)

    # Incomplete A/B pair.
    missing_b_dir = tmp_path / "missing_b"
    missing_b_dir.mkdir()
    save_file(
        {"model.layers.0.self_attn.q_a_proj.lora_A.weight": torch.zeros((16, 128))},
        str(missing_b_dir / "adapter_model.safetensors"),
    )
    (missing_b_dir / "adapter_config.json").write_text(json.dumps({"r": 16}))
    with pytest.raises(ValueError, match="incomplete LoRA pair"):
        lora_mod.load_lora_bundle(missing_b_dir)

    # Non-finite tensor value.
    nan_dir = tmp_path / "nan"
    nan_dir.mkdir()
    a = torch.zeros((16, 128))
    a[0, 0] = float("nan")
    save_file(
        {
            "model.layers.0.self_attn.q_a_proj.lora_A.weight": a,
            "model.layers.0.self_attn.q_a_proj.lora_B.weight": torch.zeros((64, 16)),
        },
        str(nan_dir / "adapter_model.safetensors"),
    )
    (nan_dir / "adapter_config.json").write_text(json.dumps({"r": 16}))
    with pytest.raises(ValueError, match="non-finite"):
        lora_mod.load_lora_bundle(nan_dir)

    # SHA-256 mismatch.
    sha_dir = _write_peft_dir(tmp_path / "sha", layers=(0,), with_sha256=True)
    cfg_p = sha_dir / "adapter_config.json"
    cfg = json.loads(cfg_p.read_text())
    cfg["adapter_sha256"] = "0" * 64
    cfg_p.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="SHA-256"):
        lora_mod.load_lora_bundle(sha_dir)

    # Layer out of range.
    oob_dir = _write_peft_dir(tmp_path / "oob", layers=(5,))
    with pytest.raises(ValueError, match="out of range"):
        lora_mod.load_lora_bundle(oob_dir, num_layers=4)


@pytest.mark.parametrize("tp_size", [1, 2, 3, 4])
def test_tp_sharding_pp_slicing_rank_padding_and_checkpoint_release(tmp_path, tp_size):
    # Use r=8 (non-16 multiple) to verify automatic zero-padding to r=16 for MMA.
    adapter_dir = _write_peft_dir(
        tmp_path / f"tp{tp_size}",
        rank=8,
        lora_alpha=16.0,
        hidden=128,
        q_rank=64,
        kv_rank=32,
        n_heads=16,
        head_dim=32,
        n_groups=8,
        o_lora_rank=32,
        inter=192,
        layers=(0, 2),
    )
    bundle = lora_mod.load_lora_bundle(adapter_dir, expected_hidden_size=128, num_layers=4)
    padded_groups = (8 + tp_size - 1) // tp_size
    for tp_rank in range(tp_size):
        local_groups = max(0, min(8 - tp_rank * padded_groups, padded_groups))
        model = SimpleNamespace(
            start_layer=0,
            end_layer=4,
            layers=[
                _make_dummy_layer(
                    hidden=128,
                    q_rank=64,
                    kv_rank=32,
                    n_groups=8,
                    heads_per_group=2,
                    head_dim=32,
                    o_lora_rank=32,
                    inter=192,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    padded_groups=padded_groups,
                    local_groups=local_groups,
                    dense_mlp=(i == 0),
                )
                for i in range(4)
            ],
        )
        rt = lora_mod.LoRARuntime(
            lora_mod.LoRAConfig(str(adapter_dir), "ds41-lora"),
            bundle,
            max_tokens=64,
        )
        msg = rt.bind_to_model(model, tp_rank=tp_rank, tp_size=tp_size)
        assert "spark_ds41 lora bound" in msg
        # CPU checkpoint tensors are released after GPU/device sharding.
        assert rt.bundle.layers == {}
        assert set(rt.sharded_layers) == {0, 2}
        # Layer 0 binds dense MLP, layer 2 binds shared_experts.
        assert model.layers[0].ffn._dsv41_lora_active is True
        assert model.layers[2].ffn.shared_experts._dsv41_lora_active is True
        assert model.layers[1].attn._dsv41_lora_active is False

        sh = rt.sharded_layers[0]
        # Stacked wqakv: 8 + 8 = 16 (already multiple of 16).
        assert sh.wqakv is not None and sh.wqakv[0].shape == (128, 16)
        # Single-target wq_b padded from rank 8 -> 16.
        if local_groups > 0:
            assert sh.wq_b is not None and sh.wq_b[0].shape == (64, 16)
            assert sh.wq_b[1].shape == (16, local_groups * 2 * 32)
            assert sh.wo_a is not None and sh.wo_a[0].shape == (local_groups, 64, 16)
            assert sh.wo_b is not None and sh.wo_b[0].shape == (local_groups * 32, 16)
        else:
            assert sh.wq_b is None and sh.wo_a is None and sh.wo_b is None

        # Verify TP reconstruction for wq_b matches scaled unsharded B.
        if tp_size == 1:
            expected_b = (bundle.layers[0].wq_b[1] * 2.0).to(torch.bfloat16)
            assert torch.equal(sh.wq_b[1][:8], expected_b)
            assert torch.all(sh.wq_b[1][8:] == 0)

    # PP=2 unadapted stage [2, 4) when only layer 0 is adapted: zero overhead.
    l0_dir = _write_peft_dir(tmp_path / "pp_l0", layers=(0,))
    b_l0 = lora_mod.load_lora_bundle(l0_dir)
    rt_stage1 = lora_mod.LoRARuntime(
        lora_mod.LoRAConfig(str(l0_dir), "ds41-lora"), b_l0, max_tokens=64
    )
    assert not rt_stage1.has_local_layers(2, 4)
    stage1_model = SimpleNamespace(
        start_layer=2,
        end_layer=4,
        layers=[None, None, _make_dummy_layer(), _make_dummy_layer()],
    )
    assert rt_stage1.bind_to_model(stage1_model, tp_rank=0, tp_size=1) == ""
    assert rt_stage1.sharded_layers == {}
    assert rt_stage1.reserve_profile_scratch(64) == 0


def test_lora_bf16_mxfp8_math_0ulp_isolation_and_nan_firewall():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator().manual_seed(7)
    m, k, r, n = 20, 128, 16, 64
    x = torch.randn((m, k), generator=gen, dtype=torch.bfloat16).to(device)
    a = (torch.randn((k, r), generator=gen, dtype=torch.bfloat16) * 0.1).to(device)
    b = (torch.randn((r, n), generator=gen, dtype=torch.bfloat16) * 0.1).to(device)
    base_out = torch.randn((m, n), generator=gen, dtype=torch.bfloat16).to(device)

    # Inject NaN into unmarked row inside the same 16-row tile as marked rows.
    x_corrupt = x.clone()
    x_corrupt[1] = float("nan")
    lora_rows = torch.zeros(m, dtype=torch.int32, device=device)
    lora_rows[0] = 1
    lora_rows[3] = 1
    lora_rows[17] = 1

    out = base_out.clone()
    tilelang_lora.lora_bf16_add_inplace(x_corrupt, a, b, lora_rows, out)

    # Unmarked rows (including row 1) are 0-ULP bit-identical to base_out.
    unmarked = lora_rows == 0
    assert torch.equal(out[unmarked].view(torch.uint16), base_out[unmarked].view(torch.uint16))

    # Marked rows are finite and match exact FP32 reference closely.
    marked = lora_rows != 0
    assert torch.isfinite(out[marked]).all()
    ref_delta = ((x[marked].float() @ a.float()).to(torch.bfloat16).float() @ b.float())
    ref = (base_out[marked].float() + ref_delta).to(torch.bfloat16)
    torch.testing.assert_close(out[marked].float(), ref.float(), atol=5e-2, rtol=5e-2)

    # Single-row M=1 batch invariance vs M=20 mixed batch on row 0 (0-ULP!).
    out_m1 = base_out[:1].clone()
    tilelang_lora.lora_bf16_add_inplace(
        x[:1], a, b, torch.ones(1, dtype=torch.int32, device=device), out_m1
    )
    assert torch.equal(out_m1[0].view(torch.uint16), out[0].view(torch.uint16))

    # MXFP8 path matches CPU decoded reference and preserves unmarked rows 0-ULP.
    xq_u8 = torch.randint(0, 120, (m, k), generator=gen, dtype=torch.uint8).to(device)
    xs_u8 = torch.full((m, k // 32), 125, dtype=torch.uint8, device=device)
    xq_u8[1] = 0x7F  # E4M3 NaN in unmarked row inside tile 0
    out_mx = base_out.clone()
    tilelang_lora.lora_mxfp8_add_inplace(xq_u8, xs_u8, m, a, b, lora_rows, out_mx)
    assert torch.equal(
        out_mx[unmarked].view(torch.uint16), base_out[unmarked].view(torch.uint16)
    )
    assert torch.isfinite(out_mx[marked]).all()
    dec = tilelang_lora._cpu_decode_mxfp8_to_bf16(xq_u8.cpu(), xs_u8.cpu()).to(device)
    out_bf16_ref = base_out.clone()
    tilelang_lora.lora_bf16_add_inplace(dec, a, b, lora_rows, out_bf16_ref)
    assert torch.equal(out_mx.view(torch.uint16), out_bf16_ref.view(torch.uint16))


@pytest.mark.parametrize("m", [1, 5])
def test_non_packed_column_sliced_and_m1_strided_views(m: int):
    """Bug #4 regression: packed-ABI helpers handle M==1 and column-sliced views."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    k, r, n_q, n_kv = 128, 16, 64, 32
    x_wide = torch.randn((m, k + 32), dtype=torch.bfloat16, device=device)
    x_view = x_wide[:, :k]  # stride(0) == k + 32 != k (even when m == 1!)
    a = torch.randn((k, r), dtype=torch.bfloat16, device=device) * 0.1
    b = torch.randn((r, n_q), dtype=torch.bfloat16, device=device) * 0.1
    qr_kv = torch.randn((m, n_q + n_kv), dtype=torch.bfloat16, device=device)
    qr_kv_before = qr_kv.clone()
    rows = torch.zeros(m, dtype=torch.int32, device=device)
    rows[0] = 1

    # Packed-ABI helpers produce canonical strides for M == 1 without copy.
    packed_x = tilelang_lora._pack_2d_in(x_view)
    assert packed_x.stride() == (k, 1)
    if m == 1:
        assert packed_x.data_ptr() == x_view.data_ptr()

    out_slice = qr_kv[:, :n_q]
    tilelang_lora.lora_bf16_add_inplace(x_view, a, b, rows, out_slice)

    # KV half untouched; unmarked rows untouched; row 0 matches contiguous call 0-ULP.
    assert torch.equal(
        qr_kv[:, n_q:].view(torch.uint16), qr_kv_before[:, n_q:].view(torch.uint16)
    )
    if m > 1:
        assert torch.equal(
            qr_kv[1:].view(torch.uint16), qr_kv_before[1:].view(torch.uint16)
        )
    contig_ref = qr_kv_before[:, :n_q].contiguous()
    tilelang_lora.lora_bf16_add_inplace(x_view.contiguous(), a, b, rows, contig_ref)
    assert torch.equal(
        qr_kv[:, :n_q].view(torch.uint16), contig_ref.view(torch.uint16)
    )


def test_part_buffer_never_aliases_preallocated_workspace(monkeypatch):
    """Bug #5 regression: _acquire_part_buffer uses disjoint _LORA_PART_BUFFERS."""
    shared_arena = torch.empty((1 << 20,), dtype=torch.uint8)
    workspace_called = {"count": 0}

    def _forbid_workspace():
        workspace_called["count"] += 1
        return shared_arena

    import vllm.v1.worker.workspace as ws_mod

    monkeypatch.setattr(ws_mod, "current_preallocated_workspace", _forbid_workspace)
    part = tilelang_lora._acquire_part_buffer(4, 2, 16, torch.device("cpu"))
    assert workspace_called["count"] == 0
    assert part.shape == (4, 2, 16)
    assert part.data_ptr() != shared_arena.data_ptr()


def test_wo_mxfp8_and_bf16_lora_composition(monkeypatch):
    """Verify TileLangWOProjection composes both MXFP8 (wo_b only) and BF16 (wo_a+wo_b)."""
    groups, grp_in, o_rank, hidden = 2, 128, 32, 64
    cols = groups * o_rank

    wo_a = SimpleNamespace(
        weight=torch.zeros((cols, grp_in), dtype=torch.float8_e4m3fn),
        weight_scale_inv=torch.full((cols // 32, grp_in // 32), 127, dtype=torch.uint8),
        o_lora_rank=o_rank,
    )
    wo_b = SimpleNamespace(
        weight=torch.zeros((hidden, cols), dtype=torch.float8_e4m3fn),
        weight_scale_inv=torch.full((hidden // 32, cols // 32), 127, dtype=torch.uint8),
    )

    # Default MXFP8 WO-A supports wo_b-only LoRA directly and rejects wo_a LoRA fail-closed.
    proj_mx = tilelang_wo.TileLangWOProjection(wo_a, wo_b, groups=groups, use_mxfp8=True)
    assert proj_mx._enable_bf16_wo_a is False
    assert isinstance(proj_mx.a, tilelang_wo._GroupedMXFP8)

    # enable_bf16_wo_a=True keeps unpacked WO-A weights for BF16 split-K reduction.
    proj_bf16 = tilelang_wo.TileLangWOProjection(
        wo_a, wo_b, groups=groups, use_mxfp8=True, enable_bf16_wo_a=True
    )
    assert proj_bf16._enable_bf16_wo_a is True
    assert proj_bf16.a.tilelang_weight_packed is False
    assert isinstance(proj_bf16.a, tilelang_wo._GroupedMXFP8)

    # Mock low-level scratch and GEMMs to test project_with_lora dispatch on CPU.
    arena = torch.zeros((1 << 16,), dtype=torch.uint8)
    monkeypatch.setattr(tilelang_wo, "current_preallocated_workspace", lambda: arena)
    monkeypatch.setattr(
        tilelang_wo,
        "_block32_gemm",
        lambda b_w, xq, sf, out, rows: out[:rows].fill_(1.0),
    )
    proj_mx.b.tilelang_decode_rows = 16
    proj_bf16.b.tilelang_decode_rows = 16

    def _fake_mxfp8_a(x, xq, sf, partials=None):
        xq.view(torch.uint8).fill_(0x38)  # 1.0 in E4M3
        sf.fill_(127)

    proj_mx.a = SimpleNamespace(
        columns=cols,
        groups=groups,
        partial_specs=lambda rows: (),
        __call__=_fake_mxfp8_a,
    )
    # Call through callable object so proj_mx.a(...) invokes _fake_mxfp8_a.
    class _CallableA:
        def __init__(self, columns_, groups_):
            self.columns = columns_
            self.groups = groups_

        partial_specs = staticmethod(lambda rows: ())

        def __call__(self, x, xq, sf, partials=None):
            _fake_mxfp8_a(x, xq, sf, partials)

    proj_mx.a = _CallableA(cols, groups)

    rows = 4
    lora_rows = torch.tensor([1, 0, 1, 0], dtype=torch.int32)
    wo_b_pair = (
        torch.ones((cols, 16), dtype=torch.bfloat16) * 0.05,
        torch.ones((16, hidden), dtype=torch.bfloat16) * 0.05,
    )
    out = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    fake_mxfp8_in = SimpleNamespace(
        shape=(rows, groups, grp_in),
        values=torch.zeros((rows, groups, grp_in), dtype=torch.float8_e4m3fn),
        scales=torch.full((rows, groups, grp_in // 32), 127, dtype=torch.uint8),
        device=torch.device("cpu"),
    )
    proj_mx.project_with_lora(
        fake_mxfp8_in,
        out,
        SimpleNamespace(wo_a=None, wo_b=wo_b_pair),
        lora_rows,
    )
    # Unmarked rows stay at base GEMM value (1.0); marked rows receive positive LoRA delta.
    assert torch.all(out[1] == 1.0) and torch.all(out[3] == 1.0)
    assert torch.all(out[0] > 1.0) and torch.all(out[2] > 1.0)

    # Native (o_q, o_sf) tuple input emitted by _mqa_emits_mxfp8 works identically.
    out_tuple = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    proj_mx.project_with_lora(
        (fake_mxfp8_in.values, fake_mxfp8_in.scales),
        out_tuple,
        SimpleNamespace(wo_a=None, wo_b=wo_b_pair),
        lora_rows,
    )
    assert torch.equal(out_tuple, out)

    # Passing wo_a LoRA to a projection without enable_bf16_wo_a fails closed.
    wo_a_pair = (
        torch.ones((groups, grp_in, 16), dtype=torch.bfloat16) * 0.05,
        torch.ones((groups, 16, o_rank), dtype=torch.bfloat16) * 0.05,
    )
    with pytest.raises(RuntimeError, match="enable_bf16_wo_a"):
        proj_mx.project_with_lora(
            torch.zeros((rows, groups, grp_in), dtype=torch.bfloat16),
            out,
            SimpleNamespace(wo_a=wo_a_pair, wo_b=wo_b_pair),
            lora_rows,
        )

    # BF16 WO-A path exercises forward_bf16 + apply_grouped_wo_a_lora_inplace + cast_mxfp8 + wo_b LoRA.
    monkeypatch.setattr(
        proj_bf16.a,
        "forward_bf16",
        lambda x, z, partials=None: z.fill_(0.5),
    )
    monkeypatch.setattr(proj_bf16.a, "partial_specs", lambda r: ())
    monkeypatch.setattr(
        tilelang_wo,
        "cast_mxfp8",
        lambda z: SimpleNamespace(
            values=torch.zeros(z.shape, dtype=torch.float8_e4m3fn),
            scales=torch.full((z.shape[0], z.shape[1] // 32), 127, dtype=torch.uint8),
        ),
    )
    out_bf16 = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    o_bf16 = torch.ones((rows, groups, grp_in), dtype=torch.bfloat16)
    proj_bf16.project_with_lora(
        o_bf16,
        out_bf16,
        SimpleNamespace(wo_a=wo_a_pair, wo_b=wo_b_pair),
        lora_rows,
    )
    assert torch.all(out_bf16[1] == 1.0) and torch.all(out_bf16[3] == 1.0)
    assert torch.all(out_bf16[0] > 1.0) and torch.all(out_bf16[2] > 1.0)


def test_model_state_cudagraph_specialization_with_lora_and_steering():
    from spark_ds41.model.model_state import DeepseekV41ModelState

    def _make_state(has_steer: bool, has_lora: bool, has_lite: bool = False):
        st = DeepseekV41ModelState.__new__(DeepseekV41ModelState)
        st.steering = (
            SimpleNamespace(capture_enabled=None, step_active=False, rows=torch.zeros(8, dtype=torch.int32))
            if has_steer
            else None
        )
        st._steering_has_local_layers = has_steer
        st._steered_req_ids = {"s1"} if has_steer else set()
        st.lite_moe = (
            SimpleNamespace(capture_enabled=None, step_active=False, rows=torch.zeros(8, dtype=torch.int32))
            if has_lite
            else None
        )
        st._lite_moe_has_local_layers = has_lite
        st._lite_req_ids = {"t1"} if has_lite else set()
        st.lora_runtime = (
            SimpleNamespace(capture_enabled=None, step_active=False, rows=torch.zeros(8, dtype=torch.int32))
            if has_lora
            else None
        )
        st._lora_has_local_layers = has_lora
        st._lora_req_ids = {"l1"} if has_lora else set()
        st.single_request_prefill_cudagraph_tokens = 128
        st._ced_prompt_logprobs = set()
        st._ced_recovery_prompt_end = set()
        return st

    # Neither configured -> case [0].
    s0 = _make_state(False, False)
    assert s0.cudagraph_capture_cases == [0]
    assert s0.cudagraph_dispatch_case(SimpleNamespace(req_ids=["r0"])) == 0

    # LoRA only -> cases [0, 1].
    s_lora = _make_state(False, True)
    assert s_lora.cudagraph_capture_cases == [0, 1]
    assert s_lora.cudagraph_dispatch_case(SimpleNamespace(req_ids=["r0"])) == 0
    assert s_lora.cudagraph_dispatch_case(SimpleNamespace(req_ids=["r0", "l1"])) == 1
    assert not s_lora.can_use_single_request_prefill_graph(1, 128, ["l1"])
    assert s_lora.can_use_single_request_prefill_graph(1, 128, ["r0"])
    s_lora.cudagraph_capture_hook(0, 1, 1)
    assert s_lora.lora_runtime.capture_enabled is False
    s_lora.cudagraph_capture_hook(1, 1, 1)
    assert s_lora.lora_runtime.capture_enabled is True
    s_lora.reset_cudagraph_capture_hook()
    assert s_lora.lora_runtime.capture_enabled is None

    # Both steering and LoRA -> cases [0, 1, 2, 3].
    s_both = _make_state(True, True)
    assert s_both.cudagraph_capture_cases == [0, 1, 2, 3]
    assert s_both.cudagraph_dispatch_case(SimpleNamespace(req_ids=["r0"])) == 0
    assert s_both.cudagraph_dispatch_case(SimpleNamespace(req_ids=["s1"])) == 1
    assert s_both.cudagraph_dispatch_case(SimpleNamespace(req_ids=["l1"])) == 2
    assert s_both.cudagraph_dispatch_case(SimpleNamespace(req_ids=["s1", "l1"])) == 3
    for cid, (exp_s, exp_l) in enumerate(
        [(False, False), (True, False), (False, True), (True, True)]
    ):
        s_both.cudagraph_capture_hook(cid, 1, 1)
        assert s_both.steering.capture_enabled is exp_s
        assert s_both.lora_runtime.capture_enabled is exp_l
    s_both.reset_cudagraph_capture_hook()
    assert s_both.steering.capture_enabled is None
    assert s_both.lora_runtime.capture_enabled is None

    # Both lite and LoRA (ultra) -> cases [0, 1, 2, 3]: lite-only (1) disables LoRA,
    # ultra-only (2) disables lite MoE pruning, and mixed (3) enables both row-masked.
    s_lite_ultra = _make_state(False, True, has_lite=True)
    assert s_lite_ultra.cudagraph_capture_cases == [0, 1, 2, 3]
    assert s_lite_ultra.cudagraph_dispatch_case(SimpleNamespace(req_ids=["r0"])) == 0
    assert s_lite_ultra.cudagraph_dispatch_case(SimpleNamespace(req_ids=["t1"])) == 1
    assert s_lite_ultra.cudagraph_dispatch_case(SimpleNamespace(req_ids=["l1"])) == 2
    assert s_lite_ultra.cudagraph_dispatch_case(SimpleNamespace(req_ids=["t1", "l1"])) == 3
    for cid, (exp_t, exp_l) in enumerate(
        [(False, False), (True, False), (False, True), (True, True)]
    ):
        s_lite_ultra.cudagraph_capture_hook(cid, 1, 1)
        assert s_lite_ultra.lite_moe.capture_enabled is exp_t
        assert s_lite_ultra.lora_runtime.capture_enabled is exp_l
    s_lite_ultra.reset_cudagraph_capture_hook()
    assert s_lite_ultra.lite_moe.capture_enabled is None
    assert s_lite_ultra.lora_runtime.capture_enabled is None

    # Steps without a copied draft: one more case, only at the row counts it is captured for.
    import numpy as np
    from spark_ds41.tilelang.sparse_mla import SparseMlaV41Plan

    def _step(*rows, req_ids=None, prefilling=False, num_tokens=None):
        scheduled = np.array(rows, dtype=np.int32)
        return SimpleNamespace(
            req_ids=req_ids or [f"r{i}" for i in range(len(rows))],
            num_scheduled_tokens=scheduled,
            num_tokens=int(scheduled.sum()) if num_tokens is None else num_tokens,
            is_prefilling_np=np.full(len(rows), prefilling),
            decode_graph_eligible=not prefilling,
        )

    for has_lite, has_lora, cases in ((False, False, [0, 4]), (True, True, [0, 1, 2, 3, 4])):
        drafted = _make_state(False, has_lora, has_lite=has_lite)
        drafted._drafted_rows, drafted._drafted_query_len, drafted._drafted_captured = (12,), 6, {}
        assert drafted.cudagraph_capture_cases == cases
        assert drafted.filter_secondary_cudagraph_sizes([1, 6, 11, 12, 13, 24], 4) == [12]
        assert drafted.filter_secondary_cudagraph_sizes([1, 6], 4) == []
        assert drafted.cudagraph_dispatch_case(_step(6, 6)) == 0  # not captured
        drafted.cudagraph_capture_hook(4, 8, 12)
        assert SparseMlaV41Plan.drafted_step
        if has_lite:
            assert drafted.lite_moe.capture_enabled is False
            assert drafted.lora_runtime.capture_enabled is False
        drafted.cudagraph_capture_hook(0, 8, 12)
        assert not SparseMlaV41Plan.drafted_step
        drafted.cudagraph_capture_hook(4, 8, 12)
        drafted.reset_cudagraph_capture_hook()
        assert not SparseMlaV41Plan.drafted_step
        assert drafted.cudagraph_dispatch_case(_step(6, 6)) == 4
        assert drafted.cudagraph_dispatch_case(_step(4, 4, 4)) == 4
        for step in (
            _step(12),  # a copied draft
            _step(1, 11),  # one of two requests copies
            _step(6),  # another size
            _step(6, 6, 6),
            _step(6, 6, 6, num_tokens=12),  # the likeliest drafts only: more of the rows are live
            _step(6, 6, prefilling=True),
            _step(*[1] * 12),  # more requests than the graph holds
        ):
            assert drafted.cudagraph_dispatch_case(step) == 0
        if has_lite:
            assert drafted.cudagraph_dispatch_case(_step(6, 6, req_ids=["r0", "t1"])) == 1

    # One Spark: stock graphs and one set for every secondary batch, with both kinds.
    s_lite_ultra._one_secondary_graph = True
    assert s_lite_ultra.cudagraph_capture_cases == [0, 3]
    for req_ids, case in ((["r0"], 0), (["t1"], 3), (["l1"], 3), (["t1", "l1"], 3)):
        assert (
            s_lite_ultra.cudagraph_dispatch_case(SimpleNamespace(req_ids=req_ids)) == case
        )
    s_lite_ultra.cudagraph_capture_hook(3, 1, 1)
    assert s_lite_ultra.lite_moe.capture_enabled is True
    assert s_lite_ultra.lora_runtime.capture_enabled is True


def test_lora_non_ced_prefill_disables_partial_sp_embedding(monkeypatch):
    """Non-CED LoRA prefills (e.g. ``prompt_logprobs=1`` where ``ced_indices`` is
    ``None``) run ``sp=None`` across all layers, so ``will_use_sp_prefill`` must
    return ``False`` and ``_sync_pre_embed_sp_gates`` must refresh ``step_active``
    and ``_step_ced_has_indices`` before ``vl_model.embed_input_ids`` runs."""
    import spark_ds41.model.model as ds_model
    from spark_ds41.model.model_state import DeepseekV41ModelState

    monkeypatch.setattr(ds_model, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    fake_inner = SimpleNamespace(
        prefill_sp_min_rows=409,
        start_layer=0,
        ced_decoder_start=20,
        _step_ced_has_indices=None,
        lora_runtime=SimpleNamespace(step_active=False, first_adapted_layer=30),
    )

    # Stock / weightless / lite (>= 409 rows): SP allowed with or without CED.
    assert ds_model.DeepseekV4Model.will_use_sp_prefill(fake_inner, 408) is False
    assert ds_model.DeepseekV4Model.will_use_sp_prefill(fake_inner, 512) is True
    fake_inner._step_ced_has_indices = False
    assert ds_model.DeepseekV4Model.will_use_sp_prefill(fake_inner, 512) is True

    # Active late-layer LoRA (L30-37): SP allowed ONLY when CED compacts at L20<=30.
    fake_inner.lora_runtime.step_active = True
    fake_inner._step_ced_has_indices = False
    assert ds_model.DeepseekV4Model.will_use_sp_prefill(fake_inner, 512) is False
    fake_inner._step_ced_has_indices = None
    assert ds_model.DeepseekV4Model.will_use_sp_prefill(fake_inner, 512) is False
    fake_inner._step_ced_has_indices = True
    assert ds_model.DeepseekV4Model.will_use_sp_prefill(fake_inner, 512) is True

    # Early-layer LoRA (< ced_decoder_start) never enters SP.
    fake_inner.lora_runtime.first_adapted_layer = 10
    assert ds_model.DeepseekV4Model.will_use_sp_prefill(fake_inner, 512) is False
    fake_inner.lora_runtime.first_adapted_layer = 30

    # Verify _sync_pre_embed_sp_gates updates lora_runtime.step_active and
    # _step_ced_has_indices before prepare_inputs runs (including clearing stale
    # step_active=True after a preceding LoRA decode step).
    staged_indices = {"val": None}
    fake_state = SimpleNamespace(
        ced_state=SimpleNamespace(get_indices=lambda: staged_indices["val"]),
        _ced_batch=None,
        _stage_ced=lambda batch: None,
        get_ced_indices=lambda: staged_indices["val"],
        lora_runtime=fake_inner.lora_runtime,
        _lora_req_ids={"ultra-req"},
        model=SimpleNamespace(language_model=SimpleNamespace(model=fake_inner)),
    )

    # 1. Ultra prompt_logprobs=1 batch (ced_indices is None) -> SP disabled.
    batch_ultra_plp = SimpleNamespace(num_reqs=1, req_ids=["ultra-req"])
    DeepseekV41ModelState._sync_pre_embed_sp_gates(fake_state, batch_ultra_plp)
    assert fake_inner.lora_runtime.step_active is True
    assert fake_inner._step_ced_has_indices is False
    assert ds_model.DeepseekV4Model.will_use_sp_prefill(fake_inner, 512) is False

    # 2. Subsequent stock prefill batch -> clears stale step_active, re-enables SP.
    batch_stock = SimpleNamespace(num_reqs=1, req_ids=["stock-req"])
    DeepseekV41ModelState._sync_pre_embed_sp_gates(fake_state, batch_stock)
    assert fake_inner.lora_runtime.step_active is False
    assert ds_model.DeepseekV4Model.will_use_sp_prefill(fake_inner, 512) is True

    # 3. Normal ultra prefill with CED indices -> SP enabled across L0..19.
    staged_indices["val"] = torch.tensor([511], dtype=torch.int64)
    batch_ultra_ced = SimpleNamespace(num_reqs=1, req_ids=["ultra-req"])
    DeepseekV41ModelState._sync_pre_embed_sp_gates(fake_state, batch_ultra_ced)
    assert fake_inner.lora_runtime.step_active is True
    assert fake_inner._step_ced_has_indices is True
    assert ds_model.DeepseekV4Model.will_use_sp_prefill(fake_inner, 512) is True
