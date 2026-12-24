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

    class _NoPool:
        @staticmethod
        def get_active_pool():
            return None

    class _NoWorker:
        @staticmethod
        def get_active_worker():
            return None

    def _make_state(has_steer: bool, has_lora: bool, has_lite: bool = False):
        st = DeepseekV41ModelState.__new__(DeepseekV41ModelState)
        st._sparse_kv_pool_cls = _NoPool
        st._nvme_worker_cls = _NoWorker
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


def test_lora_non_ced_prefill_disables_partial_sp_embedding(monkeypatch):
    """Legacy / non-SP LoRA prefills without CED (e.g. ``prompt_logprobs=1`` on
    adapters with MLP/wo_a targets where ``ced_indices`` is ``None``) run
    ``sp=None`` across all layers, so ``will_use_sp_prefill`` must return
    ``False`` and ``_sync_pre_embed_sp_gates`` must refresh ``step_active``
    and ``_step_ced_has_indices`` before ``vl_model.embed_input_ids`` runs."""
    import spark_ds41.model.model as ds_model
    from spark_ds41.model.model_state import DeepseekV41ModelState

    monkeypatch.setattr(
        ds_model,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True),
    )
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


def _write_subset_peft_dir(
    root: Path,
    *,
    layers: tuple[int, ...],
    targets: tuple[str, ...],
    rank: int = 8,
    lora_alpha: float = 16.0,
    hidden: int = 128,
    q_rank: int = 64,
    kv_rank: int = 32,
    n_heads: int = 16,
    head_dim: int = 32,
    n_groups: int = 8,
    o_lora_rank: int = 32,
    inter: int = 64,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(17)
    tensors: dict[str, torch.Tensor] = {}

    def _add(pfx: str, mod: str, in_dim: int, out_dim: int) -> None:
        a = torch.randn((rank, in_dim), generator=gen, dtype=torch.float32) * 0.05
        b = torch.randn((out_dim, rank), generator=gen, dtype=torch.float32) * 0.05
        tensors[f"{pfx}{mod}.lora_A.weight"] = a
        tensors[f"{pfx}{mod}.lora_B.weight"] = b

    for lid in layers:
        pfx = f"base_model.model.model.layers.{lid}."
        if "wq_a" in targets:
            _add(pfx, "self_attn.q_a_proj", hidden, q_rank)
        if "wkv" in targets:
            _add(pfx, "self_attn.kv_a_proj_with_mqa", hidden, kv_rank)
        if "wq_b" in targets:
            _add(pfx, "self_attn.q_b_proj", q_rank, n_heads * head_dim)
        if "wo_a" in targets:
            heads_per_group = n_heads // n_groups
            for g in range(n_groups):
                _add(
                    pfx,
                    f"self_attn.o_a_proj.{g}",
                    heads_per_group * head_dim,
                    o_lora_rank,
                )
        if "wo_b" in targets:
            _add(pfx, "self_attn.o_b_proj", n_groups * o_lora_rank, hidden)
        mlp_pfx = "mlp" if lid == 0 else "mlp.shared_experts"
        if "w1" in targets:
            _add(pfx, f"{mlp_pfx}.gate_proj", hidden, inter)
        if "w3" in targets:
            _add(pfx, f"{mlp_pfx}.up_proj", hidden, inter)
        if "w2" in targets:
            _add(pfx, f"{mlp_pfx}.down_proj", inter, hidden)

    save_file(tensors, str(root / "adapter_model.safetensors"))
    (root / "adapter_config.json").write_text(
        json.dumps({"r": rank, "lora_alpha": lora_alpha, "fan_in_fan_out": False})
    )
    return root


def test_attention_only_lora_allows_sp_prefill_and_non_sp_targets_fail_closed(
    tmp_path: Path, monkeypatch
):
    """Attention-only LoRAs without wo_a/MLP (wq_a, wkv, wq_b, wo_b) keep SP
    prefill enabled across all adapted layers (both CED and non-CED); every
    unsupported target (wo_a, w1, w2, w3) and empty layers fail closed."""
    import spark_ds41.model.model as ds_model

    monkeypatch.setattr(
        ds_model, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True)
    )
    monkeypatch.setattr(ds_model, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    # Empty LayerLoRA fails closed.
    assert not lora_mod.LayerLoRA().supports_sp_prefill()

    # Attention-only adapter (Ben-style: wq_a, wkv, wq_b, wo_b across L0..3).
    attn_dir = _write_subset_peft_dir(
        tmp_path / "attn_only",
        layers=(0, 1, 2, 3),
        targets=("wq_a", "wkv", "wq_b", "wo_b"),
    )
    attn_bundle = lora_mod.load_lora_bundle(
        attn_dir, expected_hidden_size=128, num_layers=4
    )
    assert all(ll.supports_sp_prefill() for ll in attn_bundle.layers.values())
    rt_attn = lora_mod.LoRARuntime(
        lora_mod.LoRAConfig(str(attn_dir), "ds41-attn"), attn_bundle, max_tokens=512
    )
    assert rt_attn.first_adapted_layer == 0
    assert rt_attn.first_non_sp_layer is None
    rt_attn.step_active = True

    fake_inner = SimpleNamespace(
        prefill_sp_min_rows=409,
        start_layer=0,
        ced_decoder_start=20,
        _step_ced_has_indices=True,
        lora_runtime=rt_attn,
    )
    assert ds_model.DeepseekV4Model.will_use_sp_prefill(fake_inner, 512) is True
    # Also allowed for non-CED prefill (e.g. prompt_logprobs=1).
    fake_inner._step_ced_has_indices = False
    assert ds_model.DeepseekV4Model.will_use_sp_prefill(fake_inner, 512) is True
    fake_inner._step_ced_has_indices = None
    assert ds_model.DeepseekV4Model.will_use_sp_prefill(fake_inner, 512) is True

    # Every unsupported target (wo_a, w1, w2, w3) independently fails closed.
    for bad_target in ("wo_a", "w1", "w2", "w3"):
        bad_dir = _write_subset_peft_dir(
            tmp_path / f"bad_{bad_target}",
            layers=(0, 3),
            targets=("wq_a", "wq_b", "wo_b", bad_target),
        )
        bad_bundle = lora_mod.load_lora_bundle(
            bad_dir, expected_hidden_size=128, num_layers=4
        )
        assert not bad_bundle.layers[0].supports_sp_prefill(), bad_target
        rt_bad = lora_mod.LoRARuntime(
            lora_mod.LoRAConfig(str(bad_dir), f"ds41-{bad_target}"),
            bad_bundle,
            max_tokens=512,
        )
        assert rt_bad.first_non_sp_layer == 0, bad_target
        rt_bad.step_active = True
        fake_inner.lora_runtime = rt_bad
        fake_inner._step_ced_has_indices = True
        assert ds_model.DeepseekV4Model.will_use_sp_prefill(fake_inner, 512) is False

    # Late non-SP adapter (L30 with w2, plus L0 attention): SP allowed on L0..19
    # only when CED compacts at L20 <= 30; non-CED fails closed.
    late_dir = _write_subset_peft_dir(
        tmp_path / "late_w2",
        layers=(30,),
        targets=("wq_a", "wkv", "wq_b", "wo_b", "w2"),
    )
    late_raw = lora_mod.load_lora_bundle(
        late_dir, expected_hidden_size=128, num_layers=40
    )
    late_bundle = lora_mod.LoRAAdapterBundle(
        layers={0: attn_bundle.layers[0], 30: late_raw.layers[30]},
        lora_rank=8,
        lora_alpha=16.0,
        lora_scale=2.0,
        hidden_size=128,
        target_modules=("wq_a", "wkv", "wq_b", "wo_b", "w2"),
    )
    rt_late = lora_mod.LoRARuntime(
        lora_mod.LoRAConfig(str(late_dir), "ds41-late"), late_bundle, max_tokens=512
    )
    assert rt_late.first_adapted_layer == 0
    assert rt_late.first_non_sp_layer == 30
    rt_late.step_active = True
    fake_inner.lora_runtime = rt_late
    fake_inner._step_ced_has_indices = True
    assert ds_model.DeepseekV4Model.will_use_sp_prefill(fake_inner, 512) is True
    fake_inner._step_ced_has_indices = False
    assert ds_model.DeepseekV4Model.will_use_sp_prefill(fake_inner, 512) is False


def test_sharded_lora_sp_layout_validation_weight_sharing_and_tp5_zero_head(
    tmp_path: Path,
):
    """Exercise ShardedLayerLoRA.from_layer_modules via _sp_lora_layout, verify
    bind-time geometry validation, weight sharing, non-identity permutations,
    TP5 zero-head ranks, and kernel shape declarations."""
    adapter_dir = _write_subset_peft_dir(
        tmp_path / "sp_attn",
        layers=(0, 1),
        targets=("wq_a", "wkv", "wq_b", "wo_b"),
        q_rank=96,
    )
    bundle = lora_mod.load_lora_bundle(
        adapter_dir, expected_hidden_size=128, num_layers=2
    )
    raw0 = bundle.layers[0]

    def _fake_attn(
        *,
        tp_rank: int,
        tp_size: int,
        group_count: int,
        rank_groups: tuple[int, ...],
        full_heads: bool,
        perm: tuple[int, ...],
        padded_groups: int = 2,
    ):
        layout = lora_mod.SPLoRALayout(
            rank_groups=rank_groups,
            full_heads=full_heads,
            attn_perm=perm,
            padded_groups=padded_groups,
            total_heads=16,
            total_groups=8,
        )
        return SimpleNamespace(
            _attn_shard_rank=perm[tp_rank],
            n_local_groups=group_count,
            n_groups=tp_size * padded_groups,
            _padded_local_groups=padded_groups,
            _heads_per_group=2,
            n_local_heads=group_count * 2,
            head_dim=32,
            o_lora_rank=32,
            hidden_size=128,
            q_lora_rank=96,
            kv_lora_rank=32,
            _sp_lora_layout=lambda: layout,
        )

    # 1. Full-heads TP4 layer via from_layer_modules: wq_b_full shares A with wq_b_a,
    # wo_b_sp_shards shares B with wo_b (no wo_b_full), and up_only/bf16_down shapes declared.
    attn_full = _fake_attn(
        tp_rank=1,
        tp_size=4,
        group_count=2,
        rank_groups=(2, 2, 2, 2),
        full_heads=True,
        perm=(0, 1, 2, 3),
    )
    sh_full = lora_mod.ShardedLayerLoRA.from_layer_modules(
        raw0,
        scale=bundle.lora_scale,
        attn=attn_full,
        ffn=None,
        tp_rank=1,
        tp_size=4,
        device=torch.device("cpu"),
    )
    assert sh_full.wq_b is not None and sh_full.wq_b_full is not None
    assert sh_full.wq_b_a is sh_full.wq_b[0]
    assert sh_full.wq_b_full[0] is sh_full.wq_b_a  # zero-copy shared A
    assert sh_full.wq_b_full[1].shape == (16, 8 * 2 * 32)
    assert sh_full.wo_b_sp_shards is not None and len(sh_full.wo_b_sp_shards) == 4
    assert sh_full.wo_b_sp_shards[1] is sh_full.wo_b
    for peer in (0, 2, 3):
        assert sh_full.wo_b_sp_shards[peer][1] is sh_full.wo_b[1]  # shared B
    bf16_s, mxfp8_s, rs_w, down_s, up_s = set(), set(), set(), set(), set()
    sh_full.collect_kernel_shapes(bf16_s, mxfp8_s, rs_w, down_s, up_s)
    assert (96, 16, 8 * 2 * 32) in bf16_s
    assert (96, 16) in down_s
    assert (16, 2 * 2 * 32) in up_s
    assert (96, 16, 2 * 2 * 32) not in mxfp8_s  # no MXFP8 wq_b!
    assert (2 * 32, 16, 128) in mxfp8_s

    # 2. Non-identity permutation on TP4 sharded-head SP: peer A reconstruction respects perm.
    perm = (2, 0, 3, 1)
    attn_perm = _fake_attn(
        tp_rank=1,
        tp_size=4,
        group_count=2,
        rank_groups=(2, 2, 2, 2),
        full_heads=False,
        perm=perm,
    )
    sh_perm = lora_mod.ShardedLayerLoRA.from_layer_modules(
        raw0,
        scale=bundle.lora_scale,
        attn=attn_perm,
        ffn=None,
        tp_rank=1,
        tp_size=4,
        device=torch.device("cpu"),
    )
    assert sh_perm.wq_b_full is None
    assert sh_perm.wo_b_sp_shards is not None
    for peer, logical_slot in enumerate(perm):
        g0 = logical_slot * 2 * 32
        g1 = g0 + 2 * 32
        assert torch.equal(
            sh_perm.wo_b_sp_shards[peer][0][:, :8],
            raw0.wo_b[0][g0:g1].to(torch.bfloat16),
        )
        assert torch.equal(
            sh_perm.wo_b_sp_shards[peer][1][:8],
            (raw0.wo_b[1] * bundle.lora_scale).to(torch.bfloat16),
        )

    # 3. TP5 zero-head rank 4: (2, 2, 2, 2, 0) -> local wq_b/wo_b are None,
    # YET wq_b_a and peer wo_b_sp_shards[0..3] are populated for owned sequence rows!
    attn_tp5_r4 = _fake_attn(
        tp_rank=4,
        tp_size=5,
        group_count=0,
        rank_groups=(2, 2, 2, 2, 0),
        full_heads=False,
        perm=(0, 1, 2, 3, 4),
    )
    sh_tp5 = lora_mod.ShardedLayerLoRA.from_layer_modules(
        raw0,
        scale=bundle.lora_scale,
        attn=attn_tp5_r4,
        ffn=None,
        tp_rank=4,
        tp_size=5,
        device=torch.device("cpu"),
    )
    assert sh_tp5.wq_b is None and sh_tp5.wo_b is None
    assert not sh_tp5.has_local_wo_lora
    assert sh_tp5.has_sp_wo_b_lora
    assert sh_tp5.wq_b_a is not None and sh_tp5.wq_b_a.shape == (96, 16)
    assert sh_tp5.wo_b_sp_shards is not None and len(sh_tp5.wo_b_sp_shards) == 5
    assert sh_tp5.wo_b_sp_shards[4] is None
    assert all(sh_tp5.wo_b_sp_shards[p] is not None for p in range(4))
    assert all(
        sh_tp5.wo_b_sp_shards[p][1] is sh_tp5.wo_b_sp_shards[0][1] for p in range(1, 4)
    )
    b5, m5, _, d5, u5 = set(), set(), set(), set(), set()
    sh_tp5.collect_kernel_shapes(b5, m5, None, d5, u5)
    assert (96, 16) in d5  # 0-head rank still declares wq_b down-proj!
    assert (2 * 32, 16, 128) in m5  # 0-head rank declares peer wo_b shards!

    # 4. enable_sp_weights=False skips SP materialization (e.g. layers >= first_non_sp_layer).
    sh_no_sp = lora_mod.ShardedLayerLoRA.from_layer_modules(
        raw0,
        scale=bundle.lora_scale,
        attn=attn_full,
        ffn=None,
        tp_rank=1,
        tp_size=4,
        device=torch.device("cpu"),
        enable_sp_weights=False,
    )
    assert sh_no_sp.wq_b_full is None
    assert sh_no_sp.wq_b_a is None
    assert sh_no_sp.wo_b_sp_shards is None

    # 5. Bind-time geometry validation rejects incompatible adapters / layouts.
    # Mismatched 9-group padded wq_b on an 8-group TP4 full-head model:
    bad_9g_dir = _write_subset_peft_dir(
        tmp_path / "bad_9g",
        layers=(0,),
        targets=("wq_b", "wo_b"),
        q_rank=96,
        n_heads=18,
        n_groups=9,
    )
    bad_9g = lora_mod.load_lora_bundle(
        bad_9g_dir, expected_hidden_size=128, num_layers=1
    ).layers[0]
    with pytest.raises(ValueError, match="full-head output dim"):
        lora_mod.ShardedLayerLoRA.from_layer_modules(
            bad_9g,
            scale=2.0,
            attn=attn_full,
            ffn=None,
            tp_rank=1,
            tp_size=4,
            device=torch.device("cpu"),
        )
    # Non-bijective permutation rejected:
    with pytest.raises(ValueError, match="bijection"):
        lora_mod.ShardedLayerLoRA(
            raw0,
            scale=2.0,
            tp_rank=0,
            tp_size=4,
            group_start=0,
            group_count=2,
            heads_per_group=2,
            head_dim=32,
            o_lora_rank=32,
            shexp_local_inter=None,
            device=torch.device("cpu"),
            sp_wo_rank_groups=(2, 2, 2, 2),
            sp_attn_perm=(0, 0, 2, 3),
            padded_groups=2,
        )


def test_sp_full_heads_wo_b_lora_matches_non_sp_bit_exact_on_sm12x(monkeypatch):
    """Real SM12x TileLang test: full-head SP WO-B with LoRA (normal AND deferred
    ab_ffn_split Half-A/Half-B) must match non-SP rank-sharded WO-A/WO-B + LoRA
    summed in rank order to 0 ULP across all 4 TP ranks, including pad rows,
    real == 0, and adversarial BF16 rounding boundaries."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("DeepSeek-V4.1 TileLang WO kernels require SM12x")
    pytest.importorskip("tilelang")
    from torch import nn

    from spark_ds41.model import sp_prefill
    from spark_ds41.tilelang import collectives
    from spark_ds41.tilelang.gemm import (
        TILE_CONTIGUOUS_FP8,
        TILE_WEIGHT_N,
        pack_weight_tiles,
        unpack_weight_tiles,
    )

    world_size = 4
    groups_by_rank = (2, 2, 2, 2)
    rank_width = 1024
    head_dim = 512
    hidden = 5120
    local_cols = 2 * rank_width
    full_cols = world_size * local_cols
    gen = torch.Generator(device="cuda").manual_seed(7721)

    projections = []
    for _rank, groups in enumerate(groups_by_rank):
        cols = groups * rank_width
        wo_a = nn.Module()
        wo_a.weight = nn.Parameter(
            torch.randint(
                0,
                120,
                (cols, 8 * head_dim),
                generator=gen,
                device="cuda",
                dtype=torch.uint8,
            ).view(torch.float8_e4m3fn),
            requires_grad=False,
        )
        wo_a.weight_scale_inv = nn.Parameter(
            torch.randint(
                118,
                124,
                (cols // 32, 8 * head_dim // 32),
                generator=gen,
                device="cuda",
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        wo_b = nn.Module()
        wo_b.weight = nn.Parameter(
            torch.randint(
                0,
                120,
                (hidden, cols),
                generator=gen,
                device="cuda",
                dtype=torch.uint8,
            ).view(torch.float8_e4m3fn),
            requires_grad=False,
        )
        wo_b.weight_scale_inv = nn.Parameter(
            torch.randint(
                118,
                124,
                (hidden // 32, cols // 32),
                generator=gen,
                device="cuda",
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        proj = tilelang_wo.TileLangWOProjection(wo_a, wo_b, groups=groups)
        proj.enable_sp(groups_by_rank, full_heads=True)
        proj._needs_sp_full_b_shards = True
        proj.a.kernels = {
            b: c[0](*c[1], **c[2]) for b, c in proj.a._kernels()["kernels"].items()
        }
        r_call = proj.a._kernels()["reduce"]
        proj.a.reduce = r_call[0](*r_call[1], **r_call[2])
        p_calls = {
            c: call[0](*call[1], **call[2])
            for c, call in proj._sp_prefill_calls().items()
        }
        if (hidden, cols) in TILE_CONTIGUOUS_FP8 and not getattr(
            proj.b, "tilelang_weight_packed", False
        ):
            proj.b.tilelang_weight = pack_weight_tiles(proj.b.weight)
        proj.b.tilelang_prefill = p_calls[cols]
        proj.b.tilelang_decode_rows = 0
        projections.append(proj)

    full_calls = projections[0]._sp_full_head_calls()
    shards_call = projections[0]._sp_full_b_shards_call()
    assert full_calls is not None and shards_call is not None
    full_a_kernel = full_calls[0][0](*full_calls[0][1], **full_calls[0][2])
    full_a_small_kernel = full_calls[1][0](*full_calls[1][1], **full_calls[1][2])
    full_b_kernel = full_calls[2][0](*full_calls[2][1], **full_calls[2][2])
    full_b_shards_kernel = shards_call[0](*shards_call[1], **shards_call[2])

    full_a_w = torch.cat(
        [
            unpack_weight_tiles(p.a.tilelang_weight, *p.a.weight.shape)
            if getattr(p.a, "tilelang_weight_packed", False)
            else p.a.weight
            for p in projections
        ],
        dim=0,
    ).contiguous()
    full_a_sf = torch.cat(
        [p.a.tilelang_weight_sf for p in projections], dim=0
    ).contiguous()
    full_b_w_raw = torch.cat(
        [
            unpack_weight_tiles(p.b.tilelang_weight, *p.b.weight.shape)
            if getattr(p.b, "tilelang_weight_packed", False)
            else p.b.weight
            for p in projections
        ],
        dim=1,
    ).contiguous()
    full_b_w = (
        pack_weight_tiles(full_b_w_raw) if hidden % TILE_WEIGHT_N == 0 else full_b_w_raw
    )
    full_b_sf = torch.cat(
        [p.b.tilelang_weight_sf for p in projections], dim=1
    ).contiguous()
    for proj in projections:
        proj.sp_full_a_weight = full_a_w
        proj.sp_full_a_sf = full_a_sf
        proj.sp_full_a_kernel = full_a_kernel
        proj.sp_full_a_kernel_small = full_a_small_kernel
        proj.sp_full_b_weight = full_b_w
        proj.sp_full_b_sf = full_b_sf
        proj.sp_full_b_kernel = full_b_kernel
        proj.sp_full_b_shards_kernel = full_b_shards_kernel

    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    monkeypatch.setattr(tilelang_wo, "current_preallocated_workspace", lambda: ws)

    # Real rank-16 wo_b LoRA sharded across all 4 TP ranks.
    raw_a = torch.randn((full_cols, 16), generator=gen, device="cuda", dtype=torch.float32) * 0.15
    raw_b = torch.randn((16, hidden), generator=gen, device="cuda", dtype=torch.float32) * 0.15
    b_scaled = (raw_b * 2.0).to(torch.bfloat16).contiguous()
    wo_b_sp_shards = tuple(
        (raw_a[r * local_cols : (r + 1) * local_cols].to(torch.bfloat16).contiguous(), b_scaled)
        for r in range(world_size)
    )
    local_loras = [
        SimpleNamespace(wo_a=None, wo_b=wo_b_sp_shards[r]) for r in range(world_size)
    ]

    for tokens in (2, 17, 205, 1536 * 4 - 2):
        padded = sp_prefill.SPRows(tokens, world_size, 0).padded_rows
        local = padded // world_size
        o_full = (
            torch.randn((tokens, 64, head_dim), generator=gen, device="cuda") * 0.25
        ).bfloat16()
        lora_rows = torch.zeros(tokens, dtype=torch.int32, device="cuda")
        # Mixed batch: mark alternating & boundary rows (including ab_ffn_split boundary).
        lora_rows[0] = 1
        if tokens > 1:
            lora_rows[tokens - 1] = 1
        if tokens >= 17:
            lora_rows[3::4] = 1
        if local >= 1536:
            from spark_ds41.model.kernels import ab_ffn_split

            qh = ab_ffn_split(local)
            for r in range(world_size):
                base = r * local
                for off in (qh - 1, qh, qh + 1):
                    if base + off < tokens:
                        lora_rows[base + off] = 1

        # Reference: non-SP TP4 project_with_lora on each rank, summed in rank order.
        ref_blocks = []
        ref_stock_blocks = []
        for rank, proj in enumerate(projections):
            o_shard = o_full[:, rank * 16 : (rank + 1) * 16].contiguous()
            out_lora = torch.zeros((padded, hidden), dtype=torch.bfloat16, device="cuda")
            proj.project_with_lora(o_shard, out_lora[:tokens], local_loras[rank], lora_rows)
            ref_blocks.append(out_lora.view(world_size, local, hidden))

            out_stock = torch.zeros((padded, hidden), dtype=torch.bfloat16, device="cuda")
            proj(o_shard, out_stock[:tokens])
            ref_stock_blocks.append(out_stock.view(world_size, local, hidden))

        for rank, proj in enumerate(projections):
            sp = sp_prefill.SPRows(tokens, world_size, rank, unreduced=True)
            o_local = o_full[sp.start : sp.start + sp.real_rows].contiguous()
            local_lr = (
                lora_rows[sp.start : sp.start + sp.real_rows]
                if sp.real_rows > 0
                else None
            )
            expected_parts = torch.stack(
                [ref_blocks[peer][rank] for peer in range(world_size)], dim=0
            )
            expected_sum = collectives.RankOrderParts(expected_parts).sum()
            expected_stock = collectives.RankOrderParts(
                torch.stack(
                    [ref_stock_blocks[peer][rank] for peer in range(world_size)], dim=0
                )
            ).sum()

            # Immediate full-head SP with wo_b_sp_shards -> 0-ULP bit-exact to non-SP!
            actual = proj.project_sp_full_heads(
                o_local,
                sp,
                wo_b_sp_shards=wo_b_sp_shards if local_lr is not None else None,
                lora_rows=local_lr,
            )
            assert torch.equal(
                actual.view(torch.int16), expected_sum.view(torch.int16)
            ), f"full-head wo_b LoRA mismatch at tokens={tokens} rank={rank}"
            # Unmarked rows match stock bit-for-bit.
            if local_lr is not None:
                unmarked = local_lr == 0
                if unmarked.any():
                    assert torch.equal(
                        actual[: sp.real_rows][unmarked].view(torch.int16),
                        expected_stock[: sp.real_rows][unmarked].view(torch.int16),
                    )
            # Deferred ab_ffn_split Half-A/Half-B matches 0-ULP too!
            if local >= 1536:
                with tilelang_wo.defer_sp_full_wob_half() as deferred:
                    actual_def = proj.project_sp_full_heads(
                        o_local,
                        sp,
                        wo_b_sp_shards=wo_b_sp_shards if local_lr is not None else None,
                        lora_rows=local_lr,
                    )
                    assert len(deferred) == 1
                    deferred[0]()
                assert torch.equal(
                    actual_def.view(torch.int16), expected_sum.view(torch.int16)
                ), f"deferred full-head wo_b LoRA mismatch at tokens={tokens} rank={rank}"


def test_sp_path_b_wq_b_down_up_matches_non_sp_bf16_bit_exact():
    """Verify Path B sharded-head SP wq_b LoRA (local BF16 down-reduce + gather
    narrow mid + up-add) matches non-SP apply_bf16_lora_inplace to 0 ULP,
    including the adversarial MXFP8-lossy counterexample and NaN-poisoned qr."""
    from spark_ds41.model.attention import DeepseekV4Attention, _QueryInputs

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows, k, r_pad, n = 10, 1280, 16, 256
    gen = torch.Generator().manual_seed(31)
    qr_true = (torch.randn((rows, k), generator=gen, dtype=torch.bfloat16) * 0.5).to(
        device
    )
    # Adversarial coordinate pair where MXFP8 dequant collapses (1.0078125 - 1.0) to 0:
    qr_true[0, :] = 0.0
    qr_true[0, 0] = 1.0078125
    qr_true[0, 1] = 1.0

    a = (torch.randn((k, r_pad), generator=gen, dtype=torch.bfloat16) * 0.05).to(device)
    a[0, 0] = 1.0
    a[1, 0] = -1.0
    a[2:, 0] = 0.0
    b = (torch.randn((r_pad, n), generator=gen, dtype=torch.bfloat16) * 0.05).to(device)
    b[0, 0] = 1.0
    b[1:, 0] = 0.0

    lora_rows = torch.tensor([1, 0, 1, 1, 0, 0, 1, 0, 1, 0], dtype=torch.int32, device=device)
    base = (torch.randn((rows, n), generator=gen, dtype=torch.bfloat16) * 0.25).to(device)

    # Non-SP BF16 reference.
    q_ref = base.clone()
    lora_mod.apply_bf16_lora_inplace(qr_true, a, b, lora_rows, q_ref)
    assert abs(float(q_ref[0, 0]) - float(base[0, 0])) > 0.005  # delta preserved!

    # Path B SP: split across 2 ranks, run local down-reduce, gather narrow mid.
    mid_r0 = lora_mod.apply_bf16_lora_down_reduce(qr_true[:5], a, lora_rows[:5])
    mid_r1 = lora_mod.apply_bf16_lora_down_reduce(qr_true[5:], a, lora_rows[5:])
    gathered_mid = torch.cat((mid_r0, mid_r1), dim=0)

    # NaN-poisoned placeholder qr proves _apply_wq_b_lora_inplace never reads qr!
    qr_garbage = torch.full((rows, k), float("nan"), dtype=torch.bfloat16, device=device)
    attn_stub = SimpleNamespace(
        _dsv41_lora_active=True,
        _dsv41_lora_runtime=SimpleNamespace(step_active=True),
        _dsv41_lora=SimpleNamespace(wq_b=(a, b)),
    )
    attn_stub._active_lora = lambda: DeepseekV4Attention._active_lora(attn_stub)

    # Full-batch Path B apply: 0-ULP bit-exact to non-SP BF16!
    q_sp = base.clone()
    q_in = _QueryInputs(qr_garbage, None, wq_b_mid=gathered_mid, qr_valid=False)
    DeepseekV4Attention._apply_wq_b_lora_inplace(attn_stub, q_in, q_sp, lora_rows)
    assert torch.equal(q_sp.view(torch.int16), q_ref.view(torch.int16))

    # Tiled Path B apply ([0:4], [4:10]): 0-ULP bit-exact too!
    q_tiled = base.clone()
    DeepseekV4Attention._apply_wq_b_lora_inplace(
        attn_stub, q_in, q_tiled[0:4], lora_rows[0:4], lo=0, hi=4
    )
    DeepseekV4Attention._apply_wq_b_lora_inplace(
        attn_stub, q_in, q_tiled[4:10], lora_rows[4:10], lo=4, hi=10
    )
    assert torch.equal(q_tiled.view(torch.int16), q_ref.view(torch.int16))

    # Fail-closed guard: uninitialized qr without wq_b_mid must raise, never read garbage.
    bad_in = _QueryInputs(qr_garbage, None, wq_b_mid=None, qr_valid=False)
    with pytest.raises(RuntimeError, match="pre-gathered BF16 wq_b_mid"):
        DeepseekV4Attention._apply_wq_b_lora_inplace(
            attn_stub, bad_in, base.clone(), lora_rows
        )


def test_zero_head_tp5_rank_applies_peer_wo_b_sp_shards_in_o_proj_and_tiled(
    monkeypatch,
):
    """On TP5 (2,2,2,2,0), rank 4 owns 0 attention heads (wo_b=None) yet still
    owns real sequence rows. Both _o_proj and _o_proj_tiled must pass
    wo_b_sp_shards and local_lora_rows into project_sp rather than dropping LoRA."""
    from spark_ds41.model import sp_prefill
    from spark_ds41.model.attention import DeepseekV4Attention

    sp_r4 = sp_prefill.SPRows(num_tokens=20, world_size=5, rank=4)
    assert sp_r4.start == 16 and sp_r4.real_rows == 4

    peer_shards = (
        ("p0_a", "p0_b"),
        ("p1_a", "p1_b"),
        ("p2_a", "p2_b"),
        ("p3_a", "p3_b"),
        None,
    )
    lora_obj = SimpleNamespace(
        wo_a=None,
        wo_b=None,
        wo_b_sp_shards=peer_shards,
        has_local_wo_lora=False,
        has_sp_wo_b_lora=True,
    )
    full_marks = torch.zeros(20, dtype=torch.int32)
    full_marks[16] = 1
    full_marks[18] = 1
    lora_rt = SimpleNamespace(
        step_active=True,
        current_rows=lambda n: full_marks[:n],
        local_rows=lambda sp: full_marks[sp.start : sp.start + sp.real_rows],
    )

    calls: list[tuple] = []

    class _FakeWO:
        def can_project_sp(self, sp_rows):
            return True

        def project_sp(self, o, sp_rows, *, then=None, wo_b_sp_shards=None, lora_rows=None):
            calls.append((wo_b_sp_shards, None if lora_rows is None else lora_rows.tolist()))
            return torch.zeros((sp_rows.local_rows, 128), dtype=torch.bfloat16)

    attn_stub = SimpleNamespace(
        hidden_size=128,
        n_local_heads=0,
        _l2pf_ffn=None,
        _wo_projection_weights=_FakeWO(),
        _dsv41_lora_active=True,
        _dsv41_lora_runtime=lora_rt,
        _dsv41_lora=lora_obj,
        _extend_tile_limit=lambda: 8,
        _extend_tile_ranges=lambda rows, tile: [(0, 8), (8, 16), (16, 20)],
        _alloc_attn_out=lambda stub, device=None: torch.empty(
            stub.shape, dtype=torch.bfloat16
        ),
    )
    attn_stub._active_lora = lambda: DeepseekV4Attention._active_lora(attn_stub)

    o_empty_heads = torch.empty((20, 0, 512), dtype=torch.bfloat16)
    DeepseekV4Attention._o_proj(attn_stub, o_empty_heads, sp_rows=sp_r4)
    DeepseekV4Attention._o_proj_tiled(
        attn_stub,
        lambda lo, hi: torch.empty((hi - lo, 0, 512), dtype=torch.bfloat16),
        20,
        torch.device("cpu"),
        sp_rows=sp_r4,
    )
    assert len(calls) == 2
    for shards_arg, lr_arg in calls:
        assert shards_arg is peer_shards
        assert lr_arg == [1, 0, 1, 0]


def test_non_ced_l20_sparse_kv_pool_disables_split_indexing(monkeypatch):
    """On L20 (candidate_source_layer), sparse KV pooling or NVMe offload
    must disable split indexing uniformly across all TP ranks (using static
    worker configuration rather than mutable rank-local pending recall state)."""
    import spark_ds41.model.attention as attn_mod
    from spark_ds41.model.attention import DeepseekV4Attention

    swa = SimpleNamespace(is_decode=False)
    sp = SimpleNamespace(num_tokens=512, start=0, real_rows=128)

    monkeypatch.setattr(attn_mod, "_has_nvme_selective_recall_configured", lambda: False)
    stub_normal = SimpleNamespace(
        layer_id=20,
        candidate_source_layer=20,
        _uses_sparse_kv_pool=False,
    )
    stub_normal._needs_full_candidate_index = (
        lambda: DeepseekV4Attention._needs_full_candidate_index(stub_normal)
    )
    assert DeepseekV4Attention._decode_index_split(stub_normal, swa, sp, 512, {}) is sp

    stub_sparse = SimpleNamespace(
        layer_id=20,
        candidate_source_layer=20,
        _uses_sparse_kv_pool=True,
    )
    stub_sparse._needs_full_candidate_index = (
        lambda: DeepseekV4Attention._needs_full_candidate_index(stub_sparse)
    )
    assert (
        DeepseekV4Attention._decode_index_split(stub_sparse, swa, sp, 512, {}) is None
    )

    # Static selective-recall configuration disables split indexing on L20,
    # non-SP decode split indexing, and full-head SP uniformly across all ranks
    # even when rank-local pending recall is False on this rank. Ordinary NVMe
    # offload without selective recall (_index_engine is None) leaves SP enabled.
    monkeypatch.setattr(attn_mod, "_has_nvme_selective_recall_configured", lambda: True)
    monkeypatch.setattr(attn_mod, "_has_active_selective_recall", lambda: False)
    assert (
        DeepseekV4Attention._decode_index_split(stub_normal, swa, sp, 512, {}) is None
    )
    assert (
        DeepseekV4Attention._decode_index_split(
            stub_normal, SimpleNamespace(is_decode=True), None, 64, {}
        )
        is None
    )
    full_head_stub = SimpleNamespace(
        _uses_sparse_kv_pool=False,
        _dsv41_lora_active=False,
        _dsv41_lora=None,
        _dsv41_lora_runtime=None,
    )
    full_head_stub._active_lora = lambda: (None, None)
    assert (
        DeepseekV4Attention._can_use_sp_full_heads(
            full_head_stub,
            SimpleNamespace(num_tokens=512),
            SimpleNamespace(is_decode=False, num_decode_tokens=0),
        )
        is False
    )

    # CUDA-graph eager fallback in model_state uses the same static TP-uniform
    # selective-recall check rather than mutable rank-local pending state.
    from spark_ds41.model.model_state import DeepseekV41ModelState

    ms = DeepseekV41ModelState.__new__(DeepseekV41ModelState)
    ms._sparse_kv_pool_cls = SimpleNamespace(get_active_pool=lambda: None)
    ms._nvme_worker_cls = SimpleNamespace(
        get_active_worker=lambda: SimpleNamespace(
            _index_engine=object(), has_pending_selective_recall=False
        )
    )
    assert ms.requires_eager_execution(None) is True

    ms._nvme_worker_cls = SimpleNamespace(
        get_active_worker=lambda: SimpleNamespace(
            _index_engine=None, has_pending_selective_recall=False
        )
    )
    assert ms.requires_eager_execution(None) is False


def test_multi_lora_runtime_dynamic_sp_gating_and_8case_cudagraphs(tmp_path):
    """MultiLoRARuntime dynamically tracks active adapters for SP gating and
    assigns dedicated CUDA graph bits for up to 2 local adapters + GLP/lite."""
    from spark_ds41.model.lora import (
        LayerLoRA,
        LoRAAdapterBundle,
        LoRAConfig,
        LoRARuntime,
        MultiLoRARuntime,
    )
    from spark_ds41.model.model import DeepseekV4Model
    from spark_ds41.model.model_state import DeepseekV41ModelState, _LoRASlot

    def _pair(k: int, r: int, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.zeros((k, r), dtype=torch.bfloat16),
            torch.zeros((r, n), dtype=torch.bfloat16),
        )

    # Adapter 0 ("ultra"): L30-37 with wq_a + w2 (shexp_w2) -> first_non_sp_layer = 30.
    ultra_layers = {
        lid: LayerLoRA(wq_a=_pair(64, 16, 32), w2=_pair(64, 16, 64))
        for lid in range(30, 38)
    }
    rt_ultra = LoRARuntime(
        LoRAConfig(lora_dir=str(tmp_path / "u"), lora_model="ds41-ultra"),
        LoRAAdapterBundle(
            layers=ultra_layers,
            lora_rank=16,
            lora_alpha=32.0,
            lora_scale=2.0,
            hidden_size=64,
            target_modules=("wq_a", "w2"),
        ),
        max_tokens=128,
    )
    # Adapter 1 ("uncensored"): L0-39 attn-only -> first_non_sp_layer = None.
    uncens_layers = {
        lid: LayerLoRA(wq_a=_pair(64, 16, 32), wo_b=_pair(64, 16, 64))
        for lid in range(40)
    }
    rt_uncens = LoRARuntime(
        LoRAConfig(lora_dir=str(tmp_path / "b"), lora_model="ds41-uncensored"),
        LoRAAdapterBundle(
            layers=uncens_layers,
            lora_rank=16,
            lora_alpha=16.0,
            lora_scale=1.0,
            hidden_size=64,
            target_modules=("wq_a", "wo_b"),
        ),
        max_tokens=128,
    )
    multi = MultiLoRARuntime([rt_ultra, rt_uncens])

    # Only uncensored active -> first_non_sp_layer is None -> SP allowed even without CED.
    rt_ultra.step_active = False
    rt_uncens.step_active = True
    assert multi.step_active is True
    assert multi.first_non_sp_layer is None
    allows_non_ced, exit_layer = DeepseekV4Model._lora_allows_sp(
        multi, active=True, loop_start=0, ced_has_indices=False, ced_decoder_start=20
    )
    assert allows_non_ced is True
    assert exit_layer is None

    # Only ultra active -> first_non_sp_layer is 30 -> SP allowed with CED (20 <= 30),
    # disabled on non-CED prompt_logprobs.
    rt_ultra.step_active = True
    rt_uncens.step_active = False
    assert multi.first_non_sp_layer == 30
    allows_ced, exit_ced = DeepseekV4Model._lora_allows_sp(
        multi, active=True, loop_start=0, ced_has_indices=True, ced_decoder_start=20
    )
    assert allows_ced is True and exit_ced == 30
    allows_no_ced, _ = DeepseekV4Model._lora_allows_sp(
        multi, active=True, loop_start=0, ced_has_indices=False, ced_decoder_start=20
    )
    assert allows_no_ced is False

    # Both active -> conservative intersection (first_non_sp_layer = 30).
    rt_ultra.step_active = True
    rt_uncens.step_active = True
    assert multi.first_non_sp_layer == 30

    # 8-case CUDA graph specialization: GLP/lite (bit 0) + ultra (bit 1) + uncensored (bit 2).
    st = DeepseekV41ModelState.__new__(DeepseekV41ModelState)
    st.steering = SimpleNamespace(capture_enabled=None)
    st._steering_has_local_layers = True
    st._steered_req_ids = {"req-glp"}
    st.lite_moe = None
    st._lite_moe_has_local_layers = False
    st._lite_req_ids = set()
    st.lora_runtime = multi
    slot_u = _LoRASlot(
        rt=rt_ultra, model="ds41-ultra", has_local_layers=True, requests=None, req_ids={"req-u"}
    )
    slot_b = _LoRASlot(
        rt=rt_uncens, model="ds41-uncensored", has_local_layers=True, requests=None, req_ids={"req-b"}
    )
    st._lora_slots = (slot_u, slot_b)
    st._local_lora_slots = (slot_u, slot_b)
    st._lora_has_local_layers = True
    st._lora_req_ids = {"req-u", "req-b"}

    assert st.cudagraph_capture_cases == [0, 1, 2, 3, 4, 5, 6, 7]
    assert st.cudagraph_dispatch_case(SimpleNamespace(req_ids=["req-stock"])) == 0
    assert st.cudagraph_dispatch_case(SimpleNamespace(req_ids=["req-glp"])) == 1
    assert st.cudagraph_dispatch_case(SimpleNamespace(req_ids=["req-u"])) == 2
    assert st.cudagraph_dispatch_case(SimpleNamespace(req_ids=["req-glp", "req-u"])) == 3
    assert st.cudagraph_dispatch_case(SimpleNamespace(req_ids=["req-b"])) == 4
    assert st.cudagraph_dispatch_case(SimpleNamespace(req_ids=["req-glp", "req-b"])) == 5
    assert st.cudagraph_dispatch_case(SimpleNamespace(req_ids=["req-u", "req-b"])) == 6
    assert st.cudagraph_dispatch_case(SimpleNamespace(req_ids=["req-glp", "req-u", "req-b"])) == 7

    # Capture hook isolates each adapter per graph case.
    st.cudagraph_capture_hook(2, 1, 1)
    assert st.steering.capture_enabled is False
    assert rt_ultra.capture_enabled is True
    assert rt_uncens.capture_enabled is False
    st.cudagraph_capture_hook(4, 1, 1)
    assert st.steering.capture_enabled is False
    assert rt_ultra.capture_enabled is False
    assert rt_uncens.capture_enabled is True
    st.reset_cudagraph_capture_hook()
    assert rt_ultra.capture_enabled is None and rt_uncens.capture_enabled is None


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 12,
    reason="requires SM12x CUDA GPU",
)
def test_multi_lora_mixed_batch_sp_full_heads_wo_b_bit_exact_on_sm12x():
    """Two simultaneous LoRA adapters + stock rows in one full-head SP WO-B call
    must match each adapter's independent non-SP TP output to 0 ULP, with stock
    rows completely untouched."""
    from spark_ds41.tilelang import collectives
    from spark_ds41.tilelang.gemm import mxfp8_gemm
    from spark_ds41.tilelang.linear import cast_mxfp8
    from spark_ds41.tilelang.wo import TileLangWOProjection

    torch.manual_seed(20261222)
    device = torch.device("cuda")
    world = 4
    cols_per_rank = 128
    full_cols = world * cols_per_rank
    hidden = 256
    m = 20

    raw_b = torch.randn((hidden, full_cols), dtype=torch.bfloat16, device=device) * 0.25
    b_q = raw_b.to(torch.float8_e4m3fn).contiguous()
    b_sf = torch.randint(
        118, 124, (hidden // 32, full_cols // 32), dtype=torch.uint8, device=device
    ).view(torch.uint32)
    x_bf16 = torch.randn((m, full_cols), dtype=torch.bfloat16, device=device) * 0.5
    x_cast = cast_mxfp8(x_bf16)
    xq, xsf = x_cast.values[:m].contiguous(), x_cast.scales[:m].contiguous()

    # Disjoint row masks: rows 0..5 = stock, 6..12 = adapter A (r=32), 13..19 = adapter B (r=16).
    lr_a = torch.tensor([0] * 6 + [1] * 7 + [0] * 7, dtype=torch.int32, device=device)
    lr_b = torch.tensor([0] * 13 + [1] * 7, dtype=torch.int32, device=device)

    def _make_shards(rank_dim: int):
        b_mat = torch.randn((rank_dim, hidden), dtype=torch.bfloat16, device=device) * 0.2
        return tuple(
            (
                torch.randn((cols_per_rank, rank_dim), dtype=torch.bfloat16, device=device) * 0.2,
                b_mat,
            )
            for _ in range(world)
        )

    shards_a = _make_shards(32)
    shards_b = _make_shards(16)

    wo = TileLangWOProjection.__new__(TileLangWOProjection)
    wo.hidden = hidden
    wo.rank_width = 64
    wo.sp_rank_groups = (2, 2, 2, 2)
    wo.sp_full_b_weight = b_q
    wo.sp_full_b_sf = b_sf
    wo.sp_full_b_kernel = mxfp8_gemm(
        hidden, full_cols, block_M=64, block_N=128, block_K=64,
        num_stages=2, threads=256, swizzle_panel=0, shards=world, round_shards=True,
    )
    wo.sp_full_b_shards_kernel = mxfp8_gemm(
        hidden, full_cols, block_M=64, block_N=128, block_K=64,
        num_stages=2, threads=256, swizzle_panel=0, shards=world,
        emit_shards=True,
    )

    out_stock = torch.empty((m, hidden), dtype=torch.bfloat16, device=device)
    out_only_a = torch.empty((m, hidden), dtype=torch.bfloat16, device=device)
    out_only_b = torch.empty((m, hidden), dtype=torch.bfloat16, device=device)
    out_mixed = torch.empty((m, hidden), dtype=torch.bfloat16, device=device)

    wo._run_sp_full_b_slice(xq, xsf, out_stock)
    wo._run_sp_full_b_slice(xq, xsf, out_only_a, wo_b_sp_shards=shards_a, lora_rows=lr_a)
    wo._run_sp_full_b_slice(xq, xsf, out_only_b, wo_b_sp_shards=shards_b, lora_rows=lr_b)
    wo._run_sp_full_b_slice(
        xq, xsf, out_mixed, sp_wo_b_loras=((shards_a, lr_a), (shards_b, lr_b))
    )

    # Independent non-SP TP4 rank-by-rank reference (base GEMM per shard +
    # per-adapter MXFP8 LoRA on each rank's shard, then rank-order FP32->BF16 sum).
    rank_kernel = mxfp8_gemm(
        hidden, cols_per_rank, block_M=64, block_N=128, block_K=64,
        num_stages=2, threads=256, swizzle_panel=0,
    )
    sf_per_rank = cols_per_rank // 32
    bsf_per_rank = cols_per_rank // 128
    ref_parts = torch.empty((world, m, hidden), dtype=torch.bfloat16, device=device)
    for r in range(world):
        c0, c1 = r * cols_per_rank, (r + 1) * cols_per_rank
        s0, s1 = r * sf_per_rank, (r + 1) * sf_per_rank
        b0, b1 = r * bsf_per_rank, (r + 1) * bsf_per_rank
        xq_r = xq[:, c0:c1].contiguous()
        xsf_r = xsf[:, s0:s1].contiguous()
        bq_r = b_q[:, c0:c1].contiguous()
        bsf_r = b_sf[:, b0:b1].contiguous()
        part = torch.empty((m, hidden), dtype=torch.bfloat16, device=device)
        rank_kernel(xq_r, bq_r, xsf_r.view(torch.uint32), bsf_r, part)
        lora_mod.apply_mxfp8_lora_inplace(
            xq_r, xsf_r, m, shards_a[r][0], shards_a[r][1], lr_a, part
        )
        lora_mod.apply_mxfp8_lora_inplace(
            xq_r, xsf_r, m, shards_b[r][0], shards_b[r][1], lr_b, part
        )
        ref_parts[r].copy_(part)
    expected_non_sp = collectives.RankOrderParts(ref_parts).sum()
    torch.cuda.synchronize()

    assert torch.equal(out_mixed.view(torch.int16), expected_non_sp.view(torch.int16))
    assert torch.equal(out_mixed[:6], out_stock[:6])
    assert torch.equal(out_mixed[6:13], out_only_a[6:13])
    assert torch.equal(out_mixed[13:], out_only_b[13:])
    assert not torch.equal(out_only_a[6:13], out_stock[6:13])
    assert not torch.equal(out_only_b[13:], out_stock[13:])


def test_multi_lora_add_request_rejects_unnamed_boolean_mark(monkeypatch):
    """F1: If an image without vLLM patch 0045 sends a legacy boolean True
    ds41_lora mark to a multi-LoRA worker, add_request must fail closed with
    RuntimeError rather than silently dispatching stock weights."""
    import numpy as np
    from spark_ds41.model.model_state import DeepseekV41ModelState, _LoRASlot

    monkeypatch.setattr(
        DeepseekV41ModelState.__mro__[1],
        "add_request",
        lambda self, req_index, new_req_data: None,
    )

    st = DeepseekV41ModelState.__new__(DeepseekV41ModelState)
    st.disk_engram_models = ()
    st.steered_requests = None
    st.lite_requests = None
    st.steering = None
    st._steered_req_ids = set()
    st.lite_moe = None
    st._lite_req_ids = set()
    st._lite_req_params = {}
    st._lite_effort_req_ids = set()
    st._lite_think_budget = {}
    st._lite_active = False
    st._ced_prompt_logprobs = set()
    st._ced_streaming_prefix_start = None
    st._ced_prefix_start = {}
    st._ced_recovery_prompt_end = {}
    slot_a = _LoRASlot(
        rt=SimpleNamespace(),
        model="ds41-ultra",
        has_local_layers=True,
        requests=SimpleNamespace(np=np.zeros(4, dtype=np.int32)),
        req_ids=set(),
    )
    slot_b = _LoRASlot(
        rt=SimpleNamespace(),
        model="ds41-uncensored",
        has_local_layers=True,
        requests=SimpleNamespace(np=np.zeros(4, dtype=np.int32)),
        req_ids=set(),
    )
    st._lora_slots = (slot_a, slot_b)
    st._lora_req_ids = set()

    bad_req = SimpleNamespace(
        req_id="req-bool",
        sampling_params=SimpleNamespace(
            extra_args={"ds41_lora": True}, prompt_logprobs=None
        ),
        num_computed_tokens=0,
        prompt_len=8,
        prefill_token_ids=None,
    )
    with pytest.raises(RuntimeError, match="unnamed boolean ds41_lora mark"):
        st.add_request(0, bad_req)

    # Unknown non-empty named adapter mark also fails closed rather than falling back to stock.
    unknown_req = SimpleNamespace(
        req_id="req-unknown",
        sampling_params=SimpleNamespace(
            extra_args={"ds41_lora": "ds41-nonexistent"}, prompt_logprobs=None
        ),
        num_computed_tokens=0,
        prompt_len=8,
        prefill_token_ids=None,
    )
    with pytest.raises(RuntimeError, match="Unknown ds41_lora model mark"):
        st.add_request(0, unknown_req)

    # Named mark routes cleanly to the exact matching slot.
    good_req = SimpleNamespace(
        req_id="req-named",
        sampling_params=SimpleNamespace(
            extra_args={"ds41_lora": "ds41-uncensored"}, prompt_logprobs=None
        ),
        num_computed_tokens=0,
        prompt_len=8,
        prefill_token_ids=None,
    )
    st.add_request(1, good_req)
    assert "req-named" not in slot_a.req_ids
    assert "req-named" in slot_b.req_ids
    assert slot_a.requests.np[1] == 0
    assert slot_b.requests.np[1] == 1
    assert "req-named" in st._lora_req_ids


def test_project_with_loras_preserves_mxfp8_precision_for_wo_b_only_alongside_wo_a(
    monkeypatch,
):
    """F2: When a batch mixes a wo_a adapter with a wo_b-only adapter,
    project_with_loras must still apply the wo_b-only adapter via MXFP8
    (matching its solo path) and apply BF16 only to the wo_a adapter."""
    import spark_ds41.tilelang.wo as wo_mod
    from spark_ds41.tilelang.wo import TileLangWOProjection

    dispatched: list[tuple[str, object]] = []

    monkeypatch.setattr(
        lora_mod,
        "apply_grouped_wo_a_lora_inplace",
        lambda o, a, b, lr, z: dispatched.append(("wo_a", a)),
    )
    monkeypatch.setattr(
        lora_mod,
        "apply_bf16_lora_inplace",
        lambda z, a, b, lr, out: dispatched.append(("bf16_wo_b", a)),
    )
    monkeypatch.setattr(
        lora_mod,
        "apply_mxfp8_lora_inplace",
        lambda v, s, rows, a, b, lr, out: dispatched.append(("mxfp8_wo_b", a)),
    )
    monkeypatch.setattr(
        wo_mod,
        "cast_mxfp8",
        lambda z: SimpleNamespace(values=z, scales=torch.ones(1)),
    )
    monkeypatch.setattr(wo_mod, "_block32_gemm", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        wo_mod,
        "_scratch",
        lambda specs, scratch: [torch.empty(s[0], dtype=s[1]) for s in specs],
    )

    wo = TileLangWOProjection.__new__(TileLangWOProjection)
    wo._enable_bf16_wo_a = True
    wo.a = SimpleNamespace(
        groups=1,
        columns=32,
        partial_specs=lambda rows: (),
        forward_bf16=lambda o_flat, z, partials: None,
    )
    wo.b = None

    o = torch.zeros((4, 4, 16), dtype=torch.bfloat16)
    out = torch.zeros((4, 32), dtype=torch.bfloat16)
    lr1 = torch.tensor([1, 1, 0, 0], dtype=torch.int32)
    lr2 = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
    lora_with_woa = SimpleNamespace(
        wo_a=("woa_a", "woa_b"),
        wo_b=("wob_with_woa_a", "wob_with_woa_b"),
    )
    lora_wob_only = SimpleNamespace(
        wo_a=None,
        wo_b=("wob_only_a", "wob_only_b"),
    )

    wo.project_with_loras(o, out, [(lora_with_woa, lr1), (lora_wob_only, lr2)])
    assert dispatched == [
        ("wo_a", "woa_a"),
        ("bf16_wo_b", "wob_with_woa_a"),
        ("mxfp8_wo_b", "wob_only_a"),
    ]


def test_unpinned_adapter_weights_differing_across_ranks_fail_tp_signature(tmp_path):
    """F6: Even when adapter_config.json omits adapter_sha256, load_lora_bundle
    hashes adapter_model.safetensors into the bundle and lora_tp_signature fails
    closed if two ranks load different weights with identical geometry."""
    from safetensors.torch import save_file

    def _make_dir(name: str, fill_val: float) -> Path:
        d = tmp_path / name
        d.mkdir()
        (d / "adapter_config.json").write_text(
            json.dumps({"r": 8, "lora_alpha": 16.0, "target_modules": ["wq_a"]}),
            encoding="utf-8",
        )
        save_file(
            {
                "model.layers.0.self_attn.wq_a.lora_A.weight": torch.full(
                    (8, 64), fill_val, dtype=torch.bfloat16
                ),
                "model.layers.0.self_attn.wq_a.lora_B.weight": torch.full(
                    (32, 8), fill_val, dtype=torch.bfloat16
                ),
            },
            str(d / "adapter_model.safetensors"),
        )
        return d

    d0 = _make_dir("rank0", 0.1)
    d1 = _make_dir("rank1", 0.2)
    b0 = lora_mod.load_lora_bundle(d0)
    b1 = lora_mod.load_lora_bundle(d1)
    assert b0.adapter_sha256 is not None and len(b0.adapter_sha256) == 64
    assert b1.adapter_sha256 is not None and b0.adapter_sha256 != b1.adapter_sha256

    rt0 = lora_mod.LoRARuntime(lora_mod.LoRAConfig(str(d0), "ds41-custom"), b0, max_tokens=16)
    rt1 = lora_mod.LoRARuntime(lora_mod.LoRAConfig(str(d1), "ds41-custom"), b1, max_tokens=16)
    sig0 = lora_mod.lora_tp_signature(rt0)
    sig1 = lora_mod.lora_tp_signature(rt1)
    assert sig0 != sig1
    with pytest.raises(RuntimeError, match="TP configuration mismatch"):
        lora_mod.validate_tp_signatures([sig0, sig1])


def test_shared_expert_forward_with_loras_mixed_precision_invariance_and_kernels(
    monkeypatch,
):
    """Mixed-batch shared-expert LoRA forward must:
    1. Keep fused forward_mxfp8 for down_proj and shexp_mxfp8=True adapters while
       routing shexp_mxfp8=False adapters through BF16 act_fn, matching solo
       adapter outputs and leaving stock rows untouched across both 2-D and 3-D
       inputs, with w1/w3 + w2, needs_reduce=True/False, and forward_mxfp8=None.
    2. Declare the BF16 swiglu_clamp_kernel alongside swiglu_clamp_cast_kernel
       when a shexp_mxfp8=False LoRA is bound to an mxfp8_output=True activation,
       so frozen-cache workers never raise KernelNotPreparedError."""
    import spark_ds41.model.moe as moe_mod
    import spark_ds41.tilelang.activation as act_mod
    import spark_ds41.tilelang.linear as linear_mod
    import spark_ds41.tilelang.prepare as prepare_mod
    import vllm.distributed as vllm_dist

    torch.manual_seed(17)
    hidden = 16
    inter = 32
    rank = 4

    w_gu = torch.randn((hidden, 2 * inter), dtype=torch.bfloat16) * 0.1
    w_down = torch.randn((inter, hidden), dtype=torch.bfloat16) * 0.1

    def _quant_sim(t: torch.Tensor) -> torch.Tensor:
        # Distinct deterministic rounding step so MXFP8 vs BF16 paths are numerically distinguishable.
        return (torch.round(t.float() * 8.0) / 8.0).to(torch.bfloat16)

    def _swiglu_bf16(gu: torch.Tensor) -> torch.Tensor:
        g, u = gu.float().chunk(2, dim=-1)
        return (torch.nn.functional.silu(g.clamp(max=7.0)) * u.clamp(-7.0, 7.0)).to(
            torch.bfloat16
        )

    def fake_bf16_lora(x, a, b, lora_rows, out):
        orig_shape = out.shape
        x_2d = x.reshape(-1, a.shape[0]).float()
        out_2d = out.reshape(-1, b.shape[1])
        mask = lora_rows[: out_2d.shape[0]].ne(0)
        if bool(mask.any()):
            delta = (x_2d @ a.float()) @ b.float()
            out_2d[mask] = (out_2d[mask].float() + delta[mask]).to(out_2d.dtype)
        if out_2d.data_ptr() != out.data_ptr():
            out.copy_(out_2d.view(orig_shape))
        return out

    def fake_mxfp8_lora(values, scales, rows, a, b, lora_rows, out):
        # Decode our deterministic simulated quantized tensor carried in `values`.
        orig_shape = out.shape
        x_2d = values.reshape(rows, a.shape[0]).float()
        out_2d = out.reshape(rows, b.shape[1])
        mask = lora_rows[:rows].ne(0)
        if bool(mask.any()):
            delta = (x_2d @ a.float()) @ b.float()
            out_2d[mask] = (out_2d[mask].float() + delta[mask]).to(out_2d.dtype)
        if out_2d.data_ptr() != out.data_ptr():
            out.copy_(out_2d.view(orig_shape))
        return out

    monkeypatch.setattr(lora_mod, "apply_bf16_lora_inplace", fake_bf16_lora)
    monkeypatch.setattr(lora_mod, "apply_mxfp8_lora_inplace", fake_mxfp8_lora)
    monkeypatch.setattr(
        vllm_dist,
        "tensor_model_parallel_all_reduce",
        lambda t: (t.float() * 2.0).to(t.dtype),
    )

    provided_box: list[object] = []

    from contextlib import contextmanager

    @contextmanager
    def fake_provide_mxfp8(q):
        provided_box.append(q)
        yield

    monkeypatch.setattr(linear_mod, "provide_mxfp8", fake_provide_mxfp8)
    monkeypatch.setattr(
        linear_mod,
        "cast_mxfp8",
        lambda t: SimpleNamespace(
            values=_quant_sim(t),
            scales=torch.ones((t.shape[0], 1), dtype=torch.uint8),
            rows=t,
        ),
    )

    def make_pair(k: int, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.randn((k, rank), dtype=torch.bfloat16) * 0.25,
            torch.randn((rank, n), dtype=torch.bfloat16) * 0.25,
        )

    lora_mxfp8 = SimpleNamespace(
        w1=make_pair(hidden, inter),
        w3=make_pair(hidden, inter),
        w2=make_pair(inter, hidden),
        shexp_mxfp8=True,
    )
    lora_bf16 = SimpleNamespace(
        w1=make_pair(hidden, inter),
        w3=make_pair(hidden, inter),
        w2=make_pair(inter, hidden),
        shexp_mxfp8=False,
    )

    def build_mlp(*, has_forward_mxfp8: bool, needs_reduce: bool):
        mlp = moe_mod.DeepseekV4MLP.__new__(moe_mod.DeepseekV4MLP)
        mlp.gate_up_proj = lambda x: (x @ w_gu, None)

        class _Act:
            def __call__(self, gu):
                return _swiglu_bf16(gu)

        act = _Act()
        if has_forward_mxfp8:

            def _fwd_mxfp8(gu):
                raw = _swiglu_bf16(gu).reshape(-1, inter)
                return SimpleNamespace(
                    values=_quant_sim(raw),
                    scales=torch.ones((raw.shape[0], 1), dtype=torch.uint8),
                    rows=raw,
                )

            act.forward_mxfp8 = _fwd_mxfp8
        mlp.act_fn = act

        class _Down:
            tilelang_mxfp8_input = True
            reduce_results = needs_reduce
            tp_size = 2 if needs_reduce else 1

            def __call__(self, inp):
                q = provided_box[-1]
                return (q.values.reshape(-1, inter) @ w_down), None

        mlp.down_proj = _Down()
        return mlp

    # Test both 2-D [4, hidden] and 3-D [2, 2, hidden] with stock + MXFP8 + BF16 rows,
    # across needs_reduce in (False, True) and fused vs cast_mxfp8 fallback.
    lr_mxfp8 = torch.tensor([0, 1, 0, 0], dtype=torch.int32)  # row 1
    lr_bf16 = torch.tensor([0, 0, 1, 1], dtype=torch.int32)  # rows 2, 3 (row 0 is stock)
    lr_none = torch.zeros(4, dtype=torch.int32)
    rt_mxfp8 = SimpleNamespace(current_rows=lambda n: lr_mxfp8[:n])
    rt_bf16 = SimpleNamespace(current_rows=lambda n: lr_bf16[:n])
    rt_none = SimpleNamespace(current_rows=lambda n: lr_none[:n])

    for shape in ((4, hidden), (2, 2, hidden)):
        x = torch.randn(shape, dtype=torch.bfloat16)
        for has_forward_mxfp8 in (True, False):
            for needs_reduce in (False, True):
                mlp = build_mlp(
                    has_forward_mxfp8=has_forward_mxfp8, needs_reduce=needs_reduce
                )
                mixed = mlp._forward_with_loras(
                    x, ((lora_mxfp8, rt_mxfp8), (lora_bf16, rt_bf16))
                )
                solo_mxfp8 = mlp._forward_with_loras(x, ((lora_mxfp8, rt_mxfp8),))
                solo_bf16 = mlp._forward_with_loras(x, ((lora_bf16, rt_bf16),))
                stock_only = mlp._forward_with_loras(x, ((lora_mxfp8, rt_none),))

                assert mixed.shape == shape
                mixed_2d = mixed.reshape(4, hidden)
                assert torch.equal(mixed_2d[0], stock_only.reshape(4, hidden)[0])
                assert torch.equal(mixed_2d[1], solo_mxfp8.reshape(4, hidden)[1])
                assert torch.equal(mixed_2d[2:], solo_bf16.reshape(4, hidden)[2:])
                # Confirm the two adapters actually modified their rows (no silent no-op).
                assert not torch.equal(mixed_2d[1], stock_only.reshape(4, hidden)[1])
                assert not torch.equal(mixed_2d[2], stock_only.reshape(4, hidden)[2])
                assert not torch.equal(mixed_2d[3], stock_only.reshape(4, hidden)[3])

    # Verify kernel declaration for frozen workers: binding a shexp_mxfp8=False adapter
    # onto an mxfp8_output=True SiluAndMulClampFP32 declares BOTH swiglu_clamp_cast_kernel
    # and swiglu_clamp_kernel; binding only shexp_mxfp8=True declares only the fused cast kernel.
    def _collect_declared_calls(bound_loras, *, single_lora=None) -> list[tuple[object, tuple]]:
        declared_calls: list[tuple[object, tuple]] = []
        monkeypatch.setattr(
            prepare_mod,
            "declare",
            lambda calls_fn=None, bind=None, warm=None: declared_calls.extend(
                (fn, args) for fn, args, _kwargs in (calls_fn() if calls_fn else ())
            ),
        )
        mlp = moe_mod.DeepseekV4MLP.__new__(moe_mod.DeepseekV4MLP)
        torch.nn.Module.__init__(mlp)
        mlp._sp_local_spec = None
        mlp.act_fn = act_mod.SiluAndMulClampFP32(7.0, width=inter, mxfp8_output=True)
        mlp._dsv41_loras = bound_loras
        mlp._dsv41_lora = single_lora
        prepare_mod.declare_modules(mlp)
        return declared_calls

    only_mxfp8_calls = _collect_declared_calls(((lora_mxfp8, rt_mxfp8),))
    assert (act_mod.swiglu_clamp_cast_kernel, (inter, 7.0)) in only_mxfp8_calls
    assert (act_mod.swiglu_clamp_kernel, (inter, 7.0)) not in only_mxfp8_calls

    mixed_calls = _collect_declared_calls(((lora_mxfp8, rt_mxfp8), (lora_bf16, rt_bf16)))
    assert (act_mod.swiglu_clamp_cast_kernel, (inter, 7.0)) in mixed_calls
    assert (act_mod.swiglu_clamp_kernel, (inter, 7.0)) in mixed_calls

    single_bf16_calls = _collect_declared_calls((), single_lora=lora_bf16)
    assert (act_mod.swiglu_clamp_cast_kernel, (inter, 7.0)) in single_bf16_calls
    assert (act_mod.swiglu_clamp_kernel, (inter, 7.0)) in single_bf16_calls
