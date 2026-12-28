# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

import vllm.model_executor.parameter as parameter_module
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.model_executor.parameter import (
    ModelWeightParameter,
    copy_tensor_parallel_shard,
)
from spark_ds41.direct_io.weight_transfer import weight_transfer


def test_tensor_parallel_shard_padding_is_explicit() -> None:
    weight = torch.arange(20, dtype=torch.float32).reshape(10, 2)
    shard = torch.empty(4, 2)

    with pytest.raises(RuntimeError):
        copy_tensor_parallel_shard(shard, weight, 0, 8, 4)

    copy_tensor_parallel_shard(shard, weight, 0, 8, 4, allow_padding=True)

    torch.testing.assert_close(shard[:2], weight[8:])
    assert torch.count_nonzero(shard[2:]) == 0


def test_column_parameter_zero_fills_padded_checkpoint_tail(monkeypatch) -> None:
    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank", lambda: 2)
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: 3
    )
    param = ModelWeightParameter(
        data=torch.empty(4, 2),
        input_dim=1,
        output_dim=0,
        weight_loader=lambda *_: None,
    )
    param.tp_rank = 2
    param.tp_size = 3
    param.allow_tp_padding = True
    weight = torch.arange(20, dtype=torch.float32).reshape(10, 2)

    param.load_column_parallel_weight(weight)

    torch.testing.assert_close(param[:2], weight[8:])
    assert torch.count_nonzero(param[2:]) == 0


def test_row_parameter_zero_fills_padded_checkpoint_tail(monkeypatch) -> None:
    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank", lambda: 2)
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: 3
    )
    param = ModelWeightParameter(
        data=torch.empty(2, 4),
        input_dim=1,
        output_dim=0,
        weight_loader=lambda *_: None,
    )
    param.tp_rank = 2
    param.tp_size = 3
    param.allow_tp_padding = True
    weight = torch.arange(20, dtype=torch.float32).reshape(2, 10)

    param.load_row_parallel_weight(weight)

    torch.testing.assert_close(param[:, :2], weight[:, 8:])
    assert torch.count_nonzero(param[:, 2:]) == 0


@pytest.mark.parametrize("rank", [0, 2, 3])
@pytest.mark.parametrize(
    "loader", ["column", "row", "merged", "qkv", "legacy_column", "legacy_row"]
)
def test_padded_shards_preserve_lazy_checkpoint_source(monkeypatch, rank, loader):
    """Padding must retain file provenance and write into existing weight storage."""
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_rank", lambda: rank
    )
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: 4
    )
    dim = 1 if "row" in loader else 0
    fused = loader in ("merged", "qkv")
    shape = [2, 2]
    shape[dim] = 6 if fused else 4
    param = ModelWeightParameter(
        data=torch.full(shape, -1.0),
        input_dim=1,
        output_dim=0,
        weight_loader=lambda *_: None,
    )
    param.allow_tp_padding = True
    shape[dim] = 10
    values = torch.arange(20, dtype=torch.float32).reshape(shape)
    source = torch.empty_like(values, device="meta")
    destination_storage = param.untyped_storage()._cdata

    def direct_read(destination, view):
        assert view.untyped_storage()._cdata == source.untyped_storage()._cdata
        assert view._version == 0
        assert destination.untyped_storage()._cdata == destination_storage
        destination.copy_(
            values.as_strided(view.shape, view.stride(), view.storage_offset())
        )
        return True

    with weight_transfer(direct_read):
        if loader.startswith("legacy"):
            layer = SimpleNamespace(tp_rank=rank)
            cls = RowParallelLinear if dim else ColumnParallelLinear
            cls.weight_loader(layer, param, source)
        elif fused:
            kwargs = {"shard_offset": 1, "shard_size": 4}
            if loader == "qkv":
                param.load_qkv_weight(source, **kwargs, shard_id="q", num_heads=1)
            else:
                param.load_merged_column_weight(source, **kwargs)
        else:
            getattr(param, f"load_{loader}_parallel_weight")(source)

    expected = torch.full_like(param, -1.0)
    shard = expected.narrow(dim, 1 if fused else 0, 4)
    shard.zero_()
    available = max(0, min(4, 10 - rank * 4))
    if available:
        shard.narrow(dim, 0, available).copy_(values.narrow(dim, rank * 4, available))
    torch.testing.assert_close(param, expected)


@pytest.mark.parametrize("intermediate_pad", [None, 0])
@pytest.mark.parametrize(
    ("tp_size", "padded_per_rank", "orig_inter"),
    [
        (4, 576, 2304),  # TP4: exact division (production default)
        (7, 384, 2304),  # TP7: ranks 0..5 load 384, rank 6 is all-zero padding
        (5, 512, 2304),  # TP5: ranks 0..3 load 512, rank 4 loads 256 + 256 zeros
        (6, 384, 2304),  # TP6: exact division
    ],
)
def test_routed_experts_non_divisible_tp_padded_weights_and_scales(
    tp_size: int, padded_per_rank: int, orig_inter: int, intermediate_pad: int | None
) -> None:
    """RoutedExperts._load_w13/_load_w2 must align weights, packed FP4, and block-32 scales."""
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    fake_self = SimpleNamespace(
        moe_config=SimpleNamespace(
            is_act_and_mul=True,
            intermediate_pad=intermediate_pad,
            moe_parallel_config=SimpleNamespace(tp_size=tp_size),
        ),
        _get_hidden_dim=RoutedExperts._get_hidden_dim,
        _narrow_expert_data_for_padding=RoutedExperts._narrow_expert_data_for_padding,
    )

    hidden = 64
    w1_full = torch.arange(orig_inter * (hidden // 2), dtype=torch.uint8).reshape(
        orig_inter, hidden // 2
    )
    w3_full = (w1_full + 7) % 251
    w1_sf_full = torch.arange(orig_inter * (hidden // 32), dtype=torch.uint8).reshape(
        orig_inter, hidden // 32
    )
    w2_full = torch.arange(hidden * (orig_inter // 2), dtype=torch.uint8).reshape(
        hidden, orig_inter // 2
    )
    w2_sf_full = torch.arange(hidden * (orig_inter // 32), dtype=torch.uint8).reshape(
        hidden, orig_inter // 32
    )

    reconstructed_w1 = []
    reconstructed_w3 = []
    reconstructed_w1_sf = []
    reconstructed_w2 = []
    reconstructed_w2_sf = []

    for rank in range(tp_size):
        w13 = torch.full((2 * padded_per_rank, hidden // 2), 99, dtype=torch.uint8)
        RoutedExperts._load_w13(fake_self, w13, 0, "w1", w1_full, rank)
        RoutedExperts._load_w13(fake_self, w13, 0, "w3", w3_full, rank)
        reconstructed_w1.append(w13[:padded_per_rank])
        reconstructed_w3.append(w13[padded_per_rank:])

        w13_sf = torch.full((2 * padded_per_rank, hidden // 32), 99, dtype=torch.uint8)
        RoutedExperts._load_w13(fake_self, w13_sf, 0, "w1", w1_sf_full, rank)
        reconstructed_w1_sf.append(w13_sf[:padded_per_rank])

        w2 = torch.full((hidden, padded_per_rank // 2), 99, dtype=torch.uint8)
        RoutedExperts._load_w2(fake_self, w2, 1, w2_full, rank)
        reconstructed_w2.append(w2)

        w2_sf = torch.full((hidden, padded_per_rank // 32), 99, dtype=torch.uint8)
        RoutedExperts._load_w2(fake_self, w2_sf, 1, w2_sf_full, rank)
        reconstructed_w2_sf.append(w2_sf)

    cat_w1 = torch.cat(reconstructed_w1, dim=0)
    cat_w3 = torch.cat(reconstructed_w3, dim=0)
    cat_w1_sf = torch.cat(reconstructed_w1_sf, dim=0)
    cat_w2 = torch.cat(reconstructed_w2, dim=1)
    cat_w2_sf = torch.cat(reconstructed_w2_sf, dim=1)

    torch.testing.assert_close(cat_w1[:orig_inter], w1_full)
    torch.testing.assert_close(cat_w3[:orig_inter], w3_full)
    torch.testing.assert_close(cat_w1_sf[:orig_inter], w1_sf_full)
    torch.testing.assert_close(cat_w2[:, : orig_inter // 2], w2_full)
    torch.testing.assert_close(cat_w2_sf[:, : orig_inter // 32], w2_sf_full)

    assert torch.count_nonzero(cat_w1[orig_inter:]) == 0
    assert torch.count_nonzero(cat_w3[orig_inter:]) == 0
    assert torch.count_nonzero(cat_w1_sf[orig_inter:]) == 0
    assert torch.count_nonzero(cat_w2[:, orig_inter // 2 :]) == 0
    assert torch.count_nonzero(cat_w2_sf[:, orig_inter // 32 :]) == 0


def test_routed_experts_preserves_per_rank_intermediate_pad_path() -> None:
    """When intermediate_pad > 0 and tp divides the checkpoint, keep per-rank padding."""
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    fake_self = SimpleNamespace(
        moe_config=SimpleNamespace(
            is_act_and_mul=True,
            intermediate_pad=32,
            moe_parallel_config=SimpleNamespace(tp_size=4),
        ),
        _get_hidden_dim=RoutedExperts._get_hidden_dim,
        _narrow_expert_data_for_padding=RoutedExperts._narrow_expert_data_for_padding,
    )
    # 4 ranks, 96 unpadded per rank (total 384), padded locally to 128 per rank.
    w2_full = torch.arange(8 * 384, dtype=torch.uint8).reshape(8, 384)
    for rank in range(4):
        w2 = torch.full((8, 128), 77, dtype=torch.uint8)
        RoutedExperts._load_w2(fake_self, w2, 1, w2_full, rank)
        torch.testing.assert_close(w2[:, :96], w2_full[:, rank * 96 : (rank + 1) * 96])
        assert torch.count_nonzero(w2[:, 96:]) == 0


def _sm120_ready() -> bool:
    from vllm.platforms import current_platform
    from vllm.utils.import_utils import has_tilelang

    return bool(
        torch.cuda.is_available()
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
        and has_tilelang()
    )


@pytest.mark.parametrize(
    ("padded_inter", "real_inter", "expected_inter"),
    [
        (512, 256, 256),  # TP5 rank 4: 50% zero-tail trimmed to 256
        (320, 64, 128),  # TP8 rank 7: 80% zero-tail trimmed to 128 (min grouped GEMM K)
        (384, 0, 0),  # TP7 rank 6: 100% zero shard fast-skipped
    ],
)
@pytest.mark.parametrize("rows", [1, 16, 192])
def test_tilelang_routed_experts_partial_and_zero_shard_trimming_bit_exact(
    padded_inter: int, real_inter: int, expected_inter: int, rows: int
) -> None:
    """Trimmed/zero-skipped TileLangExperts shards must match untrimmed padded execution bit for bit."""
    if not _sm120_ready():
        pytest.skip("Requires SM120/SM121 GPU with TileLang")

    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from spark_ds41.tilelang.linear import cast_mxfp8, provide_mxfp8
    from spark_ds41.tilelang.moe_experts import TileLangExperts

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(1700 + padded_inter + rows)
    num_experts = 16
    topk = 4
    hidden = 256

    w13 = torch.zeros(
        (num_experts, 2 * padded_inter, hidden // 2), dtype=torch.uint8, device=device
    )
    s13 = torch.zeros(
        (num_experts, 2 * padded_inter, hidden // 32), dtype=torch.uint8, device=device
    )
    w2 = torch.zeros(
        (num_experts, hidden, padded_inter // 2), dtype=torch.uint8, device=device
    )
    s2 = torch.zeros(
        (num_experts, hidden, padded_inter // 32), dtype=torch.uint8, device=device
    )
    if real_inter > 0:
        w1 = torch.randint(
            0, 256, (num_experts, real_inter, hidden // 2), generator=gen, device=device
        ).to(torch.uint8)
        w3 = torch.randint(
            0, 256, (num_experts, real_inter, hidden // 2), generator=gen, device=device
        ).to(torch.uint8)
        w13[:, :real_inter].copy_(w1)
        w13[:, padded_inter : padded_inter + real_inter].copy_(w3)
        sf1 = torch.randint(
            118,
            124,
            (num_experts, real_inter, hidden // 32),
            generator=gen,
            device=device,
        ).to(torch.uint8)
        sf3 = torch.randint(
            118,
            124,
            (num_experts, real_inter, hidden // 32),
            generator=gen,
            device=device,
        ).to(torch.uint8)
        s13[:, :real_inter].copy_(sf1)
        s13[:, padded_inter : padded_inter + real_inter].copy_(sf3)
        w2[:, :, : real_inter // 2].copy_(
            torch.randint(
                0,
                256,
                (num_experts, hidden, real_inter // 2),
                generator=gen,
                device=device,
            ).to(torch.uint8)
        )
        s2[:, :, : real_inter // 32].copy_(
            torch.randint(
                118,
                124,
                (num_experts, hidden, real_inter // 32),
                generator=gen,
                device=device,
            ).to(torch.uint8)
        )

    def _build_experts(trim: bool):
        moe_cfg = SimpleNamespace(
            num_experts=num_experts,
            num_local_experts=num_experts,
            experts_per_token=topk,
            hidden_dim=hidden,
            intermediate_size_per_partition=padded_inter,
            in_dtype=torch.bfloat16,
            swiglu_limit=7.0,
            has_bias=False,
            is_act_and_mul=True,
            activation=MoEActivation.SILU,
        )
        q_cfg = SimpleNamespace(
            gemm1_clamp_limit=7.0,
            gemm1_alpha=None,
            _w1=SimpleNamespace(scale=None),
            _w2=SimpleNamespace(scale=None),
        )
        experts = TileLangExperts.__new__(TileLangExperts)
        experts.moe_config = moe_cfg
        experts.quant_config = q_cfg
        experts._plan = None
        experts._is_zero_shard = False
        experts._tails = (None, None)
        experts._bases = (None, None)
        experts._codes_2bit = (None, None)
        experts._narrow = (None, None)
        experts._slot_cache = None
        experts._next_lookahead = None
        experts.fold_shared = False
        experts.combine_addend = None
        experts.defer_combine = False
        experts.deferred_combine = None
        layer = torch.nn.Module()
        layer.apply_router_weight_on_input = False
        layer._router_indices_dtype = torch.int64
        layer.register_parameter(
            "w13_weight", torch.nn.Parameter(w13.clone(), requires_grad=False)
        )
        layer.register_parameter(
            "w13_weight_scale", torch.nn.Parameter(s13.clone(), requires_grad=False)
        )
        layer.register_parameter(
            "w2_weight", torch.nn.Parameter(w2.clone(), requires_grad=False)
        )
        layer.register_parameter(
            "w2_weight_scale", torch.nn.Parameter(s2.clone(), requires_grad=False)
        )
        if trim:
            layer._real_intermediate_size = real_inter
        experts.process_weights_after_loading(layer)
        experts.quant_config.w1_scale = experts.quant_config._w1.scale
        experts.quant_config.w2_scale = experts.quant_config._w2.scale
        experts.declare_kernels()
        return experts, layer

    ref_experts, ref_layer = _build_experts(trim=False)
    opt_experts, opt_layer = _build_experts(trim=True)

    if expected_inter == 0:
        assert opt_experts._is_zero_shard
        assert opt_layer.w13_weight.numel() == 0
        assert opt_layer.w2_weight.numel() == 0
        assert opt_experts.workspace_shapes(
            rows, 0, hidden, topk, num_experts, num_experts, None, MoEActivation.SILU
        ) == ((0,), (1,), (rows, hidden))
    else:
        assert not opt_experts._is_zero_shard
        assert opt_experts._plan.intermediate == expected_inter
        assert (
            opt_layer.w13_weight.numel()
            < ref_layer.w13_weight.numel()
        )

    x = torch.randn((rows, hidden), generator=gen, device=device, dtype=torch.bfloat16)
    shared = torch.randn(
        (rows, hidden), generator=gen, device=device, dtype=torch.bfloat16
    )
    topk_ids = torch.stack(
        [
            torch.randperm(num_experts, generator=gen, device=device)[:topk]
            for _ in range(rows)
        ]
    ).to(torch.int64)
    topk_weights = (
        torch.rand((rows, topk), generator=gen, device=device, dtype=torch.float32)
        + 0.1
    ).contiguous()
    x_q = cast_mxfp8(x)

    def _run(experts, layer, *, fold: bool, defer: bool = False):
        experts.fold_shared = fold
        experts.combine_addend = shared if fold else None
        experts.defer_combine = defer
        experts.deferred_combine = None
        _, ws2_shape, out_shape = experts.workspace_shapes(
            rows,
            2 * expected_inter,
            hidden,
            topk,
            num_experts,
            num_experts,
            None,
            MoEActivation.SILU,
        )
        ws2 = torch.empty(
            ws2_shape,
            dtype=experts.workspace_dtype(experts.output_dtype),
            device=device,
        )
        out = torch.empty(out_shape, dtype=experts.output_dtype, device=device)
        with provide_mxfp8(x_q):
            experts.apply(
                out,
                x,
                layer.w13_weight,
                layer.w2_weight,
                topk_weights,
                topk_ids,
                MoEActivation.SILU,
                num_experts,
                None,
                None,
                None,
                None,
                ws2,
                None,
                False,
            )
        if defer:
            comb = experts.deferred_combine
            assert callable(comb)
            sliced = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
            mid = rows // 2
            if mid:
                comb(0, mid, sliced[:mid])
            comb(mid, rows, sliced[mid:])
            experts.fold_shared = False
            experts.combine_addend = None
            experts.defer_combine = False
            experts.deferred_combine = None
            return sliced
        experts.fold_shared = False
        experts.combine_addend = None
        return out

    out_ref = _run(ref_experts, ref_layer, fold=False)
    out_opt = _run(opt_experts, opt_layer, fold=False)
    assert torch.equal(out_opt, out_ref)

    out_ref_fold = _run(ref_experts, ref_layer, fold=True)
    out_opt_fold = _run(opt_experts, opt_layer, fold=True)
    assert torch.equal(out_opt_fold, out_ref_fold)

    out_ref_defer = _run(ref_experts, ref_layer, fold=True, defer=True)
    out_opt_defer = _run(opt_experts, opt_layer, fold=True, defer=True)
    assert torch.equal(out_opt_defer, out_ref_defer)


@pytest.mark.parametrize(
    ("padded_inter", "real_inter"),
    [
        (512, 256),  # TP5 rank 4 (tests 1024->512 gate_up split_override={} 0-ULP match)
        (320, 64),  # TP8 rank 7 (tests 640->128 gate_up and 320->64 down 0-ULP match)
    ],
)
@pytest.mark.parametrize("rows", [1, 16, 64, 192])
def test_shared_experts_trim_padded_moe_bit_exact(
    dist_init, padded_inter: int, real_inter: int, rows: int
) -> None:
    """Trimmed shared_experts block-32 FP8 projections must match untrimmed padded shards bit for bit."""
    if not _sm120_ready():
        pytest.skip("Requires SM120/SM121 GPU with TileLang")

    from spark_ds41.model import kernels
    from spark_ds41.model.moe import DeepseekV4MLP, DeepseekV4MoE
    from spark_ds41.model.quant_config import DeepseekV41FP8Config
    from spark_ds41.tilelang.linear import cast_mxfp8, provide_mxfp8

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(2900 + padded_inter + rows)
    hidden = 5120
    qcfg = DeepseekV41FP8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[32, 32],
    )

    w1 = torch.randint(
        0, 120, (real_inter, hidden), generator=gen, device=device, dtype=torch.uint8
    ).view(torch.float8_e4m3fn)
    w3 = torch.randint(
        0, 120, (real_inter, hidden), generator=gen, device=device, dtype=torch.uint8
    ).view(torch.float8_e4m3fn)
    sf1 = torch.randint(
        120,
        126,
        (real_inter // 32, hidden // 32),
        generator=gen,
        device=device,
        dtype=torch.uint8,
    ).view(torch.float8_e8m0fnu)
    sf3 = torch.randint(
        120,
        126,
        (real_inter // 32, hidden // 32),
        generator=gen,
        device=device,
        dtype=torch.uint8,
    ).view(torch.float8_e8m0fnu)
    wd = torch.randint(
        0, 120, (hidden, real_inter), generator=gen, device=device, dtype=torch.uint8
    ).view(torch.float8_e4m3fn)
    sfd = torch.randint(
        120,
        126,
        (hidden // 32, real_inter // 32),
        generator=gen,
        device=device,
        dtype=torch.uint8,
    ).view(torch.float8_e8m0fnu)

    def _make_shared(trim: bool) -> DeepseekV4MLP:
        mlp = DeepseekV4MLP(
            hidden_size=hidden,
            intermediate_size=padded_inter,
            hidden_act="silu",
            swiglu_limit=7.0,
            quant_config=qcfg,
            reduce_results=False,
            is_sequence_parallel=False,
            prefix="test.shared_experts",
        ).to(device)
        mlp.act_fn = kernels.shared_expert_activation(
            mlp.act_fn, padded_inter, mxfp8_output=True
        )
        mlp.gate_up_proj.tilelang_mxfp8_input = True
        mlp.down_proj.tilelang_mxfp8_input = True

        gu, dn = mlp.gate_up_proj, mlp.down_proj
        gu.weight.data.zero_()
        gu.weight_scale_inv.data.view(torch.uint8).zero_()
        gu.weight.data[:real_inter].copy_(w1)
        gu.weight.data[padded_inter : padded_inter + real_inter].copy_(w3)
        gu.weight_scale_inv.data[: real_inter // 32].copy_(sf1)
        gu.weight_scale_inv.data[
            padded_inter // 32 : (padded_inter + real_inter) // 32
        ].copy_(sf3)

        dn.weight.data.zero_()
        dn.weight_scale_inv.data.view(torch.uint8).zero_()
        dn.weight.data[:, :real_inter].copy_(wd)
        dn.weight_scale_inv.data[:, : real_inter // 32].copy_(sfd)

        # Simulate vLLM loader order: leaf linear process_weights_after_loading
        # packs tile-contiguous FP8 weights BEFORE model.process_weights_after_loading.
        gu.quant_method.process_weights_after_loading(gu)
        dn.quant_method.process_weights_after_loading(dn)

        if trim:
            holder = SimpleNamespace(
                use_mega_moe=False,
                use_sequence_parallel=False,
                _trimmed_padded_moe=False,
                padded_intermediate_per_rank=padded_inter,
                real_intermediate_per_rank=real_inter,
                shared_experts=mlp,
                n_shared_experts=1,
            )
            DeepseekV4MoE.trim_padded_moe(holder)
            assert gu.weight.shape == (2 * real_inter, hidden)
            assert dn.weight.shape == (hidden, real_inter)
            assert mlp.act_fn.width == real_inter

        gu.quant_method.declare_layer_kernels(gu)
        dn.quant_method.declare_layer_kernels(dn)
        mlp.act_fn.declare_kernels()
        return mlp

    ref_mlp = _make_shared(trim=False)
    opt_mlp = _make_shared(trim=True)

    x = torch.randn((rows, hidden), generator=gen, device=device, dtype=torch.bfloat16)
    x_q = cast_mxfp8(x)
    with provide_mxfp8(x_q):
        out_ref = ref_mlp(x)
        out_opt = opt_mlp(x)
    assert torch.equal(out_opt, out_ref)


def test_tp7_rank6_zero_ffn_shard_fast_skip_preserves_collectives_and_hooks(
    dist_init, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TP7 rank 6 (_zero_ffn_shard) must free shared weights, skip experts, fire hooks, and match collectives."""
    if not _sm120_ready():
        pytest.skip("Requires SM120/SM121 GPU with TileLang")

    import vllm.distributed as dist_mod
    from spark_ds41.model.moe import DeepseekV4MLP, DeepseekV4MoE
    from spark_ds41.model.quant_config import DeepseekV41FP8Config
    from spark_ds41.tilelang import columns, prepare

    prepare.declare(lambda: [prepare.call(columns.zero_packs_kernel)])
    device = torch.device("cuda")
    hidden = 256
    qcfg = DeepseekV41FP8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[32, 32],
    )
    mlp = DeepseekV4MLP(
        hidden_size=hidden,
        intermediate_size=384,
        hidden_act="silu",
        swiglu_limit=7.0,
        quant_config=qcfg,
        reduce_results=False,
        is_sequence_parallel=False,
        prefix="test.tp7_r6.shared",
    ).to(device)
    mlp.gate_up_proj.quant_method.process_weights_after_loading(mlp.gate_up_proj)
    mlp.down_proj.quant_method.process_weights_after_loading(mlp.down_proj)

    events: list[tuple[str, int]] = []

    def _boom(**_kw):
        raise AssertionError("experts runner must not execute on _zero_ffn_shard")

    fake_experts = SimpleNamespace(
        __call__=_boom,
        _l2_prefetch_pre_reduce_hook=lambda r: events.append(("l2_hook", r)),
        _sp_project_reduce_scatter_hook=None,
    )
    fake_moe = SimpleNamespace(
        use_mega_moe=False,
        use_sequence_parallel=False,
        _trimmed_padded_moe=False,
        _zero_ffn_shard=False,
        padded_intermediate_per_rank=384,
        real_intermediate_per_rank=0,
        shared_experts=mlp,
        n_shared_experts=1,
        hidden_size=hidden,
        tp_size=7,
        experts=fake_experts,
    )
    DeepseekV4MoE.trim_padded_moe(fake_moe)
    assert fake_moe._zero_ffn_shard is True
    assert mlp.gate_up_proj.weight.numel() == 0
    assert mlp.down_proj.weight.numel() == 0

    monkeypatch.setattr(
        dist_mod,
        "tensor_model_parallel_all_reduce",
        lambda t: (events.append(("all_reduce", int(t.shape[0]))), t + 2.0)[1],
    )
    x = torch.randn((5, hidden), device=device, dtype=torch.bfloat16)
    out = DeepseekV4MoE._forward_fused_moe(fake_moe, x)
    assert events == [("l2_hook", 5), ("all_reduce", 5)]
    assert torch.equal(out, torch.full_like(x, 2.0))

    # SP reduce-scatter hook path:
    events.clear()

    def _sp_hook(combine, rows, padded_rows, row_shape, dtype, dev, then):
        buf = torch.full((padded_rows, *row_shape), 9.0, dtype=dtype, device=dev)
        combine(0, rows, buf[:rows])
        combine(rows, padded_rows, buf[rows:])
        if then is not None:
            then()
        events.append(("sp_reduce", padded_rows))
        return buf[:2]

    fake_experts._sp_project_reduce_scatter_hook = _sp_hook
    sp_out = DeepseekV4MoE._forward_fused_moe(fake_moe, x, reduce_scatter_rows=7)
    assert events == [("l2_hook", 5), ("sp_reduce", 7)]
    assert sp_out.shape == (2, hidden)
    assert torch.count_nonzero(sp_out) == 0


def test_zero_head_attention_skips_dead_front_and_swa_writes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """0-head attention ranks (TP5 rank 4, TP6 ranks 4..5, TP7 ranks 4..6) must skip
    dead _front / SWA cache writes and local-only fused_wqa_wkv calls while keeping collectives matched."""
    import spark_ds41.model.attention as attn_mod
    from spark_ds41.model.attention import (
        DeepseekV4Attention,
        _PaddedMergedColumnParallelLinear,
    )

    calls: list[str] = []

    class FakeWQA(_PaddedMergedColumnParallelLinear):
        def __init__(self, tp_size: int):
            torch.nn.Module.__init__(self)
            self.tp_size = tp_size
            self.gather_output = tp_size > 1

        def forward(self, h):
            calls.append(f"wqa:{h.shape[0]}")
            return torch.zeros((h.shape[0], 2048), dtype=h.dtype, device=h.device), None

    fake_self = SimpleNamespace(
        _ready=True,
        n_local_heads=0,
        indexer=None,
        compressor=None,
        hidden_size=128,
        fused_wqa_wkv=FakeWQA(tp_size=7),
        swa_cache_layer=SimpleNamespace(prefix="test.swa"),
        _front=lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("_front must not run on 0-head pure-SWA layer")
        ),
        _cache_context_kv=lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("_cache_context_kv must not run on 0-head layer")
        ),
        forward_mqa=lambda q, kv, pos, out: (calls.append("mqa"), out)[1],
        _o_proj=lambda o, sp_rows=None: (
            calls.append(f"o_proj:{o.shape[0]}"),
            torch.zeros((o.shape[0], 128), dtype=o.dtype, device=o.device),
        )[1],
    )
    monkeypatch.setattr(
        attn_mod,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"test.swa": object()}),
    )

    # 1. Target decode (rows=8 <= DECODE_ROWS=64, tp_size=7): wqa runs for TP all_gather, _front skipped.
    h8 = torch.ones((8, 128), dtype=torch.bfloat16)
    pos8 = torch.arange(8)
    out8 = DeepseekV4Attention._forward(fake_self, pos8, h8)
    assert calls == ["wqa:8", "mqa", "o_proj:8"]
    assert out8.shape == (8, 128) and torch.count_nonzero(out8) == 0

    # 2. Target wide decode / non-SP prefill (rows=96 > DECODE_ROWS=64): wqa has no collective -> skipped!
    calls.clear()
    h96 = torch.ones((96, 128), dtype=torch.bfloat16)
    pos96 = torch.arange(96)
    out96 = DeepseekV4Attention._forward(fake_self, pos96, h96)
    assert calls == ["mqa", "o_proj:96"]
    assert out96.shape == (96, 128)

    # 3. DSpark draft layer (tp_size=1, rows=8): wqa has no collective -> skipped at all row counts!
    calls.clear()
    fake_self.fused_wqa_wkv = FakeWQA(tp_size=1)
    assert DeepseekV4Attention._skips_local_decode_wqa_wkv(fake_self) is True
    _ = DeepseekV4Attention._forward(fake_self, pos8, h8)
    assert calls == ["mqa", "o_proj:8"]


def test_water_filling_shard_placement_balances_weights_and_preserves_monotonic_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Per-layer water-filling shard placement must be a bijection per layer, identity on
    even TP, shared across draft attention layers, monotonic across equal-cost shards,
    and flatten peak per-rank weight RAM across TP3, TP5, TP6, TP7, and TP8."""
    from spark_ds41.model import placement as placement_mod
    from spark_ds41.model.placement import (
        attention_layer_permutation,
        compute_cluster_shard_plan,
        moe_layer_permutation,
    )

    hf = SimpleNamespace(
        num_hidden_layers=40,
        num_nextn_predict_layers=3,
        original_o_groups=8,
        o_groups=14,
        original_moe_intermediate_size=2304,
        moe_intermediate_size=2688,
    )

    # TP1, TP2, TP3 (no 0-head rank, uniform MoE), and TP4 keep identity placement
    # so TP3 preserves 0-ULP rank-order reduction and single-shape per-rank I-cache:
    for tp_size in (1, 2, 3, 4):
        ap, mp = compute_cluster_shard_plan(tp_size, 40, 3, 8, 2304)
        ident = tuple(range(tp_size))
        assert all(p == ident for p in ap)
        assert all(p == ident for p in mp)

    expected_min_savings_gib = {
        5: 0.65,
        6: 0.35,
        7: 0.95,
        8: 0.25,
    }
    for tp_size, min_saved_gib in expected_min_savings_gib.items():
        ap, mp = compute_cluster_shard_plan(tp_size, 40, 3, 8, 2304)
        assert len(ap) == 43 and len(mp) == 43
        # Draft attention layers 40..42 share one common permutation:
        assert ap[40] == ap[41] == ap[42]

        pad_g = ((8 + tp_size - 1) // tp_size) * tp_size
        g_per = pad_g // tp_size
        g_by_s = [max(0, min(8 - s * g_per, g_per)) for s in range(tp_size)]

        pad_m = ((2304 + tp_size * 64 - 1) // (tp_size * 64)) * (tp_size * 64)
        m_per = pad_m // tp_size
        m_by_s = [max(0, min(2304 - s * m_per, m_per)) for s in range(tp_size)]

        for perms, widths in ((ap, g_by_s), (mp, m_by_s)):
            for perm in perms:
                assert sorted(perm) == list(range(tp_size))
                # Equal-width nonzero shards appear in strictly ascending logical order
                # across ascending physical ranks (preserving rank-order FP32 sums):
                by_w: dict[int, list[int]] = {}
                for phys_r, log_s in enumerate(perm):
                    w = widths[log_s]
                    if w > 0:
                        by_w.setdefault(w, []).append(log_s)
                for seq in by_w.values():
                    assert seq == sorted(seq)

        mib_static = [
            43 * g_by_s[r] * 15.0 + 40 * m_by_s[r] * 0.2305 + 3 * m_by_s[r] * 0.080
            for r in range(tp_size)
        ]
        mib_balanced = [
            sum(g_by_s[ap[l][r]] for l in range(43)) * 15.0
            + sum(m_by_s[mp[l][r]] for l in range(40)) * 0.2305
            + sum(m_by_s[mp[40 + l][r]] for l in range(3)) * 0.080
            for r in range(tp_size)
        ]
        saved_gib = (max(mib_static) - max(mib_balanced)) / 1024.0
        spread_mib = max(mib_balanced) - min(mib_balanced)
        assert saved_gib >= min_saved_gib, (tp_size, saved_gib)
        assert spread_mib <= 95.0, (tp_size, spread_mib)
        # Sum of weights across all cluster ranks is invariant:
        assert abs(sum(mib_static) - sum(mib_balanced)) < 1e-6

    # Explicit disable (arg or predicate patch) cleanly restores identity placement:
    assert attention_layer_permutation(hf, 5, 7, balanced=False) == tuple(range(7))
    assert moe_layer_permutation(hf, 5, 7, balanced=False) == tuple(range(7))
    monkeypatch.setattr(placement_mod, "is_balanced_placement_enabled", lambda: False)
    assert attention_layer_permutation(hf, 5, 7) == tuple(range(7))
    assert moe_layer_permutation(hf, 5, 7) == tuple(range(7))


@pytest.mark.parametrize("tp_size", [5, 6, 7])
def test_permuted_zero_shard_placement_rank_order_sum_is_bit_exact(tp_size: int) -> None:
    """Monotonic 0-shard rotation on TP5, TP6, and TP7 must produce bit-identical
    FP32 rank-order sums across every layer 0..42."""
    from spark_ds41.model.placement import compute_cluster_shard_plan

    gen = torch.Generator().manual_seed(4100 + tp_size)
    ap, mp = compute_cluster_shard_plan(tp_size, 40, 3, 8, 2304)

    # 4 nonzero attention group partials + (tp_size - 4) zero partials:
    attn_partials = [
        torch.randn((8, 64), generator=gen, dtype=torch.bfloat16)
        if s < 4
        else torch.zeros((8, 64), dtype=torch.bfloat16)
        for s in range(tp_size)
    ]
    ref_sum = torch.zeros((8, 64), dtype=torch.float32)
    for p in attn_partials:
        ref_sum = ref_sum + p.float()
    ref_bf16 = ref_sum.to(torch.bfloat16)

    for perm in ap:
        rot_sum = torch.zeros((8, 64), dtype=torch.float32)
        for phys_r in range(tp_size):
            rot_sum = rot_sum + attn_partials[perm[phys_r]].float()
        assert torch.equal(rot_sum, ref_sum)
        assert torch.equal(rot_sum.to(torch.bfloat16), ref_bf16)

    if tp_size == 7:
        # 6 nonzero MoE partials + 1 zero partial:
        moe_partials = [
            torch.randn((8, 64), generator=gen, dtype=torch.bfloat16)
            if s < 6
            else torch.zeros((8, 64), dtype=torch.bfloat16)
            for s in range(tp_size)
        ]
        m_ref = torch.zeros((8, 64), dtype=torch.float32)
        for p in moe_partials:
            m_ref = m_ref + p.float()
        for perm in mp:
            m_rot = torch.zeros((8, 64), dtype=torch.float32)
            for phys_r in range(tp_size):
                m_rot = m_rot + moe_partials[perm[phys_r]].float()
            assert torch.equal(m_rot, m_ref)


def test_only_tp7_leaves_a_rank_without_experts() -> None:
    from spark_ds41.model.placement import last_shard_is_empty

    original, block = 2304, 64
    empty = []
    for tp_size in range(1, 9):
        padded = -(-original // (tp_size * block)) * block
        if last_shard_is_empty(original, padded, tp_size):
            empty.append(tp_size)
    assert empty == [7]


@pytest.mark.parametrize("rows", [205, 409, 768, 1024])
@pytest.mark.parametrize("some_rank_is_empty", [False, True])
def test_banded_exchange_is_off_on_every_rank_when_one_has_no_experts(
    monkeypatch: pytest.MonkeyPatch, some_rank_is_empty: bool, rows: int
) -> None:
    """The rank without experts exchanges slice by slice. If the others ran the banded
    exchange, the ranks would wait for different collectives."""
    from spark_ds41.model import sp_prefill
    from spark_ds41.tilelang import moe_experts

    monkeypatch.setattr(
        moe_experts,
        "_kernels",
        lambda: SimpleNamespace(default_moe_bands=lambda hidden: 4),
    )
    monkeypatch.setattr(
        sp_prefill, "can_project_exchange_banded_current", lambda *args: True
    )
    monkeypatch.setattr(moe_experts, "_provided_mxfp8", lambda hidden_states: None)
    ran = []
    experts = moe_experts.TileLangExperts.__new__(moe_experts.TileLangExperts)
    experts._some_rank_has_no_experts = some_rank_is_empty
    experts._tails = experts._bases = experts._codes_2bit = experts._narrow = (None, None)
    experts.quant_config = SimpleNamespace(w1_scale=None, w2_scale=None)
    experts.defer_combine = experts.fold_shared = True
    experts.combine_addend = torch.zeros(1)
    experts._plan = SimpleNamespace(
        has_decode_1bit=True,  # never a reason against the bands: it needs the whole output
        decode_w13_1bit=object(),
        can_run_banded=lambda rows, bands: True,
        run_banded=lambda *args, **kwargs: ran.append("banded"),
        run=lambda *args, **kwargs: ran.append("slices"),
    )
    hidden, topk = 256, 8
    output = torch.zeros(rows, hidden, dtype=torch.bfloat16)
    experts.apply(
        output=output,
        hidden_states=torch.zeros_like(output),
        w1=None,
        w2=None,
        topk_weights=torch.zeros(rows, topk),
        topk_ids=torch.zeros(rows, topk, dtype=torch.int32),
        activation=None,
        global_num_experts=1,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=None,
        workspace2=torch.zeros(16),
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )
    assert ran == (["slices"] if some_rank_is_empty else ["banded"])


def test_attention_some_rank_has_no_heads_matches_tp_1_through_8() -> None:
    """o_groups = 8 leaves at least one zero-head rank on TP5, TP6, and TP7 only;
    every rank on those shapes must agree so active ranks do not enter one-shot
    direct_roce while zero-head ranks fall through to DirectMesh all_reduce."""
    import math
    from spark_ds41.model.placement import last_shard_is_empty

    orig_groups = 8
    empty_tps = []
    for tp_size in range(1, 9):
        padded_per_rank = math.ceil(orig_groups / tp_size)
        if tp_size > 1 and last_shard_is_empty(orig_groups, padded_per_rank, tp_size):
            empty_tps.append(tp_size)
    assert empty_tps == [5, 6, 7]


def test_chunked_uint8_image_rescale_is_zero_ulp_identical() -> None:
    """4096-row sliced uint8 -> float32 -> bfloat16 image rescaling must match
    the full-tensor expression bit-for-bit across all 256 uint8 values and multi-chunk rows."""
    torch.manual_seed(41)
    patches = torch.randint(0, 256, (9001, 768), dtype=torch.uint8)
    patches[:256, 0] = torch.arange(256, dtype=torch.uint8)
    expected = ((patches.to(torch.float32) / 255.0 - 0.5) / 0.5).to(torch.bfloat16)

    flat = patches.reshape(-1, patches.shape[-1])
    actual = torch.empty(patches.shape, dtype=torch.bfloat16)
    out_flat = actual.reshape(-1, patches.shape[-1])
    for start in range(0, flat.shape[0], 4096):
        stop = min(start + 4096, flat.shape[0])
        out_flat[start:stop].copy_(
            ((flat[start:stop].to(torch.float32) / 255.0 - 0.5) / 0.5).to(
                torch.bfloat16
            )
        )
    assert torch.equal(actual.view(torch.uint16), expected.view(torch.uint16))
