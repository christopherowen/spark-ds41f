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
