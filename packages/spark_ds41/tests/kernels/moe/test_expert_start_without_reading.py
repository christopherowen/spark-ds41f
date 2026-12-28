# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A start with good prepared expert files reads the compared experts only."""

import pytest
import torch

from spark_ds41.expert_slots import (
    PACK_HEADER_BYTES,
    ExpertDiskCache,
    ExpertPackMeta,
    GlobalExpertSlotPool,
)
from spark_ds41.expert_slots.prepared import adopt_prepared_layers
from spark_ds41.tilelang.moe import MoeExpertsV41Plan

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

EXPERTS, SLOTS, TOPK, HIDDEN, INTER, LAYERS = 16, 24, 3, 256, 128, 3


def _checkpoint(layers=LAYERS):
    gen = torch.Generator().manual_seed(31)
    tensors = {}
    for layer in range(layers):
        for expert in range(EXPERTS):
            for shard, (rows, cols) in {
                "w1": (INTER, HIDDEN),
                "w2": (HIDDEN, INTER),
                "w3": (INTER, HIDDEN),
            }.items():
                name = f"layers.{layer}.ffn.experts.{expert}.{shard}"
                tensors[f"{name}.weight"] = torch.randint(
                    0, 256, (rows, cols // 2), dtype=torch.uint8, generator=gen
                )
                tensors[f"{name}.scale"] = torch.randint(
                    118, 124, (rows, cols // 32), dtype=torch.uint8, generator=gen
                ).view(torch.float8_e8m0fnu)
    return tensors


class _Start:
    """The expert layers of one engine start, as the model configures them."""

    def __init__(self, cache_dir, monkeypatch):
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.config import (
            FusedMoEConfig,
            FusedMoEParallelConfig,
            RoutingMethodType,
        )
        from spark_ds41 import cluster_features
        from spark_ds41.model.quant_config import SparkMxfp4MoEMethod

        monkeypatch.setattr(
            cluster_features,
            "_CONFIGURED_EXPERT_OFFLOAD",
            cluster_features.ExpertOffloadConfig(slots=8, global_slots=SLOTS),
        )
        config = FusedMoEConfig(
            num_experts=EXPERTS,
            experts_per_token=TOPK,
            hidden_dim=HIDDEN,
            intermediate_size=INTER,
            num_local_experts=EXPERTS,
            num_logical_experts=EXPERTS,
            activation=MoEActivation.SILU,
            device="cuda",
            routing_method=RoutingMethodType.DeepseekV4,
            moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
            in_dtype=torch.bfloat16,
            moe_backend="tilelang",
            has_bias=False,
            swiglu_limit=7.0,
        )
        plan = MoeExpertsV41Plan(
            EXPERTS, TOPK, HIDDEN, INTER, num_slots=SLOTS, slot_map=True
        )
        self.disk_cache = ExpertDiskCache(cache_dir, chunk_experts=4)
        self.pool = GlobalExpertSlotPool(
            ExpertPackMeta.from_plan(plan),
            total_slots=SLOTS,
            half_life_steps=16.0,
            prefill_protect_rows=8,
            allocate_on_init=False,
            defer_allocation=True,
        )
        self.layers = []
        for i in range(LAYERS):
            layer = torch.nn.Module()
            layer.layer_name = f"model.layers.{i}.ffn.experts.routed_experts"
            layer.apply_router_weight_on_input = False
            layer.activation = MoEActivation.SILU
            layer.moe_config = config
            layer.global_num_experts = EXPERTS
            layer.expert_map = None
            layer._expert_routing_tables = lambda: None
            layer.e_score_correction_bias = None
            layer.slot_cache_config = {
                "global_pool": self.pool,
                "pack_path": str(cache_dir / f"layer_{i:03d}.bin"),
                "initial_experts": range(5),
                "initial_slot_count": 5,
                "disk_cache": self.disk_cache,
                "checkpoint_key": f"test:local:tp1:r0:layer{i}",
                "background_write": True,
            }
            layer.quant_method = SparkMxfp4MoEMethod.create(config)
            with torch.device("cuda"):
                layer.quant_method.create_weights(
                    layer,
                    num_experts=EXPERTS,
                    hidden_size=HIDDEN,
                    intermediate_size_per_partition=INTER,
                    params_dtype=torch.bfloat16,
                    weight_loader=self._load,
                )
            assert layer.w13_weight.is_meta
            self.layers.append(layer)

    @staticmethod
    def _load(param, loaded, weight_name, shard_id, expert_id, return_success=False):
        rows = param.data[expert_id]
        if shard_id in ("w1", "w3"):
            rows = rows.narrow(0, 0 if shard_id == "w1" else INTER, INTER)
        rows.copy_(loaded)
        return True if return_success else None

    def adopt(self, tensors):
        self.read = []

        def read(names):
            self.read.extend(names)
            return ((name, tensors[name]) for name in names)

        return adopt_prepared_layers(
            [(f"layers.{i}.ffn.experts", x) for i, x in enumerate(self.layers)],
            dict.fromkeys(tensors, "model.safetensors"),
            read,
        )

    def load(self, tensors, unread=frozenset()):
        for name, tensor in tensors.items():
            if name in unread:
                continue
            _, layer, _, _, expert, shard, kind = name.split(".")
            param = ("w2" if shard == "w2" else "w13") + "_weight"
            param += "_scale" if kind == "scale" else ""
            tensor = tensor.view(torch.uint8)
            target = getattr(self.layers[int(layer)], param)
            target.weight_loader(
                target, tensor, param, shard_id=shard, expert_id=int(expert)
            )
        return self.disk_cache.loading_done(timeout=30.0)

    def close(self):
        self.pool.close()
        self.disk_cache.close()


@pytest.fixture
def start(tmp_path, monkeypatch):
    starts = []

    def make():
        starts.append(_Start(tmp_path, monkeypatch))
        return starts[-1]

    yield make
    for each in starts:
        each.close()


def _files(tmp_path):
    return [(tmp_path / f"layer_{i:03d}.bin").read_bytes() for i in range(LAYERS)]


def test_the_first_start_reads_everything_and_the_next_only_what_it_compares(
    start, tmp_path
):
    tensors = _checkpoint()
    first = start()
    assert first.adopt(tensors) == frozenset()
    assert first.read == []
    assert first.load(tensors)["background_writes_completed"] == LAYERS
    files = _files(tmp_path)

    second = start()
    unread = second.adopt(tensors)
    assert unread == frozenset(tensors)
    assert len(second.read) == LAYERS * 4 * 6
    stats = second.load(tensors, unread)
    assert stats["cached_starts"] == stats["spot_checks_passed"] == LAYERS
    assert stats["prepared_experts_total"] == LAYERS * 4
    assert stats["rebuilds"] == 0
    assert _files(tmp_path) == files
    # The pool numbers its layers in the order they run.
    assert [str(v.pack_path) for v in second.pool.views] == [
        x.slot_cache_config["pack_path"] for x in second.layers
    ]
    for one, two in zip(first.pool.views, second.pool.views):
        assert one._deferred_preload_experts == two._deferred_preload_experts
    from vllm.model_executor.model_loader.reload.layerwise import (
        finalize_layerwise_processing,
    )

    model = torch.nn.ModuleList(second.layers)
    finalize_layerwise_processing(model, None)
    assert second.disk_cache.stats()["cached_starts"] == LAYERS
    for layer in second.layers:
        assert layer._already_called_process_weights_after_loading is True
        assert not layer.w13_weight.is_meta


def test_a_changed_byte_makes_the_start_read_everything_and_rebuild_the_file(
    start, tmp_path
):
    tensors = _checkpoint()
    first = start()
    first.load(tensors)
    files = _files(tmp_path)

    second = start()
    config = second.layers[1].slot_cache_config
    config["spot_check_seed"] = 5
    from spark_ds41.expert_slots import select_spot_check_experts

    drawn = select_spot_check_experts(EXPERTS, seed=5)[2]
    stride = first.pool.views[1].meta.expert_stride
    path = tmp_path / "layer_001.bin"
    with open(path, "r+b") as file:
        file.seek(PACK_HEADER_BYTES + drawn * stride + 7)
        byte = file.read(1)
        file.seek(-1, 1)
        file.write(bytes([byte[0] ^ 1]))

    assert second.adopt(tensors) == frozenset()
    assert second.pool.views == []
    assert all(layer.w13_weight.is_meta for layer in second.layers)
    stats = second.load(tensors)
    assert stats["rebuilds"] == stats["spot_checks_failed"] == 1
    assert stats["cached_starts"] == LAYERS - 1
    assert _files(tmp_path) == files


def test_the_drawn_expert_stays_the_same_for_the_load_that_follows(start):
    tensors = _checkpoint()
    start().load(tensors)
    second = start()
    second.adopt(tensors)
    for layer in second.layers:
        config = layer.slot_cache_config
        assert isinstance(config["spot_check_seed"], int)
        assert config["checked_experts"][2] in range(2, EXPERTS - 1)


@pytest.mark.parametrize("fault", ["missing file", "other checkpoint", "missing name"])
def test_a_start_that_cannot_use_every_file_uses_none(start, tmp_path, fault):
    tensors = _checkpoint()
    start().load(tensors)
    second = start()
    if fault == "missing file":
        (tmp_path / "layer_002.bin").unlink()
    elif fault == "other checkpoint":
        second.layers[2].slot_cache_config["checkpoint_key"] = "another"
    else:
        del tensors["layers.2.ffn.experts.0.w1.scale"]
    assert second.adopt(tensors) == frozenset()
    assert second.read == []
    assert second.pool.views == []
