# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Start from the prepared expert files without reading the checkpoint's experts."""

from __future__ import annotations

import logging
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

import torch

from .cache import (
    ExpertPackMeta,
    read_and_validate_pack_header,
    select_spot_check_experts,
    verify_spot_experts,
)

logger = logging.getLogger("vllm." + __name__)

_PARAMS = {
    ("w1", "weight"): "w13_weight",
    ("w3", "weight"): "w13_weight",
    ("w2", "weight"): "w2_weight",
    ("w1", "scale"): "w13_weight_scale",
    ("w3", "scale"): "w13_weight_scale",
    ("w2", "scale"): "w2_weight_scale",
}


def adopt_prepared_layers(
    layers: Sequence[tuple[str, torch.nn.Module]],
    weight_map: Mapping[str, str],
    read: Callable[[frozenset[str]], Iterable[tuple[str, torch.Tensor]]],
) -> frozenset[str]:
    """Give ``layers`` their prepared expert files, if every file is good.

    ``layers`` are ``(checkpoint prefix of the experts, routed experts module)`` in the
    order they run, on the meta device and with their ``slot_cache_config``. ``read``
    yields the named checkpoint tensors. Each file's header must describe this
    checkpoint and layout, and four of its experts are prepared again from the
    checkpoint and compared byte for byte, as a load of all the experts does.

    Returns the names of the checkpoint tensors that need no reading. It is all the
    layers or none: the pool numbers its layers in the order they register, and a layer
    whose file is not good registers only when its last expert has been read. Then, and
    without files, the load goes on as if this had not been called.
    """
    from spark_ds41.direct_io.weight_transfer import flush_weight_transfers
    from spark_ds41.tilelang.moe_experts import experts_plan
    from vllm.model_executor.model_loader.reload.layerwise import (
        _get_original_loader,
        _process_loaded_layer,
        get_layerwise_info,
    )

    checks = []
    for prefix, routed in layers:
        config = getattr(routed, "slot_cache_config", None)
        if config is None or not routed.w13_weight.is_meta:
            return frozenset()
        if not Path(config["pack_path"]).exists():
            return frozenset()
        plan = experts_plan(
            routed,
            routed.moe_config.experts_per_token,
            swiglu_limit=routed.moe_config.swiglu_limit,
            out_dtype=torch.float32,
            global_pool=config["global_pool"],
        )
        meta = ExpertPackMeta.from_plan(plan)
        ok, reason, _ = read_and_validate_pack_header(
            config["pack_path"], meta, checkpoint_key=config["checkpoint_key"]
        )
        if not ok:
            logger.warning(
                "Prepared expert file %s does not fit (%s): reading all experts",
                config["pack_path"],
                reason,
            )
            return frozenset()
        # A load of all the experts must compare the same ones: a file that fails here
        # on the random one could pass there on another.
        if config.get("spot_check_seed") is None:
            config["spot_check_seed"] = random.getrandbits(32)
        experts = select_spot_check_experts(
            meta.num_experts, seed=config["spot_check_seed"]
        )
        names = {
            f"{prefix}.{expert}.{shard}.{kind}": (row, shard, param)
            for row, expert in enumerate(experts)
            for (shard, kind), param in _PARAMS.items()
        }
        if any(name not in weight_map for name in names):
            return frozenset()
        checks.append((prefix, routed, config, plan, meta, experts, names))
    if not checks:
        return frozenset()

    tensors = dict(read(frozenset(n for *_, names in checks for n in names)))
    buffers: dict[tuple, torch.nn.Parameter] = {}
    for prefix, routed, config, plan, meta, experts, names in checks:
        # The layer's own loaders cut each tensor to this rank's part.
        rows = {}
        for param_name in dict.fromkeys(_PARAMS.values()):
            param = getattr(routed, param_name)
            shape = (len(experts), *param.shape[1:])
            key = (param_name, shape)
            if key not in buffers:
                buffers[key] = torch.nn.Parameter(
                    torch.zeros(shape, dtype=param.dtype, device="cuda"),
                    requires_grad=False,
                )
                if hasattr(param, "quant_method"):
                    buffers[key].quant_method = param.quant_method
            rows[param_name] = buffers[key]
        for name, (row, shard, param_name) in names.items():
            tensor = tensors[name]
            if tensor.dtype == torch.float8_e8m0fnu:
                tensor = tensor.view(torch.uint8)
            if not _get_original_loader(getattr(routed, param_name))(
                rows[param_name],
                tensor,
                f"{prefix}.{param_name}",
                shard_id=shard,
                expert_id=row,
                return_success=True,
            ):
                flush_weight_transfers()
                return frozenset()
        flush_weight_transfers()
        ok, reason, _ = verify_spot_experts(
            config["pack_path"],
            meta,
            plan,
            rows["w13_weight"].data,
            rows["w13_weight_scale"].data,
            rows["w2_weight"].data,
            rows["w2_weight_scale"].data,
            checkpoint_key=config["checkpoint_key"],
            experts=experts,
        )
        if not ok:
            logger.warning(
                "Prepared expert file %s failed its check (%s): reading all experts",
                config["pack_path"],
                reason,
            )
            return frozenset()

    for _, routed, config, _, _, experts, _ in checks:
        config["checked_experts"] = experts
        for param_name in dict.fromkeys(_PARAMS.values()):
            param = getattr(routed, param_name)
            param.weight_loader = _get_original_loader(param)
        _process_loaded_layer(routed, get_layerwise_info(routed))
    prefixes = tuple(f"{prefix}." for prefix, *_ in checks)
    unread = frozenset(name for name in weight_map if name.startswith(prefixes))
    logger.info(
        "Prepared expert files of %d layers are good (%d experts compared with the "
        "checkpoint): %d expert tensors stay unread",
        len(checks),
        sum(len(experts) for *_, experts, _ in checks),
        len(unread),
    )
    return unread
