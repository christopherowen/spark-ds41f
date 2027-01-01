# SPDX-License-Identifier: Apache-2.0
"""Structured per-cluster feature resolution from ``vllm_config.additional_config``.

Per-shape and per-cluster features are passed into vLLM via ``--additional-config``
(``vllm_config.additional_config``). A setting is here when clusters have to differ
in it, or while a new feature is still being tested. Everything else has one path,
which no setting turns off: ``_SETTLED`` lists the former settings and the value each
path has.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import os
import sys
from typing import Any

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})

_ACTIVE_ADDITIONAL_CONFIG: dict[str, Any] | None = None
_CONFIGURED_EXPERT_OFFLOAD: ExpertOffloadConfig | None = None
_CONFIGURED_CHUNK_SIZES: ChunkSizes | None = None


def _parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    raw = str(value).strip().lower()
    if raw in _TRUTHY:
        return True
    if raw in _FALSY:
        return False
    return default


def _current_vllm_config_or_none() -> Any:
    try:
        from vllm.config import get_current_vllm_config_or_none

        return get_current_vllm_config_or_none()
    except Exception:  # noqa: BLE001
        return None


def get_additional_config(vllm_config: Any = None) -> dict[str, Any]:
    """Return ``additional_config`` mapping for ``vllm_config`` (or active config)."""
    if vllm_config is not None:
        raw = getattr(vllm_config, "additional_config", None)
        return dict(raw) if isinstance(raw, Mapping) else {}
    cur = _current_vllm_config_or_none()
    if cur is not None:
        raw = getattr(cur, "additional_config", None)
        if isinstance(raw, Mapping):
            return dict(raw)
    if _ACTIVE_ADDITIONAL_CONFIG is not None:
        return dict(_ACTIVE_ADDITIONAL_CONFIG)
    return {}


# Former settings, and the only value each has now. Images before this one read them, so
# the recipes still render them; a profile that asks for another value asks for a path
# that is gone, and is refused rather than served some other way.
_SETTLED: dict[str, Any] = {
    "ced.prefix_extend": True,
    "draft_quantization": True,
    "expert_offload.global_pool": True,
    "expert_offload.static_slots": 0,
    "expert_offload.half_life": 128,
    "expert_offload.hotlist": "multidomain",
    "expert_offload.hotlist_mode": "pure",
    "expert_offload.lookahead": True,
    "expert_offload.lookahead_cap": 2,
    "expert_offload.lookahead_topk": 4,
    "expert_offload.lru_window_frac": 0.5,
    "expert_offload.slot_memory": "device",
    "expert_offload.prefill_next_use": True,
    "l2_prefetch.enabled": True,
    "l2_prefetch.grid": 4,
    "scheduler.idle_burst_coalesce_ms": 20,
    "scheduler.idle_burst_quiet_ms": 0.4,
    "scheduler.late_admission_layer": 30,
    "scheduler.prefill_layer_segments.enabled": True,
    "scheduler.prefill_layer_segments.max_interleave_steps": 1,
    "sink.enabled": True,
    "sink.rejection": True,
    "sink.column": 2455,
    "sink.threshold": 5_000,
    "sink.max_retries": 3,
    "sink.low_threshold": None,
    "sink.bos_cos_threshold": 0.7,
}


def refuse_other_paths(vllm_config: Any = None) -> None:
    """Refuse a profile whose former settings ask for anything but the one path left."""
    add_cfg = get_additional_config(vllm_config)
    for name, only in _SETTLED.items():
        value: Any = add_cfg
        for part in name.split("."):
            value = value.get(part) if isinstance(value, Mapping) else None
        if value is not None and value != only:
            raise ValueError(
                f"additional_config {name} is {value!r}, and this runtime only has {only!r}: "
                "drop the setting, or run the image that profile was written for"
            )


# Up to candidate-91 r14 one Spark fitted a drafted row's price to step times and the recipe's
# price, 0.38, was where that fit began. Now the recipe's price is the price, and twice too
# high a one drops drafts that pay, so a profile from before is refused.
MOST_DRIVE_ROW_COST = 0.3


def refuse_fitted_row_cost(vllm_config: Any = None) -> None:
    """Refuse a row price that was meant as the start of the former fit (one Spark, experts in slots)."""
    parallel = getattr(vllm_config, "parallel_config", None)
    if int(getattr(parallel, "tensor_parallel_size", 1) or 1) != 1:
        return
    if not get_expert_offload_config(vllm_config).enabled:
        return
    speculative = getattr(vllm_config, "speculative_config", None)
    price = getattr(speculative, "adaptive_verification_row_cost", None)
    if price is not None and price > MOST_DRIVE_ROW_COST:
        raise ValueError(
            f"speculative adaptive_verification_row_cost is {price!r}: with experts in slots on "
            "one Spark it is the price of a drafted row now, no longer the start of a fit. Set "
            "0.2, or run the image that profile was written for"
        )


def get_display_carveout_weights(vllm_config: Any = None) -> bool | None:
    """Return explicit ``display_carveout_weights`` from ``additional_config``, or ``None``."""
    add_cfg = get_additional_config(vllm_config)
    if (
        "display_carveout_weights" in add_cfg
        and add_cfg["display_carveout_weights"] is not None
    ):
        return _parse_bool(add_cfg["display_carveout_weights"], False)
    return None


def get_memory_guard_bytes(vllm_config: Any = None) -> int:
    """What the host's guard keeps available while the engine serves (``host.memguard_gib``).

    Below it the guard stops the engine. 3 GiB, the largest of our profiles, if nothing says so.
    """
    return int(get_additional_config(vllm_config).get("memguard_gib") or 3) << 30


LATE_ADMISSION_LAYER = 30


def get_late_admission_layer(vllm_config: Any = None) -> int:
    """The decoder layer whose start admits the next step's requests.

    ``-1`` without async scheduling and for a model without that layer.
    """
    text_config = getattr(
        getattr(vllm_config, "model_config", None), "hf_text_config", None
    )
    layers = getattr(text_config, "num_hidden_layers", None)
    if not isinstance(layers, int) or layers <= LATE_ADMISSION_LAYER:
        return -1
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if getattr(scheduler_config, "async_scheduling", None) is False:
        return -1
    return LATE_ADMISSION_LAYER


@dataclass(frozen=True, slots=True)
class PrefillLayerSegmentsConfig:
    """How a long prefill pauses between layers for the requests beside it."""

    min_tokens: int = 4096
    boundaries: tuple[int, ...] = (2, 5, 8, 11, 14, 17, 20)
    # The longest chunk that pauses, and the longest beside decodes: a paused chunk holds
    # about 0.2 MiB of GPU memory per token. 0: every chunk may.
    max_tokens: int = 0


# A long chunk's memory goes by steps of so many tokens.
LONG_CHUNK_GRID = 4096
# So many tokens more than a usual chunk may a prompt's last one have. With 28,672 beside a usual
# chunk of 32,768 each expert slot that gives its memory is still worth it.
LONG_CHUNK_MORE = 7 * LONG_CHUNK_GRID
# What each of them needs while the chunk runs, for hidden states, buffers and scratch. Measured
# on one Spark: 679 slots of 17.5 MB for 28,672 tokens (experiments/2026-12-28-prompt-buffers).
LONG_CHUNK_TOKEN_BYTES = 414_720
# Of these the rows of the Engram tables, which are read while the chunk before it runs: 24 rows of
# 264 bytes a token.
LONG_CHUNK_EARLY_BYTES = 24 * 264


@dataclass(frozen=True, slots=True)
class ChunkSizes:
    """How many tokens of a prompt one step takes.

    A usual chunk is as long as ``long_prefill_token_threshold``. On one Spark whose expert slots
    give their memory to long prompts (``prefill_memory_slots``), the last chunk of a prompt that is
    alone in the engine is longer if that saves a chunk: each layer's experts are then read, and its
    weights passed over, once less. ``make_room_for_long_chunks`` gives the step the budget."""

    usual: int = 0
    long: int = 0  # 0: every chunk is a usual one
    usual_rows: int = 0  # the largest step but for long chunks: a chunk and the decodes beside it
    most_rows: int = 0

    def row_marks(self) -> tuple[int, ...]:
        """The rows of a usual step, and those of longer ones in steps of the grid. A buffer
        with a row for every token has the memory of the first of them that a step fits in."""
        return (*range(self.usual_rows, self.most_rows, LONG_CHUNK_GRID), self.most_rows)

    def leaves_a_rest(self, done: int, left: int) -> bool:
        """Whether a chunk that ends where it always does leaves a part of a prompt with ``done``
        tokens done and ``left`` to go."""
        return self.usual - done % self.usual < left

    def next_chunk(self, done: int, left: int, *, alone: bool) -> int:
        """The tokens of the prompt's next chunk, for a worker that prepares it before the
        scheduler has chosen. A chunk that others or the KV cache hold back is shorter."""
        if self.long and alone:
            return min(left, self.long - done % LONG_CHUNK_GRID)
        return min(left, self.usual - done % self.usual)


def get_chunk_sizes(vllm_config: Any = None) -> ChunkSizes:
    config = vllm_config if vllm_config is not None else _current_vllm_config_or_none()
    scheduler = getattr(config, "scheduler_config", None)
    if scheduler is None:
        return _CONFIGURED_CHUNK_SIZES or ChunkSizes()
    most = int(getattr(scheduler, "max_num_batched_tokens", 0) or 0)
    usual = int(getattr(scheduler, "long_prefill_token_threshold", 0) or 0)
    decodes = getattr(config, "max_decode_rows", None)
    if (
        usual <= 0
        or not isinstance(decodes, int)
        or getattr(scheduler, "align_prefill_chunks", False) is not True
    ):
        return ChunkSizes(usual_rows=most, most_rows=most)
    long = (most - decodes) // LONG_CHUNK_GRID * LONG_CHUNK_GRID
    if long < usual + LONG_CHUNK_GRID or not _takes_long_chunks(config):
        return ChunkSizes(usual=usual, usual_rows=most, most_rows=most)
    return ChunkSizes(usual=usual, long=long, usual_rows=usual + decodes, most_rows=most)


def _takes_long_chunks(vllm_config: Any) -> bool:
    """One Spark reads most experts of a layer again for each chunk. Two hold three of four, and
    the slots that a long chunk takes cost more than the chunk it saves: 38,401 tokens took 6.9
    instead of 6.5 s, and the text after them came a fifth slower."""
    parallel = getattr(vllm_config, "parallel_config", None)
    if int(getattr(parallel, "tensor_parallel_size", 1) or 1) != 1:
        return False
    raw = get_additional_config(vllm_config).get("expert_offload")
    return isinstance(raw, Mapping) and _expert_offload_from_mapping(raw).prefill_memory_slots > 0


def _configure_chunk_sizes(vllm_config: Any) -> None:
    """Apply the same KV bound in the config builder and each engine process."""
    global _CONFIGURED_CHUNK_SIZES
    sizes = get_chunk_sizes(vllm_config)
    if sizes.long:
        # The direct loader runs with VLLM_PLUGINS empty. Registration alone
        # would count a long chunk for each concurrent batch at KV planning.
        from spark_ds41.scheduler.long_chunks import install_in_flight_limit

        install_in_flight_limit()
    _CONFIGURED_CHUNK_SIZES = sizes


def make_room_for_long_chunks(vllm_config: Any) -> None:
    """Raise the step budget by what the longest last chunk has more than a usual one, on one
    Spark whose expert slots give their memory to long prompts. The profile's budget is that of a usual
    chunk and the decodes beside it. Before vLLM derives anything from the budget."""
    if not _takes_long_chunks(vllm_config):
        return
    scheduler = vllm_config.scheduler_config
    usual = int(scheduler.long_prefill_token_threshold or 0)
    budget = int(scheduler.max_num_batched_tokens)
    if usual <= 0 or budget >= usual + LONG_CHUNK_MORE:
        return
    decodes = max(budget - usual, int(vllm_config.max_decode_rows))
    scheduler.max_num_batched_tokens = usual + LONG_CHUNK_MORE + decodes
    if scheduler.max_num_scheduled_tokens == budget:
        scheduler.max_num_scheduled_tokens = scheduler.max_num_batched_tokens
    _configure_chunk_sizes(vllm_config)


_PREFILL_LAYER_SEGMENTS_KEYS = frozenset(
    {"enabled", "min_tokens", "max_tokens", "boundaries", "max_interleave_steps"}
)


def _require_strict_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean, got {value!r}")
    return value


def _require_strict_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _last_prefill_pause_layer(vllm_config: Any) -> int:
    """The last layer a prefill can pause before: the model's candidate source layer."""
    config = vllm_config if vllm_config is not None else _current_vllm_config_or_none()
    text_config = getattr(getattr(config, "model_config", None), "hf_text_config", None)
    layer = getattr(text_config, "candidate_source_layer_id", None)
    return layer if isinstance(layer, int) else 20


def get_prefill_layer_segments_config(
    vllm_config: Any = None,
) -> PrefillLayerSegmentsConfig:
    """Resolve and strictly validate ``additional_config['scheduler']['prefill_layer_segments']``."""
    sched_cfg = get_additional_config(vllm_config).get("scheduler")
    if sched_cfg is None:
        return PrefillLayerSegmentsConfig()
    if not isinstance(sched_cfg, Mapping):
        raise ValueError(
            f"additional_config['scheduler'] must be a mapping, got {type(sched_cfg).__name__}"
        )
    raw = sched_cfg.get("prefill_layer_segments")
    if raw is None:
        return PrefillLayerSegmentsConfig()
    if not isinstance(raw, Mapping):
        raise ValueError(
            "scheduler.prefill_layer_segments must be a mapping, "
            f"got {type(raw).__name__}"
        )
    unknown = sorted(set(raw) - _PREFILL_LAYER_SEGMENTS_KEYS)
    if unknown:
        raise ValueError(
            "scheduler.prefill_layer_segments has unsupported keys: "
            + ", ".join(unknown)
        )
    defaults = PrefillLayerSegmentsConfig()
    min_tokens = (
        defaults.min_tokens
        if raw.get("min_tokens") is None
        else _require_strict_positive_int(
            raw["min_tokens"], "scheduler.prefill_layer_segments.min_tokens"
        )
    )
    max_tokens = (
        defaults.max_tokens
        if raw.get("max_tokens") is None
        else _require_strict_positive_int(
            raw["max_tokens"], "scheduler.prefill_layer_segments.max_tokens"
        )
    )
    if 0 < max_tokens < min_tokens:
        raise ValueError(
            "scheduler.prefill_layer_segments.max_tokens must not be below min_tokens "
            f"({min_tokens}), got {max_tokens}"
        )
    if raw.get("boundaries") is None:
        boundaries = defaults.boundaries
    else:
        raw_boundaries = raw["boundaries"]
        if not isinstance(raw_boundaries, (list, tuple)) or len(raw_boundaries) == 0:
            raise ValueError(
                "scheduler.prefill_layer_segments.boundaries must be a non-empty "
                f"sequence of strictly increasing positive integers, got {raw_boundaries!r}"
            )
        parsed: list[int] = []
        for idx, item in enumerate(raw_boundaries):
            val = _require_strict_positive_int(
                item, f"scheduler.prefill_layer_segments.boundaries[{idx}]"
            )
            if parsed and val <= parsed[-1]:
                raise ValueError(
                    "scheduler.prefill_layer_segments.boundaries must be strictly "
                    f"increasing positive integers, got {raw_boundaries!r}"
                )
            parsed.append(val)
        last = _last_prefill_pause_layer(vllm_config)
        if parsed[-1] > last:
            raise ValueError(
                "scheduler.prefill_layer_segments.boundaries must not go past layer "
                f"{last}: that layer picks the attention candidates of the layers after "
                f"it, and a paused prefill does not keep them; got {raw_boundaries!r}"
            )
        boundaries = tuple(parsed)
    return PrefillLayerSegmentsConfig(
        min_tokens=min_tokens, boundaries=boundaries, max_tokens=max_tokens
    )


@dataclass(frozen=True, slots=True)
class ExpertOffloadConfig:
    """How much of the experts a one- or two-Spark deployment holds in memory. The rest
    are read from its SSD, into one pool that all layers share."""

    global_slots: int = 0
    cache_dir: str | None = None
    prefill_protect_rows: int = 24
    offload_dspark: bool = False
    dspark_slots: int = 48
    # Evict with the counts of which experts run together. Off until it is tested with the engine.
    pair_eviction: bool = False
    # Keep a long prompt's scratch in the memory of the last slots, which hold experts
    # otherwise.
    prefill_scratch_in_slots: bool = False
    # How many of ``global_slots`` have memory only between long prompts, which need it for
    # their hidden states and for the buffers of ``prompt_memory``.
    prefill_memory_slots: int = 0

    @property
    def enabled(self) -> bool:
        return self.global_slots > 0

    @property
    def reads_into_slots(self) -> bool:
        """Whether experts are read from the drive into slots, so that memory freed
        elsewhere can hold more of them. ``cache_dir`` is also where that memory's
        contents can wait."""
        return self.enabled and bool(self.cache_dir)

    def long_chunk_memory_slots(self, sizes: ChunkSizes, slot_bytes: int) -> int:
        """How many slots of ``slot_bytes`` have no memory while the longest chunk runs."""
        more = max(0, sizes.long - sizes.usual) * LONG_CHUNK_TOKEN_BYTES
        return self.prefill_memory_slots + -(-more // slot_bytes)


def _expert_offload_from_mapping(cfg: Mapping[str, Any]) -> ExpertOffloadConfig:
    global_slots = int(cfg.get("global_slots") or 0)
    if global_slots <= 0:
        raise ValueError("expert_offload needs global_slots, the experts to hold in memory")
    cache_dir_raw = cfg.get("cache_dir")
    protect_rows = cfg.get("prefill_protect_rows")
    raw_dspark_slots = int(cfg.get("dspark_slots", 0) or 0)
    return ExpertOffloadConfig(
        global_slots=global_slots,
        cache_dir=str(cache_dir_raw).strip() if cache_dir_raw else None,
        prefill_protect_rows=24 if protect_rows is None else int(protect_rows),
        offload_dspark=_parse_bool(cfg.get("offload_dspark"), False),
        dspark_slots=max(8, raw_dspark_slots) if raw_dspark_slots > 0 else 48,
        pair_eviction=_parse_bool(cfg.get("pair_eviction"), False),
        prefill_scratch_in_slots=_parse_bool(cfg.get("prefill_scratch_in_slots"), False),
        prefill_memory_slots=int(cfg.get("prefill_memory_slots", 0) or 0),
    )


def get_expert_offload_config(vllm_config: Any = None) -> ExpertOffloadConfig:
    """``additional_config['expert_offload']``, or a config that holds every expert."""
    raw = get_additional_config(vllm_config).get("expert_offload")
    if isinstance(raw, Mapping):
        return _expert_offload_from_mapping(raw)
    if vllm_config is None and _CONFIGURED_EXPERT_OFFLOAD is not None:
        return _CONFIGURED_EXPERT_OFFLOAD
    return ExpertOffloadConfig()


def configure_expert_offload(vllm_config: Any) -> ExpertOffloadConfig:
    """Resolve the process's expert offload."""
    global _CONFIGURED_EXPERT_OFFLOAD
    cfg = get_expert_offload_config(vllm_config)
    _CONFIGURED_EXPERT_OFFLOAD = cfg if cfg.enabled else None
    return cfg


def configure_cluster_features(vllm_config: Any) -> None:
    """Apply all structured ``vllm_config.additional_config`` settings for this process."""
    global _ACTIVE_ADDITIONAL_CONFIG
    if vllm_config is None:
        return
    _configure_chunk_sizes(vllm_config)
    raw = getattr(vllm_config, "additional_config", None)
    add_cfg = dict(raw) if isinstance(raw, Mapping) else {}
    _ACTIVE_ADDITIONAL_CONFIG = add_cfg
    refuse_other_paths(vllm_config)
    refuse_fitted_row_cost(vllm_config)

    # 1. Scheduler (prefill layer segments, and the name vLLM's engine core and model
    # runner read the late-admission layer from)
    get_prefill_layer_segments_config(vllm_config)
    os.environ["VLLM_LATE_ADMISSION_LAYER"] = str(get_late_admission_layer(vllm_config))

    # 2. Display carve-out weights (avoid importing torch/worker modules before fork
    # unless already loaded; display_carveout also reads cluster_features on import
    # and during SparkWorkerMixin.__init__).
    display_carveout_mod = sys.modules.get("spark_ds41.worker.display_carveout")
    if display_carveout_mod is not None:
        display_carveout_mod.configure_from_vllm_config(vllm_config)

    # 4. Expert offload
    configure_expert_offload(vllm_config)

    # 5. CED prompt replay window
    ced_mod = sys.modules.get("spark_ds41.model.ced")
    if ced_mod is not None:
        ced_mod.configure_from_vllm_config(vllm_config)

    # 6. L2 weight prefetch
    l2pf_mod = sys.modules.get("spark_ds41.model.l2_prefetch")
    if l2pf_mod is not None:
        l2pf_mod.configure_from_vllm_config(vllm_config)

    # 7. Lite model selector policy
    from spark_ds41 import lite as lite_mod

    lite_mod.configure_from_vllm_config(vllm_config)


def get_lite_feature_config(vllm_config: Any = None):
    """Resolve ``additional_config['lite']`` into ``LiteFeatureConfig``."""
    from spark_ds41.lite import get_lite_config

    return get_lite_config(vllm_config)


def provenance_fingerprint(vllm_config: Any = None) -> str:
    """Deterministic JSON digest of codegen-affecting ``additional_config`` entries."""
    add_cfg = get_additional_config(vllm_config)
    if not add_cfg:
        return ""
    relevant = {
        k: add_cfg[k]
        for k in (
            "ced",
            "draft_quantization",
            "l2_prefetch",
            "direct_roce",
            "sp_prefill",
            "expert_offload",
            "sink",
            "lite",
        )
        if k in add_cfg
    }
    if not relevant:
        return ""
    return json.dumps(relevant, sort_keys=True, separators=(",", ":"), default=str)


__all__ = [
    "LATE_ADMISSION_LAYER",
    "ExpertOffloadConfig",
    "PrefillLayerSegmentsConfig",
    "configure_cluster_features",
    "configure_expert_offload",
    "get_additional_config",
    "get_display_carveout_weights",
    "get_expert_offload_config",
    "get_late_admission_layer",
    "get_memory_guard_bytes",
    "get_prefill_layer_segments_config",
    "get_lite_feature_config",
    "make_room_for_long_chunks",
    "provenance_fingerprint",
    "refuse_other_paths",
]
