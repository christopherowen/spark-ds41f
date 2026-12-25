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


def _parse_slots(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    raw = str(value).strip().lower()
    if not raw:
        return default
    if raw == "auto":
        return -1
    return int(raw)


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
    "sink.threshold": 70_000,
    "sink.max_retries": 3,
    "sink.low_threshold": 40_000,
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


def get_display_carveout_weights(vllm_config: Any = None) -> bool | None:
    """Return explicit ``display_carveout_weights`` from ``additional_config``, or ``None``."""
    add_cfg = get_additional_config(vllm_config)
    if (
        "display_carveout_weights" in add_cfg
        and add_cfg["display_carveout_weights"] is not None
    ):
        return _parse_bool(add_cfg["display_carveout_weights"], False)
    return None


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
class SchedulerFeatureConfig:
    shared_prefill_chunk_tokens: int | None = None


def get_scheduler_features(vllm_config: Any = None) -> SchedulerFeatureConfig:
    """Resolve ``additional_config['scheduler']`` load-dependent chunk settings."""
    sched_cfg = get_additional_config(vllm_config).get("scheduler")
    if sched_cfg is None:
        return SchedulerFeatureConfig()
    if not isinstance(sched_cfg, Mapping):
        raise ValueError(
            f"additional_config['scheduler'] must be a mapping, got {type(sched_cfg).__name__}"
        )
    shared_chunk = sched_cfg.get("shared_prefill_chunk_tokens")
    if shared_chunk is not None:
        _require_strict_positive_int(
            shared_chunk, "scheduler.shared_prefill_chunk_tokens"
        )
    return SchedulerFeatureConfig(shared_prefill_chunk_tokens=shared_chunk)


@dataclass(frozen=True, slots=True)
class PrefillLayerSegmentsConfig:
    """How a long prefill pauses between layers for the requests beside it."""

    min_tokens: int = 4096
    boundaries: tuple[int, ...] = (2, 5, 8, 11, 14, 17, 20)


_PREFILL_LAYER_SEGMENTS_KEYS = frozenset(
    {"enabled", "min_tokens", "boundaries", "max_interleave_steps"}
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
    return PrefillLayerSegmentsConfig(min_tokens=min_tokens, boundaries=boundaries)


@dataclass(frozen=True, slots=True)
class MidCutConfig:
    """``mid_cut``: drop drafts half way through the model with a fitted ``probe``
    (``spec_decode.mid_cut``), or ``capture`` the states one is fitted on."""

    probe: str | None = None
    sha256: str | None = None
    tau: float = 0.1
    capture: str | None = None
    layers: tuple[int, ...] = ()
    steps: int = 12000


_MID_CUT_KEYS = {
    "probe": frozenset({"probe", "sha256", "tau"}),
    "capture": frozenset({"capture", "layers", "steps"}),
}


def get_mid_cut_config(vllm_config: Any = None) -> MidCutConfig | None:
    """Resolve ``additional_config['mid_cut']``; absent or null leaves it off."""
    raw = get_additional_config(vllm_config).get("mid_cut")
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"mid_cut must be a mapping, got {type(raw).__name__}")
    modes = [mode for mode in _MID_CUT_KEYS if raw.get(mode)]
    if len(modes) != 1:
        raise ValueError("mid_cut needs exactly one of probe and capture")
    mode = modes[0]
    unknown = sorted(set(raw) - _MID_CUT_KEYS[mode])
    if unknown:
        raise ValueError(f"mid_cut.{mode} does not take: " + ", ".join(unknown))
    if not isinstance(raw[mode], str):
        raise ValueError(f"mid_cut.{mode} must be a path")
    if mode == "probe":
        tau = raw.get("tau", 0.1)
        if isinstance(tau, bool) or not isinstance(tau, (int, float)) or not 0 < tau < 1:
            raise ValueError(f"mid_cut.tau must be between 0 and 1, got {tau!r}")
        sha256 = raw.get("sha256")
        if sha256 is not None and not isinstance(sha256, str):
            raise ValueError(f"mid_cut.sha256 must be a string, got {sha256!r}")
        return MidCutConfig(probe=raw["probe"], sha256=sha256, tau=float(tau))
    layers = raw.get("layers")
    if not isinstance(layers, (list, tuple)) or not layers:
        raise ValueError("mid_cut.layers must list the layers to record")
    return MidCutConfig(
        capture=raw["capture"],
        layers=tuple(
            sorted({_require_strict_positive_int(n, "mid_cut.layers") for n in layers})
        ),
        steps=_require_strict_positive_int(raw.get("steps", 12000), "mid_cut.steps"),
    )


@dataclass(frozen=True, slots=True)
class SparseKVPoolConfig:
    enabled: bool = False
    l20_gpu_slots: int = 8192
    enc_gpu_slots: int = 12288
    nvme_capacity_gb: float = 48.0
    ring_dir: str = "/cache/ds41_kv_nvme"
    read_qd: int = 64
    write_qd: int = 2
    verify_crc: bool = True
    swa_block_size: int = 64


_SPARSE_KV_POOL_KEYS = frozenset(
    {
        "enabled",
        "l20_gpu_slots",
        "enc_gpu_slots",
        "nvme_capacity_gb",
        "ring_dir",
        "read_qd",
        "write_qd",
        "verify_crc",
        "swa_block_size",
    }
)


def get_sparse_kv_pool_config(vllm_config: Any = None) -> SparseKVPoolConfig:
    """Resolve and strictly validate ``additional_config['sparse_kv_pool']``."""
    raw = get_additional_config(vllm_config).get("sparse_kv_pool")
    if raw is None or raw is False:
        return SparseKVPoolConfig()
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"additional_config['sparse_kv_pool'] must be a mapping, got {type(raw).__name__}"
        )
    unknown = sorted(set(raw) - _SPARSE_KV_POOL_KEYS)
    if unknown:
        raise ValueError(
            "sparse_kv_pool has unsupported keys: " + ", ".join(unknown)
        )
    defaults = SparseKVPoolConfig()
    enabled = (
        True
        if raw.get("enabled") is None
        else _require_strict_bool(raw["enabled"], "sparse_kv_pool.enabled")
    )
    if not enabled:
        return SparseKVPoolConfig(enabled=False)
    l20_slots = (
        defaults.l20_gpu_slots
        if raw.get("l20_gpu_slots") is None
        else _require_strict_positive_int(
            raw["l20_gpu_slots"], "sparse_kv_pool.l20_gpu_slots"
        )
    )
    enc_slots = (
        defaults.enc_gpu_slots
        if raw.get("enc_gpu_slots") is None
        else _require_strict_positive_int(
            raw["enc_gpu_slots"], "sparse_kv_pool.enc_gpu_slots"
        )
    )
    cap_raw = raw.get("nvme_capacity_gb")
    if cap_raw is None:
        cap_gb = defaults.nvme_capacity_gb
    else:
        if isinstance(cap_raw, bool) or not isinstance(cap_raw, (int, float)) or float(cap_raw) <= 0:
            raise ValueError(
                f"sparse_kv_pool.nvme_capacity_gb must be positive, got {cap_raw!r}"
            )
        cap_gb = float(cap_raw)
    ring_dir = (
        defaults.ring_dir
        if raw.get("ring_dir") is None
        else str(raw["ring_dir"]).strip()
    )
    if not ring_dir:
        raise ValueError("sparse_kv_pool.ring_dir must be non-empty")
    read_qd = (
        defaults.read_qd
        if raw.get("read_qd") is None
        else _require_strict_positive_int(raw["read_qd"], "sparse_kv_pool.read_qd")
    )
    write_qd = (
        defaults.write_qd
        if raw.get("write_qd") is None
        else _require_strict_positive_int(raw["write_qd"], "sparse_kv_pool.write_qd")
    )
    verify_crc = (
        defaults.verify_crc
        if raw.get("verify_crc") is None
        else _require_strict_bool(raw["verify_crc"], "sparse_kv_pool.verify_crc")
    )
    swa_bs = (
        defaults.swa_block_size
        if raw.get("swa_block_size") is None
        else _require_strict_positive_int(
            raw["swa_block_size"], "sparse_kv_pool.swa_block_size"
        )
    )
    return SparseKVPoolConfig(
        enabled=True,
        l20_gpu_slots=l20_slots,
        enc_gpu_slots=enc_slots,
        nvme_capacity_gb=cap_gb,
        ring_dir=ring_dir,
        read_qd=read_qd,
        write_qd=write_qd,
        verify_crc=verify_crc,
        swa_block_size=swa_bs,
    )


@dataclass(frozen=True, slots=True)
class ExpertOffloadConfig:
    """How much of the experts a one- or two-Spark deployment holds in memory. The rest
    are read from its SSD, into one pool that all layers share."""

    slots: int = 0
    global_slots: int = 0
    cache_dir: str | None = None
    prefill_protect_rows: int = 24
    offload_dspark: bool = False
    dspark_slots: int = 48

    @property
    def enabled(self) -> bool:
        return self.slots != 0


def _expert_offload_from_mapping(cfg: Mapping[str, Any]) -> ExpertOffloadConfig:
    cache_dir_raw = cfg.get("cache_dir")
    protect_rows = cfg.get("prefill_protect_rows")
    raw_dspark_slots = int(cfg.get("dspark_slots", 0) or 0)
    return ExpertOffloadConfig(
        slots=_parse_slots(cfg.get("slots"), 0),
        global_slots=int(cfg.get("global_slots", 0) or 0),
        cache_dir=str(cache_dir_raw).strip() if cache_dir_raw else None,
        prefill_protect_rows=24 if protect_rows is None else int(protect_rows),
        offload_dspark=_parse_bool(cfg.get("offload_dspark"), False),
        dspark_slots=max(8, raw_dspark_slots) if raw_dspark_slots > 0 else 48,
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
    """Resolve the process's expert offload, and tell vLLM's ``Mxfp4MoEMethod``, which
    reads the slot count from the environment."""
    global _CONFIGURED_EXPERT_OFFLOAD
    cfg = get_expert_offload_config(vllm_config)
    _CONFIGURED_EXPERT_OFFLOAD = cfg if cfg.enabled else None
    os.environ["VLLM_DS41_EXPERT_SLOTS"] = str(cfg.slots)
    return cfg


def configure_cluster_features(vllm_config: Any) -> None:
    """Apply all structured ``vllm_config.additional_config`` settings for this process."""
    global _ACTIVE_ADDITIONAL_CONFIG
    if vllm_config is None:
        return
    raw = getattr(vllm_config, "additional_config", None)
    add_cfg = dict(raw) if isinstance(raw, Mapping) else {}
    _ACTIVE_ADDITIONAL_CONFIG = add_cfg
    refuse_other_paths(vllm_config)

    # 1. Scheduler (prefill layer segments, and the name vLLM's engine core and model
    # runner read the late-admission layer from)
    get_scheduler_features(vllm_config)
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

    # 6. L2 weight prefetch & sparse KV pool validation
    l2pf_mod = sys.modules.get("spark_ds41.model.l2_prefetch")
    if l2pf_mod is not None:
        l2pf_mod.configure_from_vllm_config(vllm_config)
    get_sparse_kv_pool_config(vllm_config)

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
            "mid_cut",
            "direct_roce",
            "sp_prefill",
            "expert_offload",
            "sink",
            "sparse_kv_pool",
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
    "MidCutConfig",
    "PrefillLayerSegmentsConfig",
    "SchedulerFeatureConfig",
    "SparseKVPoolConfig",
    "configure_cluster_features",
    "configure_expert_offload",
    "get_additional_config",
    "get_display_carveout_weights",
    "get_expert_offload_config",
    "get_late_admission_layer",
    "get_mid_cut_config",
    "get_prefill_layer_segments_config",
    "get_scheduler_features",
    "get_sparse_kv_pool_config",
    "get_lite_feature_config",
    "provenance_fingerprint",
    "refuse_other_paths",
]
