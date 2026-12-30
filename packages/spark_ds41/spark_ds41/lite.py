# SPDX-License-Identifier: Apache-2.0
"""Runtime configuration and request policy for the ``lite`` model selector.

When ``additional_config['lite']`` is enabled, one engine serves the stock
bit-exact model alongside a distinct ``served_model_name`` (by default
``deepseek-v4.1-flash-lite``). Requests targeting the lite selector receive:

- server-owned ``extra_args['spark_lite'] = True`` (stripped from non-lite
  requests so callers cannot spoof it);
- isolated prefix-cache / KV-cache block hashes via ``BLOCK_HASH_KEY`` so
  approximated KV states never pollute stock or steered requests;
- reduced default reasoning effort and host-gated ``</think>`` wrap-up when
  callers omit explicit reasoning controls;
- per-model sampling defaults (defaulting to greedy ``temperature=0.0`` when
  ``n == 1`` so callers automatically take the screened-head speculative
  verification path unless they request stochastic sampling).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any

EXTRA_ARGS_KEY = "spark_lite"
# Tuple extra key so no string cache_salt or LoRA adapter name can collide with it.
BLOCK_HASH_KEY = ("spark_lite",)
DEFAULT_SERVED_MODEL_NAME = "deepseek-v4.1-flash-lite"

_REASONING_EFFORTS = frozenset({"none", "low", "medium", "high"})
_ALLOWED_GEN_DEFAULT_KEYS = frozenset({"temperature", "top_p", "top_k", "min_p"})
_LITE_SPEC_SWITCH_KEYS = frozenset(
    {"relax_acceptance", "dead_rows_tau", "gcouple_scale"}
)
_LITE_KEYS = frozenset(
    {
        "enabled",
        "served_model_name",
        "reasoning_effort",
        "thinking_token_budget",
        "generation_defaults",
        "speculative",
        "moe",
        *_LITE_SPEC_SWITCH_KEYS,
    }
)
_SPECULATIVE_KEYS = frozenset(
    {
        "relax_acceptance",
        "relax_top_k",
        "relax_max_gap",
        "think_relax_max_gap",
        "anti_repeat_window",
        "dead_rows_tau",
        "gcouple_scale",
    }
)
_MOE_KEYS = frozenset(
    {
        "enabled",
        "anchor_top_k",
        "draft_top_k",
        "min_top_k",
        "min_weight_share",
        "preserve_first_layers",
        "preserve_last_layers",
        "adaptive_batch_pruning",
    }
)
_EXPLICIT_TEMPLATE_REASONING_KEYS = frozenset(
    {"thinking", "enable_thinking", "reasoning_effort"}
)


def _is_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int)


def _is_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


_DEFAULT_DEAD_ROWS_TAU = 0.30
# A sampled draft that shares the target's noise is drawn at the request's temperature
# over this; the target still verifies at the request's own, so output is unchanged.
COUPLED_DRAFT_DIVISOR = 2.0


@dataclass(frozen=True, slots=True)
class LiteSpeculativeConfig:
    relax_top_k: int = 4
    relax_max_gap: float = 0.75
    think_relax_max_gap: float = 0.35
    anti_repeat_window: int = 512
    dead_rows_tau: float | None = _DEFAULT_DEAD_ROWS_TAU
    # The divisor for lite's requests; None drafts at their own temperature.
    gcouple_scale: float | None = COUPLED_DRAFT_DIVISOR


@dataclass(frozen=True, slots=True)
class LiteMoEConfig:
    anchor_top_k: int = 4
    draft_top_k: int = 3
    min_top_k: int = 2
    min_weight_share: float = 0.08
    preserve_first_layers: int = 3
    preserve_last_layers: int = 1
    # Opt-in batch-size-adaptive caps (off by default to preserve T=0 batch invariance).
    adaptive_batch_pruning: bool = False


@dataclass(frozen=True, slots=True)
class LiteFeatureConfig:
    enabled: bool = False
    served_model_name: str = DEFAULT_SERVED_MODEL_NAME
    reasoning_effort: str | None = "low"
    thinking_token_budget: int | None = 512
    generation_defaults: tuple[tuple[str, int | float], ...] = (("temperature", 0.0),)
    speculative: LiteSpeculativeConfig = LiteSpeculativeConfig()
    moe: LiteMoEConfig = LiteMoEConfig()

    @property
    def generation_defaults_dict(self) -> dict[str, int | float]:
        return dict(self.generation_defaults)


_DISABLED_LITE = LiteFeatureConfig(enabled=False)
_CONFIGURED_LITE: LiteFeatureConfig | None = None


def _parse_generation_defaults(raw: Any) -> tuple[tuple[str, int | float], ...]:
    if raw is None:
        return ()
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"lite.generation_defaults must be a mapping or null, got {type(raw).__name__}"
        )
    unknown = sorted(set(raw) - _ALLOWED_GEN_DEFAULT_KEYS)
    if unknown:
        raise ValueError(
            f"lite.generation_defaults has unsupported keys: {', '.join(unknown)}"
        )
    items: list[tuple[str, int | float]] = []
    for key in sorted(raw):
        val = raw[key]
        if key == "top_k":
            if not _is_int(val) or val < -1:
                raise ValueError(
                    f"lite.generation_defaults.top_k must be an integer >= -1, got {val!r}"
                )
            items.append((key, int(val)))
            continue
        if not _is_finite_number(val):
            raise ValueError(
                f"lite.generation_defaults.{key} must be a finite number, got {val!r}"
            )
        fval = float(val)
        if key == "temperature" and fval < 0.0:
            raise ValueError(
                f"lite.generation_defaults.temperature must be >= 0, got {val!r}"
            )
        if key == "top_p" and not (0.0 < fval <= 1.0):
            raise ValueError(
                f"lite.generation_defaults.top_p must be in (0, 1], got {val!r}"
            )
        if key == "min_p" and not (0.0 <= fval <= 1.0):
            raise ValueError(
                f"lite.generation_defaults.min_p must be in [0, 1], got {val!r}"
            )
        items.append((key, fval))
    return tuple(items)


def _parse_dead_rows_tau_value(raw_tau: Any, field: str) -> float | None:
    if raw_tau is None or raw_tau is False:
        return None
    if raw_tau is True:
        return _DEFAULT_DEAD_ROWS_TAU
    if not _is_finite_number(raw_tau) or float(raw_tau) < 0.0:
        raise ValueError(f"{field} must be a boolean, >= 0, or null, got {raw_tau!r}")
    tau_val = float(raw_tau)
    return None if tau_val == 0.0 else tau_val


def _parse_gcouple_scale_value(raw_gc: Any, field: str) -> float | None:
    if raw_gc is None or raw_gc is False:
        return None
    if raw_gc is True:
        return COUPLED_DRAFT_DIVISOR
    if not _is_finite_number(raw_gc) or not (0.0 <= float(raw_gc) <= 2.0):
        raise ValueError(
            f"{field} must be a boolean, in [0, 2.0], or null, got {raw_gc!r}"
        )
    gc_val = float(raw_gc)
    return None if gc_val == 0.0 else gc_val


def _require_on(value: Any, name: str) -> None:
    """What makes the lite model lite: a profile may name it, but not turn it off."""
    if value is not True:
        raise ValueError(f"{name} is part of the lite model and can't be {value!r}")


def _parse_speculative(raw: Any) -> LiteSpeculativeConfig:
    if isinstance(raw, bool):
        _require_on(raw, "lite.speculative")
    if raw is None or raw is True:
        return LiteSpeculativeConfig()
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"lite.speculative must be a boolean or mapping, got {type(raw).__name__}"
        )
    unknown = sorted(set(raw) - _SPECULATIVE_KEYS)
    if unknown:
        raise ValueError(
            f"lite.speculative has unsupported keys: {', '.join(unknown)}"
        )
    defaults = LiteSpeculativeConfig()
    _require_on(raw.get("relax_acceptance", True), "lite.speculative.relax_acceptance")
    relax_top_k = raw.get("relax_top_k", defaults.relax_top_k)
    if not _is_int(relax_top_k) or not (2 <= relax_top_k <= 16):
        raise ValueError(
            f"lite.speculative.relax_top_k must be an integer in [2, 16], got {relax_top_k!r}"
        )
    relax_max_gap = raw.get("relax_max_gap", defaults.relax_max_gap)
    if not _is_finite_number(relax_max_gap) or float(relax_max_gap) < 0.0:
        raise ValueError(
            f"lite.speculative.relax_max_gap must be >= 0, got {relax_max_gap!r}"
        )
    think_relax_max_gap = raw.get("think_relax_max_gap", defaults.think_relax_max_gap)
    if not _is_finite_number(think_relax_max_gap) or float(think_relax_max_gap) < 0.0:
        raise ValueError(
            "lite.speculative.think_relax_max_gap must be >= 0, "
            f"got {think_relax_max_gap!r}"
        )
    if float(think_relax_max_gap) > float(relax_max_gap):
        raise ValueError(
            "lite.speculative.think_relax_max_gap must be <= lite.speculative.relax_max_gap"
        )
    anti_repeat_window = raw.get("anti_repeat_window", defaults.anti_repeat_window)
    if not _is_int(anti_repeat_window) or not (0 <= anti_repeat_window <= 2048):
        raise ValueError(
            "lite.speculative.anti_repeat_window must be an integer in [0, 2048], "
            f"got {anti_repeat_window!r}"
        )
    if "dead_rows_tau" in raw:
        tau = _parse_dead_rows_tau_value(
            raw["dead_rows_tau"], "lite.speculative.dead_rows_tau"
        )
    else:
        tau = defaults.dead_rows_tau

    if "gcouple_scale" in raw:
        gcouple_scale = _parse_gcouple_scale_value(
            raw["gcouple_scale"], "lite.speculative.gcouple_scale"
        )
    else:
        gcouple_scale = defaults.gcouple_scale

    return LiteSpeculativeConfig(
        relax_top_k=int(relax_top_k),
        relax_max_gap=float(relax_max_gap),
        think_relax_max_gap=float(think_relax_max_gap),
        anti_repeat_window=int(anti_repeat_window),
        dead_rows_tau=tau,
        gcouple_scale=gcouple_scale,
    )


def _parse_moe(raw: Any) -> LiteMoEConfig:
    if isinstance(raw, bool):
        _require_on(raw, "lite.moe")
    if raw is None or raw is True:
        return LiteMoEConfig()
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"lite.moe must be a boolean or mapping, got {type(raw).__name__}"
        )
    unknown = sorted(set(raw) - _MOE_KEYS)
    if unknown:
        raise ValueError(f"lite.moe has unsupported keys: {', '.join(unknown)}")
    defaults = LiteMoEConfig()
    _require_on(raw.get("enabled", True), "lite.moe.enabled")
    anchor_top_k = raw.get("anchor_top_k", defaults.anchor_top_k)
    if not _is_int(anchor_top_k) or not (1 <= anchor_top_k <= 6):
        raise ValueError(
            f"lite.moe.anchor_top_k must be an integer in [1, 6], got {anchor_top_k!r}"
        )
    draft_top_k = raw.get("draft_top_k", min(defaults.draft_top_k, int(anchor_top_k)))
    if not _is_int(draft_top_k) or not (1 <= draft_top_k <= 6):
        raise ValueError(
            f"lite.moe.draft_top_k must be an integer in [1, 6], got {draft_top_k!r}"
        )
    min_top_k = raw.get("min_top_k", min(defaults.min_top_k, int(draft_top_k)))
    if not _is_int(min_top_k) or not (1 <= min_top_k <= 6):
        raise ValueError(
            f"lite.moe.min_top_k must be an integer in [1, 6], got {min_top_k!r}"
        )
    if not (int(min_top_k) <= int(draft_top_k) <= int(anchor_top_k)):
        raise ValueError(
            "lite.moe requires min_top_k <= draft_top_k <= anchor_top_k "
            f"(got {min_top_k}, {draft_top_k}, {anchor_top_k})"
        )
    min_weight_share = raw.get("min_weight_share", defaults.min_weight_share)
    if not _is_finite_number(min_weight_share) or not (
        0.0 <= float(min_weight_share) <= 0.5
    ):
        raise ValueError(
            "lite.moe.min_weight_share must be in [0, 0.5], "
            f"got {min_weight_share!r}"
        )
    preserve_first = raw.get("preserve_first_layers", defaults.preserve_first_layers)
    if not _is_int(preserve_first) or not (0 <= preserve_first <= 40):
        raise ValueError(
            "lite.moe.preserve_first_layers must be an integer in [0, 40], "
            f"got {preserve_first!r}"
        )
    preserve_last = raw.get("preserve_last_layers", defaults.preserve_last_layers)
    if not _is_int(preserve_last) or not (0 <= preserve_last <= 40):
        raise ValueError(
            "lite.moe.preserve_last_layers must be an integer in [0, 40], "
            f"got {preserve_last!r}"
        )
    if int(preserve_first) + int(preserve_last) > 40:
        raise ValueError(
            "lite.moe preserve_first_layers + preserve_last_layers must be <= 40"
        )
    adaptive_batch_pruning = raw.get(
        "adaptive_batch_pruning", defaults.adaptive_batch_pruning
    )
    if not isinstance(adaptive_batch_pruning, bool):
        raise ValueError(
            "lite.moe.adaptive_batch_pruning must be a boolean, "
            f"got {adaptive_batch_pruning!r}"
        )
    return LiteMoEConfig(
        anchor_top_k=int(anchor_top_k),
        draft_top_k=int(draft_top_k),
        min_top_k=int(min_top_k),
        min_weight_share=float(min_weight_share),
        preserve_first_layers=int(preserve_first),
        preserve_last_layers=int(preserve_last),
        adaptive_batch_pruning=bool(adaptive_batch_pruning),
    )


def parse_lite_config(raw: Any) -> LiteFeatureConfig:
    """Parse and strictly validate ``additional_config.get('lite')``."""
    if raw is None or raw is False:
        return _DISABLED_LITE
    if raw is True:
        cfg: Mapping[str, Any] = {}
        explicit_from_rendered = False
    elif isinstance(raw, Mapping):
        unknown = sorted(set(raw) - _LITE_KEYS)
        if unknown:
            raise ValueError(f"lite has unsupported keys: {', '.join(unknown)}")
        cfg = raw
        # When rendered by recipe.py, omitted optional keys (such as a cleared
        # reasoning_effort, thinking_token_budget, or generation_defaults) are
        # absent alongside `"enabled": True, "served_model_name": ...`. Keep
        # explicit None handling while preserving direct dict callers too.
        explicit_from_rendered = (
            "served_model_name" in cfg
            and "moe" in cfg
            and ("speculative" in cfg or "relax_acceptance" in cfg)
        )
    else:
        raise ValueError(
            f"lite must be a boolean, mapping, or null, got {type(raw).__name__}"
        )

    enabled = cfg.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"lite.enabled must be a boolean, got {enabled!r}")
    if not enabled:
        return _DISABLED_LITE

    served_name = cfg.get("served_model_name", DEFAULT_SERVED_MODEL_NAME)
    if (
        not isinstance(served_name, str)
        or not served_name.strip()
        or any(ch.isspace() for ch in served_name)
        or served_name.startswith("--")
    ):
        raise ValueError(
            "lite.served_model_name must be a non-empty model identifier without "
            f"whitespace or '--' prefix, got {served_name!r}"
        )

    if "reasoning_effort" in cfg:
        effort = cfg["reasoning_effort"]
        if effort is not None and effort not in _REASONING_EFFORTS:
            raise ValueError(
                "lite.reasoning_effort must be one of 'none', 'low', 'medium', "
                f"'high', or null, got {effort!r}"
            )
    else:
        effort = None if explicit_from_rendered else "low"

    if "thinking_token_budget" in cfg:
        budget = cfg["thinking_token_budget"]
        if budget is not None and (not _is_int(budget) or budget < 16):
            raise ValueError(
                "lite.thinking_token_budget must be an integer >= 16 or null, "
                f"got {budget!r}"
            )
        budget = None if budget is None else int(budget)
    else:
        budget = None if explicit_from_rendered else 512

    if "generation_defaults" in cfg:
        gen_defaults = _parse_generation_defaults(cfg["generation_defaults"])
    else:
        gen_defaults = () if explicit_from_rendered else (("temperature", 0.0),)

    top_spec_switches = {
        k: cfg[k] for k in _LITE_SPEC_SWITCH_KEYS if k in cfg
    }
    spec_raw = cfg.get("speculative")
    if top_spec_switches:
        if isinstance(spec_raw, bool):
            raise ValueError(
                "lite cannot set both boolean lite.speculative and top-level "
                f"speculative switches ({', '.join(sorted(top_spec_switches))})"
            )
        if spec_raw is None:
            spec_raw = top_spec_switches
        elif isinstance(spec_raw, Mapping):
            conflicts = [
                k for k in sorted(top_spec_switches)
                if k in spec_raw and spec_raw[k] != top_spec_switches[k]
            ]
            if conflicts:
                raise ValueError(
                    "lite top-level speculative switches conflict with lite.speculative: "
                    + ", ".join(conflicts)
                )
            spec_raw = {**spec_raw, **top_spec_switches}
    if (
        explicit_from_rendered
        and isinstance(spec_raw, Mapping)
        and "speculative" in cfg
    ):
        patched_spec = dict(spec_raw)
        if "dead_rows_tau" not in patched_spec and "dead_rows_tau" not in top_spec_switches:
            patched_spec["dead_rows_tau"] = None
        if "gcouple_scale" not in patched_spec and "gcouple_scale" not in top_spec_switches:
            patched_spec["gcouple_scale"] = None
        spec_raw = patched_spec

    return LiteFeatureConfig(
        enabled=True,
        served_model_name=served_name,
        reasoning_effort=effort,
        thinking_token_budget=budget,
        generation_defaults=gen_defaults,
        speculative=_parse_speculative(spec_raw),
        moe=_parse_moe(cfg.get("moe")),
    )


def configure_from_vllm_config(vllm_config: Any) -> LiteFeatureConfig:
    """Cache validated ``LiteFeatureConfig`` for the active process."""
    global _CONFIGURED_LITE
    from spark_ds41.cluster_features import get_additional_config

    raw = get_additional_config(vllm_config).get("lite")
    cfg = parse_lite_config(raw)
    _CONFIGURED_LITE = cfg
    return cfg


def get_lite_config(vllm_config: Any = None) -> LiteFeatureConfig:
    """Return active ``LiteFeatureConfig`` for ``vllm_config`` (or current process)."""
    from spark_ds41.cluster_features import (
        _current_vllm_config_or_none,
        get_additional_config,
    )

    if vllm_config is not None:
        return parse_lite_config(get_additional_config(vllm_config).get("lite"))
    cur = _current_vllm_config_or_none()
    if cur is not None:
        return parse_lite_config(get_additional_config(cur).get("lite"))
    if _CONFIGURED_LITE is not None:
        return _CONFIGURED_LITE
    return parse_lite_config(get_additional_config(None).get("lite"))


def lite_model(vllm_config: Any = None) -> str | None:
    """Return the active lite served model name, or ``None`` when disabled."""
    cfg = get_lite_config(vllm_config)
    return cfg.served_model_name if cfg.enabled else None


def is_lite_model(model_name: str | None, vllm_config: Any = None) -> bool:
    """Whether ``model_name`` selects the configured lite model variant."""
    if not model_name:
        return False
    name = lite_model(vllm_config)
    return name is not None and model_name == name


def mark(
    extra_args: Mapping[str, Any] | None, is_lite: bool
) -> dict[str, Any] | None:
    """Set or strip ``EXTRA_ARGS_KEY`` so only server-authenticated requests carry it."""
    extra = dict(extra_args or {})
    if is_lite:
        extra[EXTRA_ARGS_KEY] = True
    else:
        extra.pop(EXTRA_ARGS_KEY, None)
    return extra or None


def is_marked(sampling_params: Any) -> bool:
    """Whether ``sampling_params`` belongs to a server-marked lite request."""
    extra = getattr(sampling_params, "extra_args", None)
    return bool(extra and extra.get(EXTRA_ARGS_KEY))


def sampling_defaults(
    model_name: str | None,
    base_defaults: dict[str, Any],
    *,
    n: int = 1,
    vllm_config: Any = None,
) -> dict[str, Any]:
    """Return sampling defaults for ``model_name`` without mutating ``base_defaults``."""
    if not is_lite_model(model_name, vllm_config):
        return base_defaults
    cfg = get_lite_config(vllm_config)
    if not cfg.generation_defaults:
        return base_defaults
    overrides = cfg.generation_defaults_dict
    if n > 1 and overrides.get("temperature") == 0.0:
        overrides.pop("temperature", None)
    if not overrides:
        return base_defaults
    return {**base_defaults, **overrides}


def apply_chat_reasoning_defaults(
    model_name: str | None,
    extra_kwargs: Mapping[str, Any],
    user_kwargs: Mapping[str, Any] | None,
    *,
    reasoning_effort: str | None,
    has_explicit_thinking: bool = False,
    vllm_config: Any = None,
) -> tuple[dict[str, Any], str | None]:
    """Apply default ``reasoning_effort`` for ``lite`` chat/responses requests when
    the caller did not specify ``thinking``, ``reasoning_effort``, or template thinking flags.
    """
    out_extra = dict(extra_kwargs)
    if not is_lite_model(model_name, vllm_config):
        return out_extra, reasoning_effort
    if has_explicit_thinking or reasoning_effort is not None:
        return out_extra, reasoning_effort
    if user_kwargs and (_EXPLICIT_TEMPLATE_REASONING_KEYS & set(user_kwargs.keys())):
        return out_extra, reasoning_effort
    cfg = get_lite_config(vllm_config)
    default_effort = cfg.reasoning_effort
    if default_effort is None:
        return out_extra, reasoning_effort
    if default_effort == "none":
        out_extra["thinking"] = False
        out_extra["enable_thinking"] = False
        return out_extra, "none"
    return out_extra, default_effort


__all__ = [
    "BLOCK_HASH_KEY",
    "DEFAULT_SERVED_MODEL_NAME",
    "EXTRA_ARGS_KEY",
    "LiteFeatureConfig",
    "LiteMoEConfig",
    "LiteSpeculativeConfig",
    "apply_chat_reasoning_defaults",
    "configure_from_vllm_config",
    "get_lite_config",
    "is_marked",
    "is_lite_model",
    "mark",
    "parse_lite_config",
    "sampling_defaults",
    "lite_model",
]
