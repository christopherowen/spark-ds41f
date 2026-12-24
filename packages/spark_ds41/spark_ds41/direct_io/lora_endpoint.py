# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Requests to LoRA-adapted model names (VLLM_DS41_LORA_MODEL or VLLM_DS41_LORAS).

One engine serves the stock model, optional GLP-steered and lite model names,
and one or more TileLang LoRA adapters (``spark_ds41/model/lora.py``). The
OpenAI server marks a request to a LoRA model name in its sampling parameters'
``extra_args``; the scheduler keys cached prefix blocks by the mark (per-adapter
when multiple adapters are configured), since LoRA-adapted rows write distinct
KV; the worker marks each adapter's rows for the row-masked LoRA kernels.
Unmarked requests run on the stock or steered path unchanged with 0-ULP isolation.
"""

import json
import math
import os
from typing import Any

import vllm.envs as envs

EXTRA_ARGS_KEY = "ds41_lora"
# A block hash extra key no cache salt or adapter string can equal.
BLOCK_HASH_KEY = ("ds41_lora",)
LORAS_ENV = "VLLM_DS41_LORAS"

_ALLOWED_DEFAULTS = frozenset({"temperature", "top_p", "top_k", "min_p"})
_ALLOWED_ENTRY_KEYS = frozenset({"model", "dir", "generation_defaults"})


def _read_env(name: str) -> str | None:
    if hasattr(envs, name):
        val = getattr(envs, name)
        if isinstance(val, str):
            val = val.strip()
        return val if val else None
    val = os.environ.get(name)
    if isinstance(val, str):
        val = val.strip()
    return val if val else None


def _validate_generation_defaults(parsed: Any, label: str) -> dict[str, Any]:
    if not isinstance(parsed, dict):
        raise ValueError(
            f"{label} must be a JSON object, got {type(parsed).__name__}"
        )
    unknown = sorted(set(parsed) - _ALLOWED_DEFAULTS)
    if unknown:
        raise ValueError(f"{label} has unsupported keys {unknown}")
    for key, val in parsed.items():
        if (
            isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not math.isfinite(val)
        ):
            raise ValueError(
                f"{label}[{key!r}] must be a finite number, got {val!r}"
            )
        if key == "temperature" and val < 0:
            raise ValueError(f"{label}['temperature'] must be >= 0, got {val!r}")
        if key == "top_p" and not (0 < val <= 1):
            raise ValueError(f"{label}['top_p'] must be in (0, 1], got {val!r}")
        if key == "min_p" and not (0 <= val <= 1):
            raise ValueError(f"{label}['min_p'] must be in [0, 1], got {val!r}")
        if key == "top_k" and (not isinstance(val, int) or val < -1):
            raise ValueError(f"{label}['top_k'] must be an int >= -1, got {val!r}")
    return dict(parsed)


def _parse_loras_env() -> tuple[dict[str, Any], ...] | None:
    raw = _read_env(LORAS_ENV)
    if not raw:
        return None
    if any(
        _read_env(k) is not None
        for k in (
            "VLLM_DS41_LORA_DIR",
            "VLLM_DS41_LORA_MODEL",
            "VLLM_DS41_LORA_GENERATION_DEFAULTS",
        )
    ):
        raise ValueError(
            f"{LORAS_ENV} cannot be combined with VLLM_DS41_LORA_DIR, "
            "VLLM_DS41_LORA_MODEL, or VLLM_DS41_LORA_GENERATION_DEFAULTS"
        )
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{LORAS_ENV} is not valid JSON: {raw!r}") from exc
    if not isinstance(parsed, list) or not parsed:
        raise ValueError(f"{LORAS_ENV} must be a non-empty JSON array")
    entries: list[dict[str, Any]] = []
    seen_models: set[str] = set()
    for idx, item in enumerate(parsed):
        label = f"{LORAS_ENV}[{idx}]"
        if not isinstance(item, dict):
            raise ValueError(f"{label} must be a JSON object")
        unknown = sorted(set(item) - _ALLOWED_ENTRY_KEYS)
        if unknown:
            raise ValueError(f"{label} has unsupported keys {unknown}")
        model = item.get("model")
        directory = item.get("dir")
        if not isinstance(model, str) or not model.strip():
            raise ValueError(f"{label}['model'] must be a non-empty string")
        if not isinstance(directory, str) or not directory.strip():
            raise ValueError(f"{label}['dir'] must be a non-empty string")
        model = model.strip()
        directory = directory.strip()
        if model in seen_models:
            raise ValueError(f"{LORAS_ENV} repeats model name {model!r}")
        seen_models.add(model)
        raw_defaults = item.get("generation_defaults")
        defaults = (
            _validate_generation_defaults(
                raw_defaults, f"{label}['generation_defaults']"
            )
            if raw_defaults is not None
            else {}
        )
        entries.append(
            {
                "model": model,
                "dir": directory,
                "generation_defaults": defaults,
            }
        )
    return tuple(entries)


def lora_entries() -> tuple[dict[str, Any], ...]:
    """All configured LoRA adapter entries ``({model, dir, generation_defaults}, ...)``."""
    multi = _parse_loras_env()
    if multi is not None:
        return multi
    model = _read_env("VLLM_DS41_LORA_MODEL")
    directory = _read_env("VLLM_DS41_LORA_DIR")
    if model is None and directory is None:
        return ()
    if model is None or directory is None:
        raise ValueError(
            "LoRA adapter requires both VLLM_DS41_LORA_DIR (the adapter "
            "directory) and VLLM_DS41_LORA_MODEL (the served model name), "
            f"not VLLM_DS41_LORA_DIR={directory!r} and "
            f"VLLM_DS41_LORA_MODEL={model!r}"
        )
    return (
        {
            "model": model,
            "dir": directory,
            "generation_defaults": _single_generation_defaults(),
        },
    )


def lora_models() -> tuple[str, ...]:
    """All served model names whose requests run a TileLang LoRA adapter."""
    multi = _parse_loras_env()
    if multi is not None:
        return tuple(entry["model"] for entry in multi)
    name = _read_env("VLLM_DS41_LORA_MODEL")
    return (name,) if name is not None else ()


def lora_model() -> str | None:
    """The served model name whose requests run the LoRA adapter, or None."""
    models = lora_models()
    return models[0] if models else None


def lora_dir() -> str | None:
    """The directory containing the LoRA adapter, or None."""
    multi = _parse_loras_env()
    if multi is not None:
        return multi[0]["dir"]
    return _read_env("VLLM_DS41_LORA_DIR")


def is_lora_model(model_name: str | None) -> bool:
    return model_name is not None and model_name in lora_models()


def mark(
    extra_args: dict[str, Any] | None, enabled: bool | str
) -> dict[str, Any] | None:
    """``extra_args`` with the LoRA mark set or cleared, preserving other keys.

    ``enabled`` may be ``True`` (single-adapter legacy mark), a non-empty model
    name string (multi-adapter mark), or ``False``/empty to clear. Only the
    server marks a request, never its caller.
    """
    extra = dict(extra_args or {})
    if isinstance(enabled, str):
        if enabled:
            extra[EXTRA_ARGS_KEY] = enabled
        else:
            extra.pop(EXTRA_ARGS_KEY, None)
    elif enabled:
        extra[EXTRA_ARGS_KEY] = True
    else:
        extra.pop(EXTRA_ARGS_KEY, None)
    return extra or None


def marked_model(sampling_params: Any) -> str | None:
    """The LoRA model name marked on ``sampling_params``, or None."""
    extra = getattr(sampling_params, "extra_args", None)
    if not extra:
        return None
    val = extra.get(EXTRA_ARGS_KEY)
    if isinstance(val, str):
        return val if val else None
    if val is True:
        models = lora_models()
        return models[0] if len(models) == 1 else None
    return None


def is_marked(sampling_params: Any) -> bool:
    """Whether ``sampling_params`` (or None) belong to a LoRA request."""
    extra = getattr(sampling_params, "extra_args", None)
    return bool(extra and extra.get(EXTRA_ARGS_KEY))


def block_hash_key(sampling_params: Any) -> tuple[str, ...] | None:
    """Block-0 KV-cache hash salt for ``sampling_params``, or None when unmarked."""
    extra = getattr(sampling_params, "extra_args", None)
    if not extra:
        return None
    val = extra.get(EXTRA_ARGS_KEY)
    if not val:
        return None
    if isinstance(val, str):
        return ("ds41_lora", val)
    return BLOCK_HASH_KEY


def _single_generation_defaults() -> dict[str, Any]:
    raw = _read_env("VLLM_DS41_LORA_GENERATION_DEFAULTS")
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"VLLM_DS41_LORA_GENERATION_DEFAULTS is not valid JSON: {raw!r}"
        ) from exc
    return _validate_generation_defaults(parsed, "VLLM_DS41_LORA_GENERATION_DEFAULTS")


def generation_defaults(model_name: str | None = None) -> dict[str, Any]:
    """Per-model sampling defaults for LoRA requests, or {}."""
    multi = _parse_loras_env()
    if multi is not None:
        if model_name is None:
            return dict(multi[0]["generation_defaults"]) if len(multi) == 1 else {}
        for entry in multi:
            if entry["model"] == model_name:
                return dict(entry["generation_defaults"])
        return {}
    return _single_generation_defaults()


def sampling_defaults(
    model_name: str | None, base_defaults: dict[str, Any]
) -> dict[str, Any]:
    """Return sampling defaults for ``model_name``: LoRA defaults merged over
    ``base_defaults`` for a configured LoRA model, otherwise ``base_defaults`` unchanged."""
    if not is_lora_model(model_name):
        return base_defaults
    overrides = generation_defaults(model_name)
    if not overrides:
        return base_defaults
    return {**base_defaults, **overrides}


__all__ = [
    "BLOCK_HASH_KEY",
    "EXTRA_ARGS_KEY",
    "LORAS_ENV",
    "block_hash_key",
    "generation_defaults",
    "is_lora_model",
    "is_marked",
    "lora_dir",
    "lora_entries",
    "lora_model",
    "lora_models",
    "mark",
    "marked_model",
    "sampling_defaults",
]
