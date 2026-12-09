# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Requests to the looped model name (VLLM_DS41_LOOP_MODEL).

One engine serves the stock model, the GLP-steered model name, and, under an
optional served model name, the recurrent-depth loop adapter
(``spark_ds41/model/loop.py``). The OpenAI server marks a request to the looped
name in its sampling parameters' ``extra_args``; the scheduler keys cached
prefix blocks past the prelude by the mark, since looped rows write distinct
decoder KV; the worker marks the request's rows for the row-masked loop
kernels. Unmarked requests run on the stock or steered path unchanged.
"""

import json
import math
import os
from typing import Any

import vllm.envs as envs

EXTRA_ARGS_KEY = "ds41_loop"
# A block hash extra key no cache salt or LoRA adapter string can equal.
BLOCK_HASH_KEY = ("ds41_loop",)

_ALLOWED_DEFAULTS = frozenset({"temperature", "top_p", "top_k", "min_p"})


def _read_env(name: str) -> str | None:
    if hasattr(envs, name):
        val = getattr(envs, name)
        return val if val else None
    val = os.environ.get(name)
    return val if val else None


def loop_model() -> str | None:
    """The served model name whose requests run the loop adapter, or None."""
    return _read_env("VLLM_DS41_LOOP_MODEL")


def is_loop_model(model_name: str | None) -> bool:
    name = loop_model()
    return name is not None and model_name == name


def mark(extra_args: dict[str, Any] | None, looped: bool) -> dict[str, Any] | None:
    """``extra_args`` with the loop mark set or cleared, preserving other keys.

    Only the server marks a request, never its caller.
    """
    extra = dict(extra_args or {})
    if looped:
        extra[EXTRA_ARGS_KEY] = True
    else:
        extra.pop(EXTRA_ARGS_KEY, None)
    return extra or None


def is_marked(sampling_params: Any) -> bool:
    """Whether ``sampling_params`` (or None) belong to a looped request."""
    extra = getattr(sampling_params, "extra_args", None)
    return bool(extra and extra.get(EXTRA_ARGS_KEY))


def generation_defaults() -> dict[str, Any]:
    """Per-model sampling defaults for VLLM_DS41_LOOP_MODEL requests, or {}."""
    raw = _read_env("VLLM_DS41_LOOP_GENERATION_DEFAULTS")
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"VLLM_DS41_LOOP_GENERATION_DEFAULTS is not valid JSON: {raw!r}"
        ) from exc
    if not isinstance(parsed, dict):
        raise ValueError(
            f"VLLM_DS41_LOOP_GENERATION_DEFAULTS must be a JSON object, got {type(parsed).__name__}"
        )
    unknown = sorted(set(parsed) - _ALLOWED_DEFAULTS)
    if unknown:
        raise ValueError(
            f"VLLM_DS41_LOOP_GENERATION_DEFAULTS has unsupported keys {unknown}"
        )
    for key, val in parsed.items():
        if (
            isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not math.isfinite(val)
        ):
            raise ValueError(
                f"VLLM_DS41_LOOP_GENERATION_DEFAULTS[{key!r}] must be a finite number, got {val!r}"
            )
        if key == "temperature" and val < 0:
            raise ValueError(
                f"VLLM_DS41_LOOP_GENERATION_DEFAULTS['temperature'] must be >= 0, got {val!r}"
            )
        if key == "top_p" and not (0 < val <= 1):
            raise ValueError(
                f"VLLM_DS41_LOOP_GENERATION_DEFAULTS['top_p'] must be in (0, 1], got {val!r}"
            )
        if key == "min_p" and not (0 <= val <= 1):
            raise ValueError(
                f"VLLM_DS41_LOOP_GENERATION_DEFAULTS['min_p'] must be in [0, 1], got {val!r}"
            )
        if key == "top_k" and (not isinstance(val, int) or val < -1):
            raise ValueError(
                f"VLLM_DS41_LOOP_GENERATION_DEFAULTS['top_k'] must be an int >= -1, got {val!r}"
            )
    return parsed


def sampling_defaults(
    model_name: str | None, base_defaults: dict[str, Any]
) -> dict[str, Any]:
    """Return sampling defaults for ``model_name``: loop defaults merged over
    ``base_defaults`` for VLLM_DS41_LOOP_MODEL, otherwise ``base_defaults`` unchanged."""
    if not is_loop_model(model_name):
        return base_defaults
    overrides = generation_defaults()
    if not overrides:
        return base_defaults
    return {**base_defaults, **overrides}


__all__ = [
    "BLOCK_HASH_KEY",
    "EXTRA_ARGS_KEY",
    "generation_defaults",
    "is_loop_model",
    "is_marked",
    "loop_model",
    "mark",
    "sampling_defaults",
]
