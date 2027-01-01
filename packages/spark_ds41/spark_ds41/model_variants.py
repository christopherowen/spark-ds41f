# SPDX-License-Identifier: Apache-2.0
"""What vLLM's Rust API server has to know about the served names that run more than the stock model.

The Python server asks ``weightless``, ``lite`` and ``lora_endpoint`` for each request. The Rust server
gets one table at its start (``--model-variants``): per name the mark the engine looks for in
``extra_args``, the sampling defaults and, for lite, the reasoning effort. The rules stay in those
three modules; the engine reads the marks as before, and so keeps the cached blocks of the names apart.
"""

from __future__ import annotations

from typing import Any

from spark_ds41 import lite
from spark_ds41.direct_io import lora_endpoint, weightless


def model_variants(vllm_config: Any) -> dict[str, dict[str, Any]]:
    """The table for ``vllm_config``, by served model name."""
    table: dict[str, dict[str, Any]] = {}

    def add(name: str | None, mark: str, defaults: dict[str, Any], effort: str | None = None) -> None:
        # As in BaseServing._mark_steering: LoRA goes before lite, lite before steering.
        if name is None or name in table:
            return
        defaults = dict(defaults)
        if defaults.get("top_k") == -1:
            defaults["top_k"] = 0  # "all tokens" has one spelling in Rust
        table[name] = {"mark": mark, "sampling_defaults": defaults}
        if effort is not None:
            table[name]["reasoning_effort"] = effort

    add(lora_endpoint.lora_model(), lora_endpoint.EXTRA_ARGS_KEY, lora_endpoint.generation_defaults())
    config = lite.get_lite_config(vllm_config)
    if config.enabled:
        add(config.served_model_name, lite.EXTRA_ARGS_KEY, config.generation_defaults_dict, config.reasoning_effort)
    add(weightless.steered_model(), weightless.EXTRA_ARGS_KEY, weightless.generation_defaults())
    return table


__all__ = ["model_variants"]
