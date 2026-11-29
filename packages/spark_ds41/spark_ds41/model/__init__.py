# SPDX-License-Identifier: Apache-2.0
"""Spark DS4.1 SM120-family model backends."""

from __future__ import annotations

import importlib

__all__ = ["DSparkDeepseekV4ForCausalLM", "DeepseekV41ForCausalLM"]


def __getattr__(name: str):
    if name == "DeepseekV41ForCausalLM":
        mod = importlib.import_module("spark_ds41.model.vl_model")
    elif name == "DSparkDeepseekV4ForCausalLM":
        mod = importlib.import_module("spark_ds41.model.dspark")
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    val = getattr(mod, name)
    globals()[name] = val
    return val
