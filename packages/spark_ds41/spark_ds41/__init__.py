# SPDX-License-Identifier: Apache-2.0
"""Spark GB10 DeepSeek-V4.1 runtime package."""

from __future__ import annotations

from functools import cache
import logging
import os


@cache
def is_sm120_family() -> bool:
    """Return True on SM120-family GPUs (GB10 SM121, RTX 5090/PRO 6000 SM120)
    via NVML without initializing libcudart."""
    try:
        from vllm.platforms import current_platform

        return bool(
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
        )
    except Exception:  # noqa: BLE001
        return False


def use_tilelang_runner_kernels() -> bool:
    """Return True when SM120-family TileLang runner/sampling kernels are enabled."""
    return (
        os.environ.get("VLLM_TILELANG_RUNNER_KERNELS", "1")
        not in ("0", "false", "False")
        and is_sm120_family()
    )


def _configure_logging() -> None:
    """Attach vLLM's logging handlers/level to the ``spark_ds41`` namespace."""
    try:
        import vllm.envs as vllm_envs
        import vllm.logger as vllm_logger_module
    except Exception:  # noqa: BLE001
        return
    default_loggers = vllm_logger_module.DEFAULT_LOGGING_CONFIG.get("loggers")
    if isinstance(default_loggers, dict) and __name__ not in default_loggers:
        default_loggers[__name__] = {
            "handlers": ["vllm"],
            "level": vllm_envs.VLLM_LOGGING_LEVEL,
            "propagate": False,
        }
    vllm_logger = logging.getLogger("vllm")
    pkg_logger = logging.getLogger(__name__)
    if not pkg_logger.handlers and vllm_logger.handlers:
        for handler in vllm_logger.handlers:
            pkg_logger.addHandler(handler)
        pkg_logger.setLevel(vllm_logger.level)
        pkg_logger.propagate = False


_configure_logging()
