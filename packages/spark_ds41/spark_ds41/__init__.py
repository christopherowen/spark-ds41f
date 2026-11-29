# SPDX-License-Identifier: Apache-2.0
"""Spark GB10 DeepSeek-V4.1 runtime package."""

from __future__ import annotations

import logging


def _configure_logging() -> None:
    """Attach vLLM's logging handlers/level to the ``spark_ds41`` namespace."""
    try:
        import vllm.logger  # noqa: F401
    except Exception:  # noqa: BLE001
        return
    vllm_logger = logging.getLogger("vllm")
    pkg_logger = logging.getLogger(__name__)
    if not pkg_logger.handlers and vllm_logger.handlers:
        for handler in vllm_logger.handlers:
            pkg_logger.addHandler(handler)
        pkg_logger.setLevel(vllm_logger.level)
        pkg_logger.propagate = False


_configure_logging()
