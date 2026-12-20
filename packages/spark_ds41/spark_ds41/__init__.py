# SPDX-License-Identifier: Apache-2.0
"""Spark GB10 DeepSeek-V4.1 runtime package."""

from __future__ import annotations

import dataclasses
from functools import cache
import logging
from typing import Any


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
    return is_sm120_family()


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


_GRAMMAR_OUTPUT_CLS: type[Any] | None = None


def _build_grammar_output(
    structured_output_request_ids: list[str],
    bitmask: Any,
    extra: dict[str, Any] | None = None,
) -> Any:
    cls = _GRAMMAR_OUTPUT_CLS
    if cls is None:
        from vllm.v1.core.sched.output import GrammarOutput as cls
    if not extra:
        return cls(structured_output_request_ids, bitmask)
    init_names: set[str] = getattr(cls, "_spark_init_extra_names", None) or {
        f.name
        for f in dataclasses.fields(cls)
        if f.init
        and f.name not in ("structured_output_request_ids", "grammar_bitmask")
    }
    init_kwargs = {k: v for k, v in extra.items() if k in init_names}
    out = cls(structured_output_request_ids, bitmask, **init_kwargs)
    for k, v in extra.items():
        if k not in init_names:
            setattr(out, k, v)
    return out


def _grammar_output_from_wire(
    structured_output_request_ids: list[str],
    shape: tuple[int, ...],
    dtype_str: str,
    rows: Any,
    row_data: Any,
    extra: dict[str, Any] | None = None,
) -> Any:
    """Reconstruct a ``GrammarOutput`` from its sparse constraining-row wire payload."""
    import numpy as np

    bitmask = np.full(shape, -1, dtype=np.dtype(dtype_str))
    rows_arr = np.asarray(rows)
    if rows_arr.size > 0:
        bitmask[rows_arr] = np.asarray(row_data)
    return _build_grammar_output(structured_output_request_ids, bitmask, extra)


def _grammar_output_dense_from_wire(
    structured_output_request_ids: list[str],
    bitmask: Any,
    extra: dict[str, Any] | None = None,
) -> Any:
    """Reconstruct a dense ``GrammarOutput`` preserving extra fields."""
    return _build_grammar_output(structured_output_request_ids, bitmask, extra)


def install_sparse_grammar_output_wire(target_cls: type[Any] | None = None) -> bool:
    """Idempotently install sparse constraining-row wire serialization on
    ``GrammarOutput`` so unconstrained (-1) rows are omitted from IPC buffers."""
    global _GRAMMAR_OUTPUT_CLS
    try:
        import numpy as np

        if target_cls is None:
            from vllm.v1.core.sched.output import GrammarOutput as cls
        else:
            cls = target_cls
    except Exception:  # noqa: BLE001
        return False

    _GRAMMAR_OUTPUT_CLS = cls
    if "_spark_sparse_wire_installed" in cls.__dict__:
        return True

    fields = dataclasses.fields(cls)
    known_names = {f.name for f in fields}
    extra_fields = tuple(
        f
        for f in fields
        if f.name not in ("structured_output_request_ids", "grammar_bitmask")
    )
    init_extra_names = {f.name for f in extra_fields if f.init}
    pos_extra_fields = tuple(
        f for f in extra_fields if f.init and not getattr(f, "kw_only", False)
    )

    def _reduce_grammar_output(self: Any) -> Any:
        extra: dict[str, Any] = {}
        for f in extra_fields:
            val = getattr(self, f.name)
            if f.default is dataclasses.MISSING or val is not f.default:
                extra[f.name] = val
        obj_dict = getattr(self, "__dict__", None)
        if obj_dict:
            for k, v in obj_dict.items():
                if k not in known_names:
                    extra[k] = v

        bitmask = self.grammar_bitmask
        if isinstance(bitmask, np.ndarray) and bitmask.ndim == 2:
            rows = np.flatnonzero((bitmask != -1).any(axis=1))
            if len(rows) < bitmask.shape[0]:
                packed = np.ascontiguousarray(bitmask[rows])
                if extra:
                    return (
                        _grammar_output_from_wire,
                        (
                            self.structured_output_request_ids,
                            bitmask.shape,
                            str(bitmask.dtype),
                            rows,
                            packed,
                            extra,
                        ),
                    )
                return (
                    _grammar_output_from_wire,
                    (
                        self.structured_output_request_ids,
                        bitmask.shape,
                        str(bitmask.dtype),
                        rows,
                        packed,
                    ),
                )

        if not extra:
            return (cls, (self.structured_output_request_ids, bitmask))
        if len(pos_extra_fields) == len(extra_fields) and set(extra).issubset(
            init_extra_names
        ):
            return (
                cls,
                (
                    self.structured_output_request_ids,
                    bitmask,
                    *(getattr(self, f.name) for f in pos_extra_fields),
                ),
            )
        return (
            _grammar_output_dense_from_wire,
            (self.structured_output_request_ids, bitmask, extra),
        )

    cls._spark_init_extra_names = init_extra_names  # type: ignore[attr-defined]
    cls.__reduce__ = _reduce_grammar_output  # type: ignore[method-assign]
    cls._spark_sparse_wire_installed = True  # type: ignore[attr-defined]
    return True


_configure_logging()
install_sparse_grammar_output_wire()
try:
    from spark_ds41.worker.headless_watchdog import install_headless_mq_watchdog

    install_headless_mq_watchdog()
except Exception:  # noqa: BLE001
    pass
