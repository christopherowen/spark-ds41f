# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""L2 weight prefetch for DeepSeek V4.1 decode on GB10.

Decode projections stream their weights from LPDDR5X, while each layer also
runs serial latency-bound work (sparse-MLA preparation, TP all-reduces, mHC,
routing) that leaves device memory idle. GB10 has a 24 MB L2, enough for one
layer's pair of attention projections. Each window issues bulk L2 prefetches
for the next projections on a side stream (the GLM-5.3 prefetcher), so those
GEMMs read L2 instead of DRAM. Cache hints only; numerics are unchanged.

At a fixed eight-row verifier, TP4 decode cycles fall from 49.36 to 47.45 ms
(4 prefetch CTAs). Issuing FFN/NEXT after their all-reduces loses the window
(49.13 ms); WO alone is nearly neutral (49.12 ms) because the fill slows the
latency-bound sparse-MLA preparation kernels it overlaps.

Windows per decoder layer, in fill order on the one prefetch stream (a window
issued while the one before it still fills starts when that one ends):
  WO    after the query up-projection: this layer's WO-A and WO-B. A layer that
        owns a compressor (and an indexer) issues it right after the compressor
        instead: issued after Q-B, its lines did not survive the compressor's
        projection, and WO-A ran at DRAM speed with its fill long done.
  COMP  an owner layer's compressor projection, after Q-B in WO's place. (The
        indexer's projections after it gained nothing in this window: the WO
        fill behind it evicted them before they ran.)
  FFN   before the attention all-reduce: router, mHC FFN mix, shared expert
  NEXT  before the MoE all-reduce: next layer's mHC attention mix, fused
        Q-A/KV and Q-B projections, and indexer projections. An Engram layer
        runs its projection before anything NEXT holds, and NEXT's lines did not
        survive it: that layer issues NEXT between its Engram projection's GEMM
        and all-gather instead.
  ENGRAM  before the MoE all-reduce ahead of an Engram layer, in NEXT's place:
        the first bytes of its Engram projection, over the all-reduce, mHC post
        and row wait.

A window issued before the lines of the one ahead of it are read evicts those
unread lines: the consumers' reads keep the lines they read, so the unread ones
are the oldest. Issuing WO right after the fused Q-A/KV or FFN between WO-A and
WO-B made forty TP4 decode layers 8-10% slower on one GB10; the owner and Engram
points made them 1.6% faster at one stream, 0.7% at eight and 0.3% at sixteen,
spin kernels standing in for the attention core and all-reduces
(experiments/2026-10-26-l2-prefetch-schedule in spark-ds41f).

A window can take a different budget in a band of row counts. WO (and COMP, which
takes WO's budget) fills while the sparse-MLA preparation kernels run, and what the
fill costs them grows with the rows while what it saves the projections does not: at
TP4 on four GB10s, 24 and 32 rows (the 32-row decode tile tier) were 2.4-2.7% and
1.5% faster with 10 MB than with 15 MB, and 1x2 rows 1.9% slower
(experiments/2026-11-13-l2-prefetch-row-bands in spark-ds41f). The forward issues the
plan its row count selects, so a captured graph holds its own row count's plan.

Configuration (``vllm_config.additional_config["l2_prefetch"]``):
  enabled     enable L2 prefetch on SM121 (GB10)
  wo_mb       WO / COMP window budget in MB (default: 15)
  ffn_mb      FFN window budget in MB (default: 12)
  next_mb     NEXT / ENGRAM window budget in MB (default: 12)
  grid        issuing TileLang CTA count (default: 1 on SM121)
  wo_bands    WO and COMP budgets by row count, e.g. "17-32=10"
"""

from __future__ import annotations

from collections.abc import Mapping
import contextlib
import os
from typing import Any

import torch

from vllm.logger import init_logger
from spark_ds41.cluster_features import _parse_bool, get_additional_config
from spark_ds41.tilelang import l2_prefetch_base as _l2pf

logger = init_logger(__name__)

Segment = _l2pf.Segment

DEFAULT_PERSIST_L2 = 0  # preserve driver default (4.5 MiB on GB10) unless overridden


def _is_sm121() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() >= (12, 1)


def _enabled() -> bool:
    if not torch.cuda.is_available():
        return False
    raw = os.getenv("VLLM_DS41_L2_PREFETCH")
    if raw is not None:
        return raw != "0"
    return torch.cuda.get_device_capability() == (12, 1)


def _persisting_l2_env() -> str | None:
    for name in (
        "VLLM_L2_PREFETCH_PERSIST_MB",
        "VLLM_DS41_L2_PREFETCH_PERSIST_MB",
    ):
        raw = os.getenv(name)
        if raw is not None:
            return raw
    return None


def persisting_l2_bytes(raw: str | None, max_bytes: int) -> int:
    """Resolve persisting-L2 set-aside bytes clamped to ``[0, max_bytes]``.

    ``raw=None`` defaults to ``DEFAULT_PERSIST_L2`` (12 MiB) on SM121+ (GB10)
    and 0 elsewhere. Numeric values are MiB; ``"max"``/``"all"`` maps to
    ``max_bytes``; ``"0"``/``"off"``/``"none"``/``"false"`` disables it.
    """
    if max_bytes <= 0:
        return 0
    if raw is None:
        want = DEFAULT_PERSIST_L2 if _is_sm121() else 0
        return min(want, int(max_bytes))
    value = raw.strip().lower()
    if value in ("", "0", "off", "none", "false"):
        return 0
    if value in ("max", "all"):
        return int(max_bytes)
    try:
        want = int(float(value) * (1024 * 1024))
    except ValueError:
        logger.warning(
            "[l2_prefetch] ignoring VLLM_L2_PREFETCH_PERSIST_MB=%r "
            "(expected MiB, max or 0)",
            raw,
        )
        return 0
    return max(0, min(want, int(max_bytes)))


def _resolve_default_persist_l2() -> int:
    raw = _persisting_l2_env()
    if raw is None:
        return DEFAULT_PERSIST_L2 if _is_sm121() else 0
    value = raw.strip().lower()
    if value in ("", "0", "off", "none", "false"):
        return 0
    if value in ("max", "all"):
        return -1
    try:
        return max(0, int(float(value) * (1024 * 1024)))
    except ValueError:
        return 0


ENABLED = _enabled()
PERSIST_L2 = _resolve_default_persist_l2()
BUDGET_WO = _l2pf._mb("VLLM_DS41_L2_PREFETCH_WO_MB", "15")
BUDGET_FFN = _l2pf._mb("VLLM_DS41_L2_PREFETCH_FFN_MB", "12")
BUDGET_NEXT = _l2pf._mb("VLLM_DS41_L2_PREFETCH_NEXT_MB", "12")

_persisting_l2_applied: dict[int, int] = {}
_persist_dirty: bool = False


def configure_persisting_l2(
    device: torch.device | None = None,
    request: str | None = None,
) -> int:
    """Size the persisting-L2 set-aside of ``device``'s primary context.

    Defaults to 12 MiB (clamped to the device maximum) on SM121+ (GB10),
    overridable via ``VLLM_L2_PREFETCH_PERSIST_MB``. Applied once per device
    when ``request=None``; explicit requests are always applied.
    """
    if not torch.cuda.is_available():
        return 0
    idx = (
        device.index
        if device is not None and device.index is not None
        else torch.cuda.current_device()
    )
    if request is None and idx in _persisting_l2_applied:
        return _persisting_l2_applied[idx]
    env_raw = _persisting_l2_env() if request is None else request
    applied = 0
    try:
        from cuda.bindings import driver as cu

        def check(result, what: str):
            if result[0] != cu.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"{what} failed: {result[0]}")
            return result[1] if len(result) > 1 else None

        dev = check(cu.cuDeviceGet(idx), "cuDeviceGet")
        attr = cu.CUdevice_attribute
        l2_bytes = check(
            cu.cuDeviceGetAttribute(attr.CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, dev),
            "cuDeviceGetAttribute(L2_CACHE_SIZE)",
        )
        max_bytes = check(
            cu.cuDeviceGetAttribute(
                attr.CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, dev
            ),
            "cuDeviceGetAttribute(MAX_PERSISTING_L2_CACHE_SIZE)",
        )
        want = persisting_l2_bytes(env_raw, max_bytes)
        want_fetch_gran = 128 if _is_sm121() else 0
        applied_fetch_gran = 0
        if want > 0 or env_raw is not None or want_fetch_gran > 0:
            limit = cu.CUlimit.CU_LIMIT_PERSISTING_L2_CACHE_SIZE
            ctx = check(cu.cuDevicePrimaryCtxRetain(dev), "cuDevicePrimaryCtxRetain")
            check(cu.cuCtxPushCurrent(ctx), "cuCtxPushCurrent")
            try:
                if want > 0 or env_raw is not None:
                    check(cu.cuCtxSetLimit(limit, want), "cuCtxSetLimit")
                    applied = int(check(cu.cuCtxGetLimit(limit), "cuCtxGetLimit"))
                if want_fetch_gran > 0:
                    gran_limit = cu.CUlimit.CU_LIMIT_MAX_L2_FETCH_GRANULARITY
                    if cu.cuCtxSetLimit(gran_limit, want_fetch_gran)[0] == cu.CUresult.CUDA_SUCCESS:
                        res_g = cu.cuCtxGetLimit(gran_limit)
                        if res_g[0] == cu.CUresult.CUDA_SUCCESS:
                            applied_fetch_gran = int(res_g[1])
            finally:
                cu.cuCtxPopCurrent()
                cu.cuDevicePrimaryCtxRelease(dev)
        logger.info(
            "[l2_prefetch] persisting L2 set-aside on cuda:%d: L2 %.1f MiB, "
            "max %.1f MiB, requested %.1f MiB, now %.1f MiB (L2 fetch gran=%dB)",
            idx,
            l2_bytes / (1024 * 1024),
            max_bytes / (1024 * 1024),
            want / (1024 * 1024),
            applied / (1024 * 1024),
            applied_fetch_gran,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "[l2_prefetch] persisting L2 set-aside not applied on cuda:%d: %s",
            idx,
            exc,
        )
        applied = 0
    if request is None:
        _persisting_l2_applied[idx] = applied
        _l2pf._persisting_l2_applied[idx] = applied
    return applied


def mark_persisting_l2_dirty() -> None:
    """Record that decode L2 prefetch ran (including via CUDA graph replay)."""
    global _persist_dirty
    if ENABLED:
        _persist_dirty = True


def reset_persisting_l2() -> bool:
    """Clear persisting-L2 evict_last lines before prefill GEMMs run."""
    global _persist_dirty
    if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
        return False
    try:
        from cuda.bindings import driver as cu

        (rc,) = cu.cuCtxResetPersistingL2Cache()
        if rc != cu.CUresult.CUDA_SUCCESS:
            logger.warning(
                "[l2_prefetch] cuCtxResetPersistingL2Cache failed: %s", rc
            )
            return False
    except Exception as exc:  # noqa: BLE001
        logger.warning("[l2_prefetch] cuCtxResetPersistingL2Cache failed: %s", exc)
        return False
    _persist_dirty = False
    return True


def maybe_reset_persisting_l2(num_tokens: int) -> bool:
    """Reset persisting-L2 lines once on transition from decode to prefill."""
    if not ENABLED or not _persist_dirty or num_tokens <= _l2pf._MAX_TOKENS:
        return False
    return reset_persisting_l2()


def parse_row_bands(raw: str | None) -> tuple[tuple[int, int, int], ...]:
    """``"17-32=10,65-96=12.5"`` as ``(first row count, last, budget in bytes)``
    bands, in row order. A band may name one row count (``"24=10"``); megabytes are
    decimal, as the window budgets are. Bands may not overlap."""
    bands = []
    for item in (raw or "").split(","):
        item = item.strip()
        if not item:
            continue
        try:
            rows, megabytes = item.split("=")
            first, _, last = rows.partition("-")
            band = (int(first), int(last or first), int(float(megabytes) * 1e6))
        except ValueError:
            raise ValueError(
                f"L2 prefetch row band {item!r}: expected first-last=megabytes"
            ) from None
        if not 1 <= band[0] <= band[1] or band[2] < 0:
            raise ValueError(
                f"L2 prefetch row band {item!r}: rows or budget out of range"
            )
        bands.append(band)
    bands.sort()
    for (_, last, _), (first, _, _) in zip(bands, bands[1:]):
        if first <= last:
            raise ValueError(f"L2 prefetch row bands overlap at {first} rows: {raw!r}")
    return tuple(bands)


# A malformed value stops the worker at import: a band that silently did not apply
# would look like a budget that does nothing.
WO_BANDS = parse_row_bands(os.getenv("VLLM_DS41_L2_PREFETCH_WO_BANDS"))
_CONFIGURED_FROM_VLLM_CONFIG: bool = False


def configure_from_vllm_config(vllm_config: Any = None) -> None:
    """Apply ``additional_config['l2_prefetch']`` when present, falling back to env."""
    global ENABLED, BUDGET_WO, BUDGET_FFN, BUDGET_NEXT, WO_BANDS
    global _CONFIGURED_FROM_VLLM_CONFIG
    cfg = get_additional_config(vllm_config).get("l2_prefetch")
    if isinstance(cfg, Mapping):
        if "enabled" in cfg and cfg["enabled"] is not None:
            ENABLED = _parse_bool(cfg["enabled"], True) and torch.cuda.is_available()
        else:
            ENABLED = _enabled()
        _l2pf.ENABLED = ENABLED
        BUDGET_WO = (
            int(float(cfg["wo_mb"]) * 1e6)
            if cfg.get("wo_mb") is not None
            else _l2pf._mb("VLLM_DS41_L2_PREFETCH_WO_MB", "15")
        )
        BUDGET_FFN = (
            int(float(cfg["ffn_mb"]) * 1e6)
            if cfg.get("ffn_mb") is not None
            else _l2pf._mb("VLLM_DS41_L2_PREFETCH_FFN_MB", "12")
        )
        BUDGET_NEXT = (
            int(float(cfg["next_mb"]) * 1e6)
            if cfg.get("next_mb") is not None
            else _l2pf._mb("VLLM_DS41_L2_PREFETCH_NEXT_MB", "12")
        )
        if cfg.get("grid") is not None:
            _l2pf.set_grid(int(cfg["grid"]))
        else:
            _l2pf.set_grid(_l2pf._default_grid())
        if "wo_bands" in cfg:
            WO_BANDS = parse_row_bands(cfg.get("wo_bands"))
        else:
            WO_BANDS = parse_row_bands(os.getenv("VLLM_DS41_L2_PREFETCH_WO_BANDS"))
        _CONFIGURED_FROM_VLLM_CONFIG = True
    elif _CONFIGURED_FROM_VLLM_CONFIG:
        ENABLED = _enabled()
        _l2pf.ENABLED = ENABLED
        BUDGET_WO = _l2pf._mb("VLLM_DS41_L2_PREFETCH_WO_MB", "15")
        BUDGET_FFN = _l2pf._mb("VLLM_DS41_L2_PREFETCH_FFN_MB", "12")
        BUDGET_NEXT = _l2pf._mb("VLLM_DS41_L2_PREFETCH_NEXT_MB", "12")
        _l2pf.set_grid(_l2pf._default_grid())
        WO_BANDS = parse_row_bands(os.getenv("VLLM_DS41_L2_PREFETCH_WO_BANDS"))
        _CONFIGURED_FROM_VLLM_CONFIG = False


configure_from_vllm_config()


class RowBandPlans:
    """One window's plans by the forward's row count: ``default`` outside every band."""

    __slots__ = ("default", "bands")

    def __init__(self, default, bands):
        self.default = default
        self.bands = tuple(bands)

    def select(self, rows: int):
        for first, last, plan in self.bands:
            if first <= rows <= last:
                return plan
        return self.default

    def describe(self) -> str:
        text = self.default.describe() if self.default is not None else "-"
        for first, last, plan in self.bands:
            size = f"{plan.total_bytes / 1e6:.1f} MB" if plan is not None else "-"
            text += f" [{first}-{last} rows: {size}]"
        return text


def linear_segments(name: str, linear: torch.nn.Module | None) -> list[Segment]:
    """Bytes read by a V4.1 linear at decode: its weight (or TP decode shard), and
    its scale words."""
    if linear is None:
        return []
    weight = getattr(linear, "shard_weight", getattr(linear, "weight", None))
    weight_sf = getattr(
        linear, "shard_weight_sf", getattr(linear, "tilelang_weight_sf", None)
    )
    segments = [
        _l2pf.tensor_segment(f"{name}.weight", weight),
        # Scale bytes beside the weight: packed 32-row block words, or WO-A's
        # raw 32x32 exponent grid. The GEMM indexes either with row // 32.
        _l2pf.tensor_segment(
            f"{name}.tilelang_weight_sf",
            weight_sf,
            min_bytes=0,
        ),
    ]
    return [segment for segment in segments if segment is not None]


def param_segments(name: str, owner: object, attrs: tuple[str, ...]) -> list[Segment]:
    out = []
    for attr in attrs:
        segment = _l2pf.tensor_segment(
            f"{name}.{attr}", getattr(owner, attr, None), min_bytes=0
        )
        if segment is not None:
            out.append(segment)
    return out


def make_plan(segments: list[Segment], budget: int, device: torch.device):
    seen: set[int] = set()
    unique = []
    for segment in segments:
        if segment[1] not in seen:
            seen.add(segment[1])
            unique.append(segment)
    plan, _ = _l2pf.make_plan(unique, budget, device)
    return plan


def make_wo_plan(segments: list[Segment], device: torch.device):
    """The WO or COMP window's plan: ``BUDGET_WO``, and each row band's budget where
    ``VLLM_DS41_L2_PREFETCH_WO_BANDS`` names one. Without bands this is ``make_plan``'s
    plan itself."""
    default = make_plan(segments, BUDGET_WO, device)
    if not WO_BANDS:
        return default
    return RowBandPlans(
        default,
        [
            (first, last, make_plan(segments, budget, device))
            for first, last, budget in WO_BANDS
        ],
    )


def warmup() -> bool:
    if not ENABLED:
        return False
    if torch.cuda.is_available():
        configure_persisting_l2(torch.device("cuda", torch.cuda.current_device()))
    return _l2pf._get_launcher() is not None


def kernel_calls() -> list:
    """The TileLang prefetch kernel's call, as ``warmup`` makes it."""
    if not ENABLED:
        return []
    from spark_ds41.tilelang import prepare
    from spark_ds41.tilelang.l2_prefetch_kernel import l2_prefetch_kernel

    return [
        prepare.call(l2_prefetch_kernel, _l2pf._GRID, _l2pf._BLOCK, _l2pf._CHUNK_BYTES)
    ]


_suppressed: bool = False


@contextlib.contextmanager
def suppress_for_step(suppressed: bool):
    """Suppress L2 prefetch issues for the duration of a large prefill forward.

    During a CED prefill step whose input chunk exceeds ``_MAX_TOKENS``,
    compaction at the encoder/decoder boundary reduces the active row count to
    the small decoder tail (1..128 rows). Without step-level suppression, every
    decoder layer would issue eager L2 prefetch kernels and dirty persisting L2
    even though the step is a compute-bound prefill chunk.
    """
    global _suppressed
    if not suppressed:
        yield
        return
    prev = _suppressed
    _suppressed = True
    try:
        yield
    finally:
        _suppressed = prev


def issue(plan: _l2pf.L2PrefetchPlan | RowBandPlans | None, num_tokens: int) -> None:
    if not ENABLED or _suppressed:
        return
    if num_tokens > _l2pf._MAX_TOKENS:
        maybe_reset_persisting_l2(num_tokens)
        return
    if isinstance(plan, RowBandPlans):
        # Chosen as the window is issued: under capture, once for the graph's rows.
        plan = plan.select(num_tokens)
    if plan is not None and plan.segs is not None:
        dev = plan.segs.device
        if isinstance(dev, torch.device) and dev.type == "cuda":
            configure_persisting_l2(dev)
        _l2pf.L2Prefetcher.get(dev).issue(plan, num_tokens)
        mark_persisting_l2_dirty()


def join() -> None:
    if not ENABLED:
        return
    for prefetcher in list(_l2pf.L2Prefetcher._instances.values()):
        prefetcher.join()
