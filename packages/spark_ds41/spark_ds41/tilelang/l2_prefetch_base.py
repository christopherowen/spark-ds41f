# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bulk L2 weight prefetch runtime and segment planning on SM120-family GPUs.

Issues ``cp.async.bulk.prefetch.L2`` with an ``evict_last`` cache policy for
upcoming dense weights on a side stream inside latency-bound windows, sized so
fills finish before routed-expert or projection streams start. Numerics are
untouched (cache hints only). The side stream is forked per window and rejoined
once at the end of the model forward, which is valid in FULL cudagraph captures
and eager runs; inside a breakable (PIECEWISE) capture the wrapper ends the
capture segment at eager ops, so prefetch is skipped there.
"""

from __future__ import annotations

import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_MIN_BYTES = 64 * 1024
_SLICE_BYTES = 4096
_CHUNK_BYTES = 65536
_BURST_CHUNKS = 2
_PACE_DELAY_NS = 200
_BLOCK = 32
_MAX_TOKENS = 256
# Caches and lookup tables are either written immediately before use or read
# sparsely. Streaming them into L2 would evict projection weights without
# shortening their own critical path.
_GLOBAL_SKIP = (
    "rotary_emb",
    "cos_sin_cache",
    "kv_cache",
    "block_table",
    "buffer",
    "inv_freq",
    "cache",
)


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("[l2_prefetch] ignoring %s=%r", name, raw)
        return default


def _mb(name: str, default: str) -> int:
    raw = os.getenv(name, default)
    try:
        return int(float(raw) * 1e6)
    except ValueError:
        logger.warning("[l2_prefetch] ignoring %s=%r", name, raw)
        return int(float(default) * 1e6)


def _default_grid() -> int:
    return _int_env(
        "VLLM_L2_PREFETCH_GRID",
        1
        if torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 1)
        else 16,
    )


# Issuing CTA count with 64 KiB bulk-prefetch chunks and %globaltimer pacing
# avoids overflowing GB10's hardware TMA prefetch FIFO while leaving device-memory
# headroom for latency-bound kernels running beside the prefetch.
_GRID = _default_grid()
PERSIST_L2 = "0"

Segment = tuple[str, int, int]  # (name, ptr, bytes)


def _platform_enabled() -> bool:
    return bool(
        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12
    )


ENABLED = _platform_enabled()


# ---------------------------------------------------------------------------
# Bulk L2 prefetch launcher (TileLang)
# ---------------------------------------------------------------------------

_compiled = None
_compiled_grid: int | None = None
_compile_failed = False


def set_grid(grid: int) -> None:
    """Update issuing CTA grid count and invalidate cached launcher on change."""
    global _GRID, _compiled, _compiled_grid, _compile_failed
    new_grid = max(1, int(grid))
    if new_grid != _GRID:
        _GRID = new_grid
        if _compiled_grid != new_grid:
            _compiled = None
            _compiled_grid = None
            _compile_failed = False


def _get_launcher():
    """Compile once (shape-dynamic segment table); returns a callable
    (segs_tensor, cuda_stream_handle) -> None, or None if unavailable."""
    global _compiled, _compiled_grid, _compile_failed
    if _compiled is not None and _compiled_grid == _GRID:
        return _compiled
    if _compile_failed and _compiled_grid == _GRID:
        return None
    from spark_ds41.tilelang.l2_prefetch_kernel import compile_launcher

    _compiled = compile_launcher(_GRID, _BLOCK, _CHUNK_BYTES)
    _compiled_grid = _GRID
    _compile_failed = False
    logger.info(
        "[l2_prefetch] TileLang kernel ready (grid=%d block=%d chunk=%d)",
        _GRID,
        _BLOCK,
        _CHUNK_BYTES,
    )
    return _compiled


# ---------------------------------------------------------------------------
# Planning helpers
# ---------------------------------------------------------------------------


def tensor_segment(
    name: str, tensor: torch.Tensor | None, min_bytes: int = 16
) -> Segment | None:
    """Describe one contiguous CUDA tensor for a cache-hint plan.

    The prefetch kernel accepts byte ranges and does not dereference model
    metadata. Rejecting unsupported storage here keeps every recorded segment
    valid for graph replay.
    """
    if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda:
        return None
    nbytes = tensor.numel() * tensor.element_size()
    ptr = tensor.data_ptr()
    if not tensor.is_contiguous():
        # A transposed or sliced parameter can still provide a valid storage
        # range for cache hints. Limit the hint to bytes following the view's
        # storage offset so the prefetch never crosses its allocation.
        try:
            storage_bytes = tensor.untyped_storage().nbytes()
            offset_bytes = tensor.storage_offset() * tensor.element_size()
        except Exception:  # noqa: BLE001
            return None
        available_bytes = storage_bytes - offset_bytes
        if available_bytes < 16:
            return None
        nbytes = min(nbytes, available_bytes)
    if nbytes < max(int(min_bytes), 16) or ptr % 16 != 0:
        return None
    return name, ptr, nbytes


def segments_of(
    module: torch.nn.Module,
    prefix: str = "",
    skip: tuple[str, ...] = (),
    min_bytes: int | None = None,
    include_attrs: bool = True,
) -> list[Segment]:
    """CUDA tensor storage ranges owned by ``module``.

    ``min_bytes`` permits latency-sensitive scalar and normalization weights
    to accompany a larger projection in the same launch. The default retains
    the 64 KiB floor used for projection-only plans. Buffers and plain tensor
    attributes are included because quantization backends may store processed
    weights outside ``Parameter`` objects.
    """
    out: list[Segment] = []
    seen: set[int] = set()
    floor = _MIN_BYTES if min_bytes is None else int(min_bytes)

    def add(name: str, t: torch.Tensor) -> None:
        segment = tensor_segment(name, t, floor)
        if segment is None:
            return
        _, ptr, _ = segment
        if ptr in seen:
            return
        if any(s in name for s in skip) or any(s in name for s in _GLOBAL_SKIP):
            return
        seen.add(ptr)
        out.append(segment)

    for name, p in module.named_parameters():
        add(f"{prefix}{name}", p.data)
    for module_name, child in module.named_modules():
        owner = f"{module_name}." if module_name else ""
        for name, buffer in child.named_buffers(recurse=False):
            if name in child._non_persistent_buffers_set:
                continue
            add(f"{prefix}{owner}{name}", buffer)
    if include_attrs:
        for module_name, child in module.named_modules():
            for attr, tensor in vars(child).items():
                if attr.startswith("_") or not isinstance(tensor, torch.Tensor):
                    continue
                owner = f"{module_name}." if module_name else ""
                add(f"{prefix}{owner}{attr}", tensor)
    return out


def take_budget(
    segments: list[Segment], budget: int
) -> tuple[list[Segment], list[Segment]]:
    """Split segments into (fits in budget, remainder); the straddling segment
    is sliced so no byte is prefetched twice."""
    taken: list[Segment] = []
    rest: list[Segment] = []
    used = 0
    for name, ptr, nbytes in segments:
        if used >= budget:
            rest.append((name, ptr, nbytes))
            continue
        room = budget - used
        if nbytes <= room:
            taken.append((name, ptr, nbytes))
            used += nbytes
        else:
            head = room - (room % _SLICE_BYTES)
            if head > 0:
                taken.append((name + "[head]", ptr, head))
                used += head
            rest.append((name + "[tail]", ptr + head, nbytes - head))
    return taken, rest


class L2PrefetchPlan:
    """Device-resident [ptr, bytes] table for one prefetch launch."""

    __slots__ = ("segs", "nseg", "total_bytes", "names")

    def __init__(self, segments: list[Segment], device: torch.device):
        segments = [s for s in segments if s[2] >= 16]
        self.nseg = len(segments)
        self.total_bytes = sum(s[2] for s in segments)
        self.names = [f"{n}:{b / 1e6:.1f}MB" for n, _, b in segments]
        flat = [v for _, ptr, nbytes in segments for v in (ptr, nbytes)]
        self.segs = (
            torch.tensor(flat, dtype=torch.int64, device=device) if flat else None
        )

    def describe(self) -> str:
        return f"{self.nseg} segs {self.total_bytes / 1e6:.1f} MB: " + ", ".join(
            self.names[:8]
        )


def make_plan(
    segments: list[Segment], budget: int, device: torch.device
) -> tuple[L2PrefetchPlan | None, list[Segment]]:
    taken, rest = take_budget(segments, budget)
    plan = L2PrefetchPlan(taken, device)
    return (plan if plan.nseg else None), rest


# ---------------------------------------------------------------------------
# Persisting-L2 set-aside
# ---------------------------------------------------------------------------


def persisting_l2_request(raw: str | None, max_bytes: int) -> int:
    """Bytes of persisting-L2 set-aside to request for ``raw``.

    ``max`` maps to ``max_bytes`` (the device attribute), a number is
    megabytes clamped to ``[0, max_bytes]``, and empty/0/off/invalid values
    map to 0 (do not touch the driver default).
    """
    if raw is None or max_bytes <= 0:
        return 0
    value = raw.strip().lower()
    if value in ("", "0", "off", "none", "false"):
        return 0
    if value in ("max", "all"):
        return int(max_bytes)
    try:
        want = int(float(value) * 1e6)
    except ValueError:
        logger.warning(
            "[l2_prefetch] ignoring persisting L2 request=%r "
            "(expected megabytes, max or 0)",
            raw,
        )
        return 0
    return max(0, min(want, int(max_bytes)))


_persisting_l2_applied: dict[int, int] = {}


def configure_persisting_l2(device: torch.device, request: str | None = None) -> int:
    """Size the persisting-L2 set-aside of ``device``'s primary context."""
    idx = (
        device.index
        if device.index is not None
        else torch.accelerator.current_device_index()
    )
    if request is None and idx in _persisting_l2_applied:
        return _persisting_l2_applied[idx]
    raw = PERSIST_L2 if request is None else request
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
        want = persisting_l2_request(raw, max_bytes)
        if want > 0:
            limit = cu.CUlimit.CU_LIMIT_PERSISTING_L2_CACHE_SIZE
            ctx = check(cu.cuDevicePrimaryCtxRetain(dev), "cuDevicePrimaryCtxRetain")
            check(cu.cuCtxPushCurrent(ctx), "cuCtxPushCurrent")
            try:
                check(cu.cuCtxSetLimit(limit, want), "cuCtxSetLimit")
                applied = int(check(cu.cuCtxGetLimit(limit), "cuCtxGetLimit"))
            finally:
                cu.cuCtxPopCurrent()
                cu.cuDevicePrimaryCtxRelease(dev)
        logger.info(
            "[l2_prefetch] persisting L2 set-aside on cuda:%d: L2 %.0f MB, "
            "max %.0f MB, requested %.0f MB, now %.0f MB",
            idx,
            l2_bytes / 1e6,
            max_bytes / 1e6,
            want / 1e6,
            applied / 1e6,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "[l2_prefetch] persisting L2 set-aside not applied on cuda:%d: %s", idx, exc
        )
        applied = 0
    if request is None:
        _persisting_l2_applied[idx] = applied
    return applied


# ---------------------------------------------------------------------------
# Runtime
# ---------------------------------------------------------------------------


try:
    from vllm.compilation.breakable_cudagraph import (
        BreakableCUDAGraphCapture as _BreakableCUDAGraphCapture,
    )
except Exception:  # noqa: BLE001
    _BreakableCUDAGraphCapture = None  # type: ignore[assignment,misc]

try:
    from vllm.compilation.monitor import (
        is_cudagraph_capturing_enabled as _is_cudagraph_capturing_enabled,
    )
except Exception:  # noqa: BLE001
    _is_cudagraph_capturing_enabled = None  # type: ignore[assignment]


def _prefetch_allowed() -> bool:
    """Use the prefetch stream only in runtime or regular FULL capture.

    Under ``BreakableCUDAGraphCapture``, every ``@eager_break_during_capture``
    ends the active capture segment via ``capture_end()``. Forking the prefetch
    side stream without joining before ``capture_end()`` fails with
    ``cudaErrorStreamCaptureUnjoined``, so breakable capture remains disabled
    unless ``BreakableCUDAGraphCapture`` explicitly guarantees a pre-break
    ``join_if_pending()`` (and even then only while the current stream is
    actively capturing a graph segment, never during an uncaptured eager break).
    """
    if _BreakableCUDAGraphCapture is not None:
        cap = _BreakableCUDAGraphCapture.current()
        if cap is not None:
            if not getattr(cap, "_joins_l2_prefetch_before_break", False):
                return False
            return torch.cuda.is_current_stream_capturing()
    if _is_cudagraph_capturing_enabled is not None:
        return (
            not _is_cudagraph_capturing_enabled()
            or torch.cuda.is_current_stream_capturing()
        )
    return True


class L2Prefetcher:
    """One side stream per device: issue() forks it off the current stream and
    launches the prefetch; join() (model end) rejoins."""

    _instances: dict[int, L2Prefetcher] = {}

    def __init__(self, device: torch.device, persisting_l2_request: str | None = None):
        self.device = device
        self.side = torch.cuda.Stream(device=device)
        self.pending = False
        self.persisting_l2_bytes = configure_persisting_l2(
            device, request=persisting_l2_request
        )

    @classmethod
    def get(cls, device: torch.device | None = None) -> L2Prefetcher:
        idx = (
            device.index
            if device is not None and device.index is not None
            else torch.accelerator.current_device_index()
        )
        inst = cls._instances.get(idx)
        if inst is None:
            inst = cls(torch.device("cuda", idx))
            cls._instances[idx] = inst
        return inst

    def issue(self, plan: L2PrefetchPlan | None, num_tokens: int) -> None:
        if plan is None or plan.segs is None or num_tokens > _MAX_TOKENS:
            return
        launch = _get_launcher()
        if launch is None or not _prefetch_allowed():
            return
        main = torch.cuda.current_stream(self.device)
        self.side.wait_stream(main)
        launch(plan.segs, self.side.cuda_stream)
        self.pending = True

    def join(self) -> None:
        if not self.pending:
            return
        torch.cuda.current_stream(self.device).wait_stream(self.side)
        self.pending = False

    def join_if_pending(self) -> bool:
        """Rejoin the prefetch side stream if a launch is pending.

        Safe to call unconditionally before a breakable CUDA graph capture
        segment ends (``capture_end()``). Returns True iff a pending launch
        was joined.
        """
        if not self.pending:
            return False
        self.join()
        return True


def issue(plan: L2PrefetchPlan | None, num_tokens: int) -> None:
    if ENABLED and plan is not None and plan.segs is not None:
        L2Prefetcher.get(plan.segs.device).issue(plan, num_tokens)


def join_all() -> None:
    """Rejoin every pending prefetch side stream (no-op when nothing was issued)."""
    if not ENABLED:
        return
    for inst in list(L2Prefetcher._instances.values()):
        inst.join()


def join_if_pending() -> bool:
    """Rejoin every pending prefetch side stream; return True if any joined."""
    joined = False
    for inst in list(L2Prefetcher._instances.values()):
        if inst.join_if_pending():
            joined = True
    return joined


def install_breakable_cudagraph_l2_join() -> bool:
    """Wrap ``BreakableCUDAGraphCapture._end_segment`` to join pending L2
    prefetch side streams before ending any captured segment, so L2 weight
    prefetch runs safely inside breakable CUDA graphs (``tp1``/``tp2-*``)."""
    cls = _BreakableCUDAGraphCapture
    if cls is None:
        return False
    if getattr(cls, "_joins_l2_prefetch_before_break", False):
        return True
    orig_end_segment = getattr(cls, "_end_segment", None)
    if orig_end_segment is None:
        return False

    def _end_segment_with_l2_join(self) -> None:
        if getattr(self, "_capturing", False):
            join_if_pending()
        return orig_end_segment(self)

    cls._end_segment = _end_segment_with_l2_join
    cls._joins_l2_prefetch_before_break = True
    return True


__all__ = [
    "ENABLED",
    "PERSIST_L2",
    "L2PrefetchPlan",
    "L2Prefetcher",
    "tensor_segment",
    "segments_of",
    "take_budget",
    "make_plan",
    "issue",
    "join_all",
    "join_if_pending",
    "install_breakable_cudagraph_l2_join",
    "persisting_l2_request",
    "configure_persisting_l2",
    "set_grid",
]
