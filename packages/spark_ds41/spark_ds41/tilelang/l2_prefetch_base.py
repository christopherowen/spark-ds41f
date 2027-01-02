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

_SLICE_BYTES = 4096
_CHUNK_BYTES = 65536
_BURST_CHUNKS = 2
_PACE_DELAY_NS = 200
_BLOCK = 32
DEFAULT_MAX_TOKENS = 64
_MAX_TOKENS = DEFAULT_MAX_TOKENS
DEFAULT_DECODE_MAX_TOKENS = 256
_DECODE_MAX_TOKENS_ENV = "VLLM_DS41_L2_PREFETCH_DECODE_MAX_TOKENS"


def _parse_decode_max_tokens_env(default: int | None = None) -> int | None:
    raw = os.environ.get(_DECODE_MAX_TOKENS_ENV)
    if raw is None or not raw.strip():
        return default
    stripped = raw.strip()
    try:
        value = int(stripped)
    except ValueError:
        logger.warning(
            "[l2_prefetch] ignoring invalid %s=%r (expected positive integer)",
            _DECODE_MAX_TOKENS_ENV,
            raw,
        )
        return default
    if value < 1:
        logger.warning(
            "[l2_prefetch] ignoring non-positive %s=%r (expected integer >= 1)",
            _DECODE_MAX_TOKENS_ENV,
            raw,
        )
        return default
    return value


_DECODE_MAX_TOKENS_OVERRIDE: int | None = _parse_decode_max_tokens_env()
_DECODE_MAX_TOKENS: int = (
    _DECODE_MAX_TOKENS_OVERRIDE
    if _DECODE_MAX_TOKENS_OVERRIDE is not None
    else DEFAULT_DECODE_MAX_TOKENS
)

# Issuing CTA count with 64 KiB bulk-prefetch chunks and %globaltimer pacing
# avoids overflowing GB10's hardware TMA prefetch FIFO while leaving device-memory
# headroom for latency-bound kernels running beside the prefetch.
_GRID = 4

# Decode weights fit the prefetch windows of GB10's 24 MB L2, and no other part's.
ENABLED = (
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 1)
)

Segment = tuple[str, int, int]  # (name, ptr, bytes)


# ---------------------------------------------------------------------------
# Bulk L2 prefetch launcher (TileLang)
# ---------------------------------------------------------------------------

_compiled = None


def _get_launcher():
    """Compile once (shape-dynamic segment table); returns a callable
    (segs_tensor, cuda_stream_handle) -> None."""
    global _compiled
    if _compiled is not None:
        return _compiled
    from spark_ds41.tilelang.l2_prefetch_kernel import compile_launcher

    _compiled = compile_launcher(_GRID, _BLOCK, _CHUNK_BYTES)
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


def _install_breakable_hooks() -> None:
    """Keep L2 prefetch streams graph-safe across BreakableCUDAGraphCapture pieces.

    Before each segment ends (``_end_segment``), any prefetch forked inside that
    capturing segment is joined back onto the capture stream so CUDA never sees
    ``cudaErrorStreamCaptureUnjoined``. Before each segment begins during capture
    (``_begin_segment``, never called on replay), any eager prefetch launched in
    the preceding break is drained onto the main stream so the new capture starts
    with a clean side stream (avoiding ``cudaErrorStreamCaptureIsolation``).
    """
    if _BreakableCUDAGraphCapture is None:
        return
    if getattr(_BreakableCUDAGraphCapture, "_l2_prefetch_hooked", False):
        return
    orig_begin = _BreakableCUDAGraphCapture._begin_segment
    orig_end = _BreakableCUDAGraphCapture._end_segment

    def _begin_with_l2_prefetch(self) -> None:
        join_all()
        orig_begin(self)

    def _end_with_l2_prefetch(self) -> None:
        if self._capturing:
            join_captured()
        orig_end(self)

    _BreakableCUDAGraphCapture._begin_segment = _begin_with_l2_prefetch
    _BreakableCUDAGraphCapture._end_segment = _end_with_l2_prefetch
    _BreakableCUDAGraphCapture._l2_prefetch_hooked = True


_install_breakable_hooks()


def _prefetch_allowed() -> bool:
    """Use the prefetch stream in runtime, FULL capture, and piecewise capture."""
    if (
        _BreakableCUDAGraphCapture is not None
        and _BreakableCUDAGraphCapture.current() is not None
    ):
        _install_breakable_hooks()
        return True
    if _is_cudagraph_capturing_enabled is not None:
        return (
            not _is_cudagraph_capturing_enabled()
            or torch.cuda.is_current_stream_capturing()
        )
    return True


def _is_full_graph_capture() -> bool:
    """Return True inside a non-breakable CUDA graph capture (e.g. decode FULL graph)."""
    if not torch.cuda.is_current_stream_capturing():
        return False
    if (
        _BreakableCUDAGraphCapture is not None
        and _BreakableCUDAGraphCapture.current() is not None
    ):
        return False
    return True


def _effective_max_tokens() -> int:
    """Row limit for the current step: relaxed for captured FULL decode graphs,
    kept at ``_MAX_TOKENS`` for eager prefill and breakable capture."""
    if _is_full_graph_capture():
        return _DECODE_MAX_TOKENS
    return _MAX_TOKENS


class L2Prefetcher:
    """One side stream per device: issue() forks it off the current stream and
    launches the prefetch; join() (model end) and breakable piece ends rejoin."""

    _instances: dict[int, L2Prefetcher] = {}

    def __init__(self, device: torch.device):
        self.device = device
        self.side = torch.cuda.Stream(device=device)
        self.pending = False
        self._captured_pending = False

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
        if plan is None or plan.segs is None or num_tokens > _effective_max_tokens():
            return
        launch = _get_launcher()
        if not _prefetch_allowed():
            return
        main = torch.cuda.current_stream(self.device)
        capturing = torch.cuda.is_current_stream_capturing()
        self.side.wait_stream(main)
        launch(plan.segs, self.side.cuda_stream)
        self.pending = True
        if capturing:
            self._captured_pending = True

    def join(self) -> None:
        if not self.pending:
            return
        if torch.cuda.is_current_stream_capturing():
            if not self._captured_pending:
                return
            torch.cuda.current_stream(self.device).wait_stream(self.side)
            self._captured_pending = False
            self.pending = False
            return
        torch.cuda.current_stream(self.device).wait_stream(self.side)
        self._captured_pending = False
        self.pending = False

    def join_captured(self) -> None:
        if not self._captured_pending:
            return
        if torch.cuda.is_current_stream_capturing():
            torch.cuda.current_stream(self.device).wait_stream(self.side)
        self._captured_pending = False
        self.pending = False


def issue(plan: L2PrefetchPlan | None, num_tokens: int) -> None:
    if ENABLED and plan is not None and plan.segs is not None:
        L2Prefetcher.get(plan.segs.device).issue(plan, num_tokens)


def join_all() -> None:
    """Rejoin every pending prefetch side stream (no-op when nothing was issued)."""
    if not ENABLED:
        return
    for inst in list(L2Prefetcher._instances.values()):
        inst.join()


def join_captured() -> None:
    """Rejoin every prefetch stream forked inside the current capture segment."""
    if not ENABLED:
        return
    for inst in list(L2Prefetcher._instances.values()):
        inst.join_captured()


__all__ = [
    "ENABLED",
    "L2PrefetchPlan",
    "L2Prefetcher",
    "tensor_segment",
    "take_budget",
    "make_plan",
    "issue",
    "join_all",
    "join_captured",
]
