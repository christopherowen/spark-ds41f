# SPDX-License-Identifier: Apache-2.0
"""Spark GB10 worker mixin: order-13 contiguous CUDA pool, RoCE guard, startup
rendezvous, TileLang kernel preparation, and engine_grid RPC."""

from __future__ import annotations

import contextlib
import ctypes
import gc
import json
import os
import re
import sys
import threading
import time
import weakref
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch

from vllm.config import set_current_vllm_config
from vllm.platforms import current_platform
from vllm import envs
from vllm.distributed import (
    get_tp_group,
    get_world_group,
)
from vllm.logger import init_logger
from vllm.utils.mem_utils import MemorySnapshot, format_gib
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput

logger = init_logger(__name__)

_ROCE_BUSY_CACHE: tuple | None = None
_ROCE_DONE_STREAM: torch.cuda.Stream | None = None
_ROCE_DONE_EVENTS: list[torch.cuda.Event] = []
_ROCE_DONE_EVENT_IDX: int = 0
_ROCE_IDLE_HOLD_NS: int = 200_000_000  # 200 ms post-step spin hold before stream-drained release
_ROCE_WATCH_POLL_S: float = 0.05


def _get_roce_busy_api():
    global _ROCE_BUSY_CACHE
    if _ROCE_BUSY_CACHE is not None:
        return _ROCE_BUSY_CACHE
    proxy_mod = sys.modules.get("sparknet.oneshot._proxy")
    if proxy_mod is None:
        return None
    lib = getattr(proxy_mod, "_LIB", None)
    if lib is None:
        return None
    enter_fn = getattr(lib, "roce_host_busy_enter", None)
    exit_fn = getattr(lib, "roce_host_busy_exit", None)
    exit_cb = getattr(lib, "roce_host_busy_exit_cb", None)
    if enter_fn is None or exit_fn is None or exit_cb is None:
        return None
    poll_enter_fn = getattr(lib, "roce_host_poll_busy_enter", None)
    poll_exit_fn = getattr(lib, "roce_host_poll_busy_exit", None)
    poll_exit_cb = getattr(lib, "roce_host_poll_busy_exit_cb", None)
    import ctypes

    cudart = ctypes.CDLL("libcudart.so")
    cudart.cudaLaunchHostFunc.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    cudart.cudaLaunchHostFunc.restype = ctypes.c_int
    cb_ptr = ctypes.cast(exit_cb, ctypes.c_void_p)
    if (
        poll_enter_fn is not None
        and poll_exit_fn is not None
        and poll_exit_cb is not None
    ):
        poll_cb_ptr = ctypes.cast(poll_exit_cb, ctypes.c_void_p)
    else:
        poll_enter_fn, poll_exit_fn, poll_cb_ptr = enter_fn, exit_fn, cb_ptr
    _ROCE_BUSY_CACHE = (
        enter_fn,
        exit_fn,
        cb_ptr,
        poll_enter_fn,
        poll_exit_fn,
        poll_cb_ptr,
        cudart.cudaLaunchHostFunc,
    )
    return _ROCE_BUSY_CACHE


class _RoceBusyLeaseController:
    """Hold the RoCE proxy host-busy state across back-to-back GPU steps without
    per-step ``cuEventRecord`` / ``cuStreamWaitEvent`` / ``cudaLaunchHostFunc``
    callbacks or cross-cluster ``g_host_busy`` cache-line invalidations.

    While steps are flowing, ``g_host_busy`` stays ``1`` continuously on every
    participating rank (eliminating both per-step driver callback interrupts on
    ``NCCL_PROXY_CPUSET`` cores and mid-pipeline futex sleep races). Once host
    step activity goes quiet for ``_ROCE_IDLE_HOLD_NS`` *and* ``stream.query()``
    confirms all queued GPU work has drained, a parked daemon watcher drops the
    lease so ``sparknet-proxy`` parks cleanly on ``FUTEX_WAIT_PRIVATE``.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._held_mode: str = "none"
        self._held_exit: Callable[[], None] | None = None
        self._in_flight: int = 0
        self._last_activity_ns: int = 0
        self._tracked_stream: Any = None
        self._watcher_started: bool = False

    def _ensure_watcher(self) -> None:
        if self._watcher_started:
            return
        self._watcher_started = True
        t = threading.Thread(
            target=self._watch_loop,
            name="roce-lease-watcher",
            daemon=True,
        )
        t.start()

    def _watch_loop(self) -> None:
        with contextlib.suppress(Exception):
            from spark_ds41.worker.cpu_affinity import (
                pin_current_thread_for_worker_helper,
            )

            pin_current_thread_for_worker_helper("roce-lease-watcher")
        while True:
            self._wake.wait()
            time.sleep(_ROCE_WATCH_POLL_S)
            exit_to_call: Callable[[], None] | None = None
            with self._lock:
                if self._held_mode == "none":
                    self._wake.clear()
                    continue
                if self._in_flight > 0:
                    continue
                if (time.monotonic_ns() - self._last_activity_ns) < _ROCE_IDLE_HOLD_NS:
                    continue
                stream = self._tracked_stream
                if stream is not None:
                    try:
                        if not stream.query():
                            self._last_activity_ns = time.monotonic_ns()
                            continue
                    except Exception:
                        pass
                exit_to_call = self._held_exit
                self._held_mode = "none"
                self._held_exit = None
                self._tracked_stream = None
                self._wake.clear()
            if exit_to_call is not None:
                with contextlib.suppress(Exception):
                    exit_to_call()

    def enter(self, busy_mode: str, api: tuple) -> tuple | None:
        (
            spin_enter,
            spin_exit,
            spin_cb_ptr,
            poll_enter,
            poll_exit,
            poll_cb_ptr,
            launch_host_fn,
        ) = api
        target_enter = poll_enter if busy_mode == "poll" else spin_enter
        target_exit = poll_exit if busy_mode == "poll" else spin_exit
        target_cb = poll_cb_ptr if busy_mode == "poll" else spin_cb_ptr
        try:
            cuda_live = (
                torch.cuda.is_initialized()
                and not torch.cuda.is_current_stream_capturing()
            )
        except Exception:
            cuda_live = False
        if not cuda_live:
            # Non-CUDA / unit-test / stream-capture fallback: scoped per-call lease
            # (first flush any live session lease so modes never overlap).
            self.flush()
            target_enter()
            return (target_exit, launch_host_fn, target_cb, False)

        cur_stream = torch.cuda.current_stream()
        prev_exit: Callable[[], None] | None = None
        need_enter = False
        with self._lock:
            self._in_flight += 1
            self._last_activity_ns = time.monotonic_ns()
            self._tracked_stream = cur_stream
            if self._held_mode != busy_mode:
                prev_exit = self._held_exit
                self._held_mode = busy_mode
                self._held_exit = target_exit
                need_enter = True
                self._ensure_watcher()
                self._wake.set()
        if need_enter:
            # Enter the new mode before exiting the previous mode so the proxy
            # never observes a transient 0-busy gap during spin <-> poll handoff.
            target_enter()
            if prev_exit is not None:
                with contextlib.suppress(Exception):
                    prev_exit()
        return (target_exit, launch_host_fn, target_cb, True)

    def exit(self) -> None:
        with self._lock:
            if self._in_flight > 0:
                self._in_flight -= 1
            self._last_activity_ns = time.monotonic_ns()
            if self._held_mode != "none":
                self._wake.set()

    def flush(self, *, sync_stream: bool = False) -> None:
        """Deterministically release any held session lease (for shutdown/tests)."""
        exit_to_call: Callable[[], None] | None = None
        stream = None
        with self._lock:
            if self._held_mode != "none":
                exit_to_call = self._held_exit
                stream = self._tracked_stream
                self._held_mode = "none"
                self._held_exit = None
                self._tracked_stream = None
                self._in_flight = 0
                self._wake.clear()
        if sync_stream and stream is not None:
            with contextlib.suppress(Exception):
                stream.synchronize()
        if exit_to_call is not None:
            with contextlib.suppress(Exception):
                exit_to_call()


_ROCE_LEASE = _RoceBusyLeaseController()


def flush_roce_busy_lease(*, sync_stream: bool = False) -> None:
    """Flush any session-held RoCE busy lease immediately."""
    _ROCE_LEASE.flush(sync_stream=sync_stream)


def _roce_busy_enter(busy_mode: str = "spin"):
    if busy_mode == "none":
        return None
    api = _get_roce_busy_api()
    if api is None:
        return None
    return _ROCE_LEASE.enter(busy_mode, api)


def _roce_busy_exit_on_stream(api) -> None:
    if len(api) == 4 and api[3]:
        _ROCE_LEASE.exit()
        return
    exit_fn = api[0]
    exit_fn()


@contextmanager
def _collective_cause(
    failure: Callable[[], str | None], *, busy_mode: str = "spin"
):
    """Re-raise an error as the one-shot collectives' failure report, if any.

    A collective that waited past its timeout stopped the GPU, so CUDA raises
    a launch failure at the next sync, which does not say which peer stalled.
    Also holds the RoCE proxy's host-busy refcount until the step's GPU stream
    completes via an off-stream cudaLaunchHostFunc callback: ``"spin"`` keeps
    proxies hot for decode steps, ``"poll"`` uses timed futex polling across
    multi-second eager prefill chunks, and ``"none"`` skips proxy refcounting.
    """
    busy_api = _roce_busy_enter(busy_mode)
    try:
        yield
    except Exception as error:
        report = failure()
        if report is not None:
            logger.error("GPU fail-stop root cause: %s", report)
            raise RuntimeError(report) from error
        raise
    finally:
        if busy_api is not None:
            _roce_busy_exit_on_stream(busy_api)


class _RoceCheckedAsyncOutput(AsyncModelRunnerOutput):
    """An asynchronous output whose completion is followed by the RoCE health check."""

    def __init__(
        self,
        inner: AsyncModelRunnerOutput,
        check: Callable[[], None] | None,
        failure: Callable[[], str | None],
    ) -> None:
        self._inner = inner
        self._check = check
        self._failure = failure

    def get_output(self) -> ModelRunnerOutput:
        """Wait for the wrapped output and run the fail-stop check.

        Returns:
            The completed ModelRunnerOutput.

        Raises:
            RuntimeError: When a RoCEnante wait timed out or its proxy died.
        """
        with _collective_cause(self._failure, busy_mode="none"):
            output = self._inner.get_output()
        if self._check is not None:
            self._check()
        return output

    def get_kv_connector_output(self):
        return self._inner.get_kv_connector_output()


def log_startup_memory_breakdown(
    worker: Any,
    cuda_graph_memory_bytes: int = 0,
) -> dict[str, int]:
    """Record and log a per-component GPU/UMA memory breakdown after warmup."""
    device = getattr(worker, "device", None)
    if device is None:
        return {}

    from spark_ds41.worker.mem_utils import trim_host_heap

    gc.collect()
    trim_host_heap()

    snapshot = MemorySnapshot(device=device)
    model_runner = getattr(worker, "model_runner", None)
    cache_config = getattr(worker, "cache_config", None)

    weights_bytes = int(getattr(model_runner, "model_memory_usage", 0) or 0)
    kv_cache_bytes = int(
        getattr(worker, "available_kv_cache_memory_bytes", 0)
        or getattr(cache_config, "kv_cache_memory_bytes", 0)
        or 0
    )

    from vllm.v1.worker import workspace as workspace_mod

    mgr = workspace_mod._manager
    workspace_bytes = 0
    if mgr is not None:
        workspace_bytes = sum(
            workspace_mod.WorkspaceManager._workspace_size_bytes(ws)
            for ws in getattr(mgr, "_current_workspaces", ())
        ) + int(getattr(mgr, "_moe_output_bytes", 0) or 0)

    torch_allocated_bytes = int(getattr(snapshot, "torch_allocated", 0) or 0)
    torch_reserved_bytes = int(getattr(snapshot, "torch_memory", 0) or 0)
    torch_allocator_slack_bytes = max(
        torch_reserved_bytes - torch_allocated_bytes, 0
    )
    other_torch_allocated_bytes = max(
        torch_allocated_bytes - weights_bytes - kv_cache_bytes - workspace_bytes,
        0,
    )
    peak_activation_bytes = int(
        getattr(worker, "peak_activation_memory", 0) or 0
    )
    cudagraph_bytes = int(cuda_graph_memory_bytes or 0)
    non_torch_cuda_bytes = int(getattr(snapshot, "non_torch_memory", 0) or 0)
    free_memory_bytes = int(getattr(snapshot, "free_memory", 0) or 0)

    breakdown = {
        "weights_bytes": weights_bytes,
        "kv_cache_bytes": kv_cache_bytes,
        "workspace_bytes": workspace_bytes,
        "other_torch_allocated_bytes": other_torch_allocated_bytes,
        "torch_allocated_bytes": torch_allocated_bytes,
        "torch_reserved_bytes": torch_reserved_bytes,
        "torch_allocator_slack_bytes": torch_allocator_slack_bytes,
        "peak_activation_bytes": peak_activation_bytes,
        "cudagraph_bytes": cudagraph_bytes,
        "non_torch_cuda_bytes": non_torch_cuda_bytes,
        "free_memory_bytes": free_memory_bytes,
    }
    worker.startup_memory_breakdown = breakdown
    logger.info(
        "[memory_breakdown] rank=%s weights=%s GiB kv_cache=%s GiB "
        "workspace=%s GiB other_torch_allocated=%s GiB "
        "torch_allocated=%s GiB torch_reserved=%s GiB "
        "torch_allocator_slack=%s GiB peak_activation=%s GiB "
        "cudagraph=%s GiB non_torch_cuda=%s GiB free_memory=%s GiB",
        getattr(worker, "rank", 0),
        format_gib(weights_bytes),
        format_gib(kv_cache_bytes),
        format_gib(workspace_bytes),
        format_gib(other_torch_allocated_bytes),
        format_gib(torch_allocated_bytes),
        format_gib(torch_reserved_bytes),
        format_gib(torch_allocator_slack_bytes),
        format_gib(peak_activation_bytes),
        format_gib(cudagraph_bytes),
        format_gib(non_torch_cuda_bytes),
        format_gib(free_memory_bytes),
    )
    return breakdown


class SparkWorkerMixin:
    _contiguous_pool_anchor: Any = None
    _contiguous_pool_bytes: int = 0
    _contiguous_pool_front_clean: bool = False
    _contiguous_pool_finalized: bool = False
    _contiguous_pool_max_bytes: int = 0
    _contiguous_pool_override: bool = False
    _contiguous_pool_range: tuple[int, int] = (0, 0)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        vllm_cfg = kwargs.get("vllm_config", args[0] if args else None)
        if vllm_cfg is not None:
            from spark_ds41.cluster_features import configure_cluster_features
            from spark_ds41.worker import display_carveout

            configure_cluster_features(vllm_cfg)
            display_carveout.configure_from_vllm_config(vllm_cfg)
        super().__init__(*args, **kwargs)
        if vllm_cfg is None:
            vllm_cfg = getattr(self, "vllm_config", None)
            if vllm_cfg is not None:
                from spark_ds41.cluster_features import configure_cluster_features
                from spark_ds41.worker import display_carveout

                configure_cluster_features(vllm_cfg)
                display_carveout.configure_from_vllm_config(vllm_cfg)
        if "vllm_config" in kwargs or args:
            self._configure_allocator_before_cuda_init()

    @staticmethod
    def _is_uvm_memory_saver_loaded(
        uvm_module_dir: Path = Path("/sys/module/nvidia_uvm"),
    ) -> bool | None:
        """Return ``True`` when loaded ``nvidia_uvm`` enables ``uvm_pack_sysmem_leaf_tables``,
        ``False`` when ``nvidia_uvm`` is loaded without memory-saver packing, and ``None``
        when ``/sys/module/nvidia_uvm`` is absent (e.g. non-Linux or pre-modprobe)."""
        try:
            if not uvm_module_dir.exists():
                return None
            param = uvm_module_dir / "parameters" / "uvm_pack_sysmem_leaf_tables"
            if not param.is_file():
                return False
            return param.read_text(encoding="utf-8").strip().upper() in (
                "Y",
                "1",
                "TRUE",
            )
        except OSError:
            return None

    @staticmethod
    def _enable_expandable_segments_fallback(reason: str) -> bool:
        """Enable ``expandable_segments:True`` when the O13 contiguous CUDA pool
        is unavailable and ``PYTORCH_CUDA_ALLOC_CONF`` does not already configure
        ``expandable_segments`` or ``cudaMallocAsync``."""
        cuda_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "").strip()
        alloc_conf = os.environ.get("PYTORCH_ALLOC_CONF", "").strip()
        active_conf = ""
        try:
            if torch.cuda.is_initialized() and hasattr(
                torch._C, "_accelerator_getAllocatorSettings"
            ):
                active_conf = str(torch._C._accelerator_getAllocatorSettings() or "")
        except Exception:
            active_conf = ""
        for raw in (cuda_conf, alloc_conf, active_conf):
            if re.search(
                r"(?:^|,)\s*(?:expandable_segments\s*:|backend\s*:\s*cudaMallocAsync\b)",
                raw,
                re.IGNORECASE,
            ):
                return False
        new_conf = (
            f"expandable_segments:True,{cuda_conf}"
            if cuda_conf
            else "expandable_segments:True"
        )
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = new_conf
        if "PYTORCH_ALLOC_CONF" in os.environ:
            os.environ["PYTORCH_ALLOC_CONF"] = (
                f"expandable_segments:True,{alloc_conf}"
                if alloc_conf
                else "expandable_segments:True"
            )
        applied_live = False
        try:
            if torch.cuda.is_initialized():
                set_settings = getattr(
                    getattr(torch.cuda, "memory", None),
                    "_set_allocator_settings",
                    None,
                )
                if callable(set_settings):
                    set_settings(new_conf)
                    applied_live = True
        except Exception as exc:
            logger.debug(
                "Deferred live _set_allocator_settings(%r) (%s)", new_conf, exc
            )
        logger.info(
            "Enabled PYTORCH_CUDA_ALLOC_CONF=%s (%s; live_allocator=%s)",
            new_conf,
            reason,
            applied_live,
        )
        return True

    def _configure_allocator_before_cuda_init(self) -> bool:
        """Inspect host page size and loaded ``nvidia_uvm`` memory-saver state
        during ``Worker.__init__`` (before ``init_device`` initializes PyTorch's
        CUDA caching allocator) so hosts lacking UVM leaf packing or supported
        UMA page sizes automatically start with ``expandable_segments:True``."""
        try:
            if not current_platform.is_cuda():
                return False
        except Exception:
            return False

        raw_override = os.environ.get("VLLM_CUDA_PREALLOC_POOL_MIB", "").strip()
        if raw_override.lower() in ("0", "false", "off", "no"):
            return self._enable_expandable_segments_fallback(
                "VLLM_CUDA_PREALLOC_POOL_MIB disabled contiguous pool"
            )
        if raw_override:
            try:
                if int(raw_override) > 0:
                    return False
            except ValueError:
                pass
            return self._enable_expandable_segments_fallback(
                f"non-positive VLLM_CUDA_PREALLOC_POOL_MIB={raw_override!r}"
            )

        try:
            page_bytes = os.sysconf("SC_PAGE_SIZE")
        except (AttributeError, OSError, ValueError):
            page_bytes = 0

        saver_loaded = self._is_uvm_memory_saver_loaded()
        if page_bytes == 4096:
            if saver_loaded is not True:
                return self._enable_expandable_segments_fallback(
                    "4 KiB page kernel without memory-saver"
                )
            return False
        if page_bytes >= 65536:
            if saver_loaded is False:
                return self._enable_expandable_segments_fallback(
                    "64 KiB kernel without memory-saver UVM leaf packing"
                )
            return False
        if page_bytes > 0:
            return self._enable_expandable_segments_fallback(
                f"page size {page_bytes} B unsupported by Order-13 contiguous pool"
            )
        return False

    @staticmethod
    def _parse_unmovable_sub_order13_bytes(
        pagetypeinfo_text: str, page_bytes: int = 65536
    ) -> int:
        """Sum free bytes in Zone Normal MIGRATE_UNMOVABLE orders below the target
        hugepage floor (512 MiB order-13 on 64 KiB pages; 2 MiB order-9 on 4 KiB pages)."""
        if page_bytes <= 0:
            return 0
        sub_ceil_bytes = 512 * 1024 * 1024 if page_bytes >= 65536 else 2 * 1024 * 1024
        total = 0
        for line in pagetypeinfo_text.splitlines():
            if "Normal" in line and "Unmovable" in line and "type" in line:
                parts = line.split()
                try:
                    idx = parts.index("Unmovable")
                    counts = [int(x) for x in parts[idx + 1 :]]
                except (ValueError, IndexError):
                    continue
                if counts:
                    total += sum(
                        c * (page_bytes << order)
                        for order, c in enumerate(counts)
                        if (page_bytes << order) < sub_ceil_bytes
                    )
        return total

    @staticmethod
    def _read_proc_uma_memory_state(
        page_bytes: int | None = None,
    ) -> tuple[int, int, int]:
        """Return ``(high_order_bytes, avail_bytes, unmov_sub_bytes)`` on 4 KiB/64 KiB UMA."""
        if page_bytes is None:
            try:
                page_bytes = os.sysconf("SC_PAGE_SIZE")
            except (AttributeError, OSError, ValueError):
                page_bytes = 65536
        high_bytes = 0
        avail_bytes = 0
        unmov_sub_bytes = 0
        high_floor = 512 * 1024 * 1024 if page_bytes >= 65536 else 2 * 1024 * 1024
        try:
            from spark_ds41.direct_io.direct_loader import (
                parse_buddyinfo_blocks,
            )

            blocks = parse_buddyinfo_blocks(
                Path("/proc/buddyinfo").read_text(encoding="utf-8"),
                page_bytes=page_bytes,
            )
            high_bytes = sum(tot for bsz, tot in blocks.items() if bsz >= high_floor)
        except OSError:
            high_bytes = 0
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    avail_bytes = int(line.split()[1]) * 1024
                    break
        except (OSError, ValueError, IndexError):
            avail_bytes = 0
        try:
            unmov_sub_bytes = SparkWorkerMixin._parse_unmovable_sub_order13_bytes(
                Path("/proc/pagetypeinfo").read_text(encoding="utf-8"),
                page_bytes=page_bytes,
            )
        except OSError:
            unmov_sub_bytes = 0
        return high_bytes, avail_bytes, unmov_sub_bytes

    def _allocate_soaked_contiguous_pool(
        self, pool_bytes: int, page_bytes: int | None = None
    ) -> tuple[int, int, int, bool]:
        """Soak MIGRATE_UNMOVABLE low-order blocks and allocate one anchored
        contiguous CUDA pool of ``pool_bytes``.

        Returns ``(soak_bytes, unmov_sub_bytes, avail_bytes, front_clean)``.
        """
        if page_bytes is None:
            try:
                page_bytes = os.sysconf("SC_PAGE_SIZE")
            except (AttributeError, OSError, ValueError):
                page_bytes = 65536
        block_bytes = 512 * 1024 * 1024 if page_bytes >= 65536 else 2 * 1024 * 1024
        high_bytes, avail_bytes, unmov_sub_bytes = self._read_proc_uma_memory_state(
            page_bytes
        )
        if page_bytes == 4096 and 0 < high_bytes < pool_bytes and avail_bytes > 0:
            with contextlib.suppress(Exception):
                from spark_ds41.direct_io.direct_loader import _try_thp_buddy_defrag

                _try_thp_buddy_defrag(
                    pool_bytes - high_bytes, avail_bytes=avail_bytes
                )
                high_bytes, avail_bytes, unmov_sub_bytes = (
                    self._read_proc_uma_memory_state(page_bytes)
                )

        # One-shot soak of MIGRATE_UNMOVABLE sub-target blocks so nvidia.ko
        # draws the weight pool from clean hugepages (>= 2 MiB on 4K, 512 MiB on 64K)
        # starting at offset 0. Keep >= 8 GiB MemAvailable above startup memguard.
        soak_headroom_bytes = 8 * 1024**3
        soak_align = 2 * 1024 * 1024
        max_soak = (
            max(0, avail_bytes - pool_bytes - soak_headroom_bytes)
            if avail_bytes > 0
            else 0
        )
        soak_bytes = (
            (min(unmov_sub_bytes, max_soak) // soak_align) * soak_align
            if unmov_sub_bytes >= soak_align and max_soak >= soak_align
            else 0
        )

        # Return stale cached-free segments left over from runner/speculator
        # init before allocating the pool so the 2 MiB anchor lands inside the
        # newly allocated segment rather than being swallowed by earlier holes.
        torch.accelerator.empty_cache()
        soak: torch.Tensor | None = None
        touch_step = page_bytes if page_bytes > 0 else 65536
        try:
            if soak_bytes > 0:
                try:
                    soak = torch.empty(
                        (soak_bytes,), dtype=torch.uint8, device=self.device
                    )
                    soak[::touch_step].zero_()
                except torch.OutOfMemoryError:
                    soak = None
                    soak_bytes = 0
                    torch.accelerator.empty_cache()

            pool = torch.empty((pool_bytes,), dtype=torch.uint8, device=self.device)
            pool_ptr = int(pool.data_ptr()) if hasattr(pool, "data_ptr") else 0
            pool_end = pool_ptr + pool_bytes if pool_ptr > 0 else 0
            del pool
            # A >= 2 MiB allocation lands in PyTorch's large_pool. Drain any
            # remaining cached-free holes in partially-occupied earlier segments
            # so the 2 MiB anchor is guaranteed to sit inside [pool_ptr, pool_end)
            # and pin the segment across empty_cache() and GC threshold sweeps.
            holders: list[torch.Tensor] = []
            anchor: torch.Tensor | None = None
            try:
                for _ in range(1024):
                    cand = torch.empty(
                        (2 * 1024 * 1024,), dtype=torch.uint8, device=self.device
                    )
                    cand_ptr = int(cand.data_ptr()) if hasattr(cand, "data_ptr") else 0
                    if pool_ptr == 0 or (pool_ptr <= cand_ptr < pool_end):
                        anchor = cand
                        break
                    holders.append(cand)
            finally:
                holders.clear()
            if anchor is None:
                raise RuntimeError(
                    "Failed to place contiguous CUDA pool anchor inside "
                    f"[{pool_ptr:#x}, {pool_end:#x})"
                )
            self._contiguous_pool_anchor = anchor
            self._contiguous_pool_bytes = pool_bytes
            self._contiguous_pool_range = (pool_ptr, pool_end)
            if soak is not None:
                del soak
                soak = None
                torch.accelerator.empty_cache()
            front_clean = (unmov_sub_bytes - soak_bytes) < (1024**3)
            self._contiguous_pool_front_clean = front_clean
            return soak_bytes, unmov_sub_bytes, avail_bytes, front_clean
        except (torch.OutOfMemoryError, RuntimeError):
            if soak is not None:
                del soak
            self._contiguous_pool_anchor = None
            self._contiguous_pool_bytes = 0
            self._contiguous_pool_range = (0, 0)
            self._contiguous_pool_front_clean = False
            torch.accelerator.empty_cache()
            raise

    @staticmethod
    def _is_sticky_cuda_error(exc: BaseException) -> bool:
        accel_err = getattr(torch, "AcceleratorError", RuntimeError)
        if not isinstance(exc, (RuntimeError, accel_err)):
            return False
        msg = str(exc)
        return any(
            token in msg
            for token in (
                "CUDA error",
                "cudaError",
                "Sticky error",
                "device-side assert",
                "illegal memory access",
                "unspecified launch failure",
            )
        )

    def _cuda_context_has_sticky_error(self) -> bool:
        device = getattr(self, "device", None)
        if device is None or getattr(device, "type", None) != "cuda":
            return False
        if not torch.cuda.is_available():
            return False
        try:
            torch.cuda.current_stream(device).query()
            return False
        except BaseException as exc:
            if self._is_sticky_cuda_error(exc):
                return True
            raise

    def _reset_contiguous_pool_metadata(self) -> None:
        self._contiguous_pool_anchor = None
        self._contiguous_pool_bytes = 0
        self._contiguous_pool_range = (0, 0)
        self._contiguous_pool_front_clean = False
        self._contiguous_pool_finalized = True
        from spark_ds41.direct_io.direct_loader import (
            set_preallocated_cuda_pool_bytes,
        )

        set_preallocated_cuda_pool_bytes(0)

    def _release_contiguous_cuda_pool(self) -> None:
        """Atomically release the pre-allocated contiguous CUDA pool (evacuating
        and restoring any live tensors inside its address range) so fallback paths
        such as direct_loader's buddy sponge never double-allocate on top of it.

        When the CUDA context already carries a sticky device error during worker
        teardown, skip GPU tensor evacuation/restoration so ``Worker.shutdown()``
        exits cleanly without cascading secondary CUDA exceptions or leaked IPC.
        """
        if (
            getattr(self, "_contiguous_pool_bytes", 0) <= 0
            and getattr(self, "_contiguous_pool_anchor", None) is None
        ):
            return
        if self._cuda_context_has_sticky_error():
            logger.warning(
                "Skipping contiguous CUDA pool evacuation: CUDA context has a sticky error."
            )
            self._reset_contiguous_pool_metadata()
            return
        pool_ptr, pool_end = getattr(self, "_contiguous_pool_range", (0, 0))
        try:
            _, evac_groups, evac_snapshots = self._evacuate_tensors_in_pool_range(
                pool_ptr, pool_end
            )
        except BaseException as exc:
            if self._is_sticky_cuda_error(exc):
                logger.warning(
                    "Skipping contiguous CUDA pool evacuation after sticky CUDA error: %s",
                    exc,
                )
                self._reset_contiguous_pool_metadata()
                return
            raise
        try:
            self._reset_contiguous_pool_metadata()
            gc.collect()
            torch.accelerator.empty_cache()
        except BaseException as exc:
            if self._is_sticky_cuda_error(exc):
                logger.warning(
                    "Ignoring sticky CUDA error while emptying contiguous pool cache: %s",
                    exc,
                )
                evac_snapshots.clear()
                return
            raise
        finally:
            if evac_snapshots:
                try:
                    self._restore_evacuated_tensors(evac_groups, evac_snapshots)
                except BaseException as exc:
                    if self._is_sticky_cuda_error(exc):
                        logger.warning(
                            "Ignoring sticky CUDA error while restoring evacuated tensors: %s",
                            exc,
                        )
                        evac_snapshots.clear()
                    else:
                        raise

    def _evacuate_tensors_in_pool_range(
        self, pool_ptr: int, pool_end: int
    ) -> tuple[
        int,
        dict[
            int,
            tuple[
                int,
                list[tuple[torch.Tensor, int, tuple[int, ...], tuple[int, ...]]],
            ],
        ],
        dict[int, torch.Tensor],
    ]:
        """Snapshot and detach any live CUDA tensors whose storage lies inside
        ``[pool_ptr, pool_end)`` (excluding the pool anchor) so ``empty_cache()``
        can cleanly release the oversized scratch segment."""
        if pool_ptr <= 0 or pool_end <= pool_ptr:
            return 0, {}, {}
        anchor = self._contiguous_pool_anchor
        empty_storage = torch.empty(
            (0,), dtype=torch.uint8, device=self.device
        ).untyped_storage()
        with torch.inference_mode():
            empty_inf_storage = torch.empty(
                (0,), dtype=torch.uint8, device=self.device
            ).untyped_storage()
        groups: dict[
            int,
            tuple[
                int,
                list[tuple[torch.Tensor, int, tuple[int, ...], tuple[int, ...]]],
            ],
        ] = {}
        snapshots: dict[int, torch.Tensor] = {}
        gc.collect()
        with torch.no_grad():
            for obj in gc.get_objects():
                try:
                    if not isinstance(obj, torch.Tensor):
                        continue
                    if obj is anchor or obj.is_meta or not obj.is_cuda:
                        continue
                    if obj.numel() == 0:
                        continue
                    storage = obj.untyped_storage()
                    nbytes = storage.nbytes()
                    if nbytes == 0:
                        continue
                    ptr = int(storage.data_ptr())
                    if not (pool_ptr <= ptr < pool_end):
                        continue
                    if ptr not in groups:
                        groups[ptr] = (nbytes, [])
                    groups[ptr][1].append(
                        (
                            obj,
                            int(obj.storage_offset()),
                            tuple(obj.shape),
                            tuple(obj.stride()),
                        )
                    )
                except Exception:
                    continue
            for ptr, (nbytes, views) in groups.items():
                orig_storage = views[0][0].untyped_storage()
                with torch.inference_mode():
                    src = torch.empty(
                        (0,), dtype=torch.uint8, device=self.device
                    ).set_(orig_storage)
                    cpu_copy = torch.empty((nbytes,), dtype=torch.uint8, device="cpu")
                    cpu_copy.copy_(src)
                snapshots[ptr] = cpu_copy
                del src, orig_storage
                for tensor, _, _, _ in views:
                    if tensor.is_inference():
                        with torch.inference_mode():
                            tensor.set_(empty_inf_storage, 0, (0,), (1,))
                    else:
                        tensor.set_(empty_storage, 0, (0,), (1,))
        evac_bytes = sum(nbytes for nbytes, _ in groups.values())
        return evac_bytes, groups, snapshots

    def _restore_evacuated_tensors(
        self,
        groups: dict[
            int,
            tuple[
                int,
                list[tuple[torch.Tensor, int, tuple[int, ...], tuple[int, ...]]],
            ],
        ],
        snapshots: dict[int, torch.Tensor],
    ) -> None:
        with torch.no_grad():
            for ptr, (nbytes, views) in groups.items():
                cpu_copy = snapshots.pop(ptr, None)
                if cpu_copy is None:
                    continue
                any_inf = any(t.is_inference() for t, _, _, _ in views)
                if any_inf:
                    with torch.inference_mode():
                        restored = torch.empty(
                            (nbytes,), dtype=torch.uint8, device=self.device
                        )
                        restored.copy_(cpu_copy)
                        restored_storage = restored.untyped_storage()
                        for tensor, orig_offset, shape, stride in views:
                            tensor.set_(restored_storage, orig_offset, shape, stride)
                else:
                    restored = torch.empty(
                        (nbytes,), dtype=torch.uint8, device=self.device
                    )
                    restored.copy_(cpu_copy)
                    restored_storage = restored.untyped_storage()
                    for tensor, orig_offset, shape, stride in views:
                        tensor.set_(restored_storage, orig_offset, shape, stride)
                del restored, restored_storage, cpu_copy
            snapshots.clear()

    def _compute_desired_pool_bytes(
        self, total_model_bytes: int, max_moe_bytes: int
    ) -> int:
        from spark_ds41.cluster_features import get_expert_offload_config

        block_bytes = 512 * 1024 * 1024
        spec_cfg = getattr(self, "speculative_config", None)
        eo = get_expert_offload_config(getattr(self, "vllm_config", None))
        offload_dspark = eo.offload_dspark
        has_expert_offload = eo.enabled
        use_global_pool = eo.global_pool
        if has_expert_offload and use_global_pool:
            repack_floor = int(1.05 * 1024**3)
        elif has_expert_offload:
            repack_floor = int(1.05 * 1024**3)
        else:
            repack_floor = int(1.5 * 1024**3)
        repack_and_ws = max(int(max_moe_bytes), repack_floor)
        par_cfg = getattr(self, "parallel_config", None)
        pp_size = int(getattr(par_cfg, "pipeline_parallel_size", 1) or 1)
        has_local_drafter = spec_cfg is not None
        if has_local_drafter and pp_size > 1:
            try:
                from vllm.distributed.parallel_state import get_pp_group

                if torch.distributed.is_initialized():
                    has_local_drafter = bool(get_pp_group().is_last_rank)
            except Exception:
                pass
        if has_local_drafter:
            default_tp = int(getattr(par_cfg, "tensor_parallel_size", 1) or 1)
            draft_tp = int(
                getattr(spec_cfg, "draft_tensor_parallel_size", None) or default_tp
            )
            draft_tp = max(1, draft_tp)
            if offload_dspark:
                draft_and_other = max(
                    int(1.35 * 1024**3), int((1.50 * 1024**3) // draft_tp)
                )
            elif has_expert_offload and use_global_pool:
                draft_and_other = max(
                    int(1.0 * 1024**3), int((7.2 * 1024**3) // draft_tp)
                )
            elif has_expert_offload:
                draft_and_other = max(
                    int(1.0 * 1024**3), int((7.5 * 1024**3) // draft_tp)
                )
            else:
                draft_and_other = max(
                    int(1.0 * 1024**3), int((8.0 * 1024**3) // draft_tp)
                )
        else:
            draft_and_other = int(1.0 * 1024**3)
        raw_desired = int(total_model_bytes) + repack_and_ws + draft_and_other
        desired_bytes = ((raw_desired + block_bytes - 1) // block_bytes) * block_bytes
        max_cap = getattr(self, "_contiguous_pool_max_bytes", 0)
        if max_cap > 0:
            desired_bytes = min(desired_bytes, max_cap)
        return max(block_bytes, desired_bytes)

    def _resize_contiguous_cuda_pool_for_model(
        self, model_bytes: int, max_moe_bytes: int = 0
    ) -> tuple[int, bool]:
        """Allocate (or shrink) the contiguous CUDA pool to the model's exact rank
        weight + draft + workspace footprint once ``bind_weight_arena`` knows the
        instantiated parameter byte count."""
        if (
            self._contiguous_pool_finalized
            or self._contiguous_pool_override
            or (
                self._contiguous_pool_bytes <= 0
                and getattr(self, "_contiguous_pool_max_bytes", 0) <= 0
            )
            or model_bytes <= 0
        ):
            return self._contiguous_pool_bytes, self._contiguous_pool_front_clean

        self._contiguous_pool_finalized = True
        block_bytes = 512 * 1024 * 1024
        old_bytes = self._contiguous_pool_bytes

        def _cached_free_bytes() -> int:
            anchor = getattr(self, "_contiguous_pool_anchor", None)
            try:
                reserved = int(torch.cuda.memory_reserved(self.device))
                allocated = int(torch.cuda.memory_allocated(self.device))
                if isinstance(anchor, torch.Tensor) and anchor.is_cuda:
                    return max(0, reserved - allocated)
            except Exception:
                pass
            return old_bytes

        if old_bytes > 0:
            est_desired = self._compute_desired_pool_bytes(model_bytes, max_moe_bytes)
            if (
                old_bytes - 2 * block_bytes <= est_desired <= old_bytes
                and _cached_free_bytes() >= model_bytes
            ):
                logger.info(
                    "Keeping %.1f GiB contiguous CUDA pool (exact fit for %.1f GiB "
                    "weights, desired %.1f GiB, front_clean=%s)",
                    old_bytes / (1024**3),
                    model_bytes / (1024**3),
                    est_desired / (1024**3),
                    self._contiguous_pool_front_clean,
                )
                return old_bytes, self._contiguous_pool_front_clean

        t0 = time.perf_counter()
        if old_bytes > 0:
            pool_ptr, pool_end = getattr(self, "_contiguous_pool_range", (0, 0))
        else:
            pool_ptr, pool_end = (1, 1 << 62)
        evac_bytes, evac_groups, evac_snapshots = self._evacuate_tensors_in_pool_range(
            pool_ptr, pool_end
        )
        try:
            desired_bytes = self._compute_desired_pool_bytes(
                model_bytes + evac_bytes, max_moe_bytes
            )
            if (
                old_bytes > 0
                and old_bytes - 2 * block_bytes <= desired_bytes <= old_bytes
                and _cached_free_bytes() >= model_bytes
            ):
                logger.info(
                    "Keeping %.1f GiB contiguous CUDA pool (exact fit for %.1f + %.1f GiB "
                    "weights, desired %.1f GiB, front_clean=%s)",
                    old_bytes / (1024**3),
                    model_bytes / (1024**3),
                    evac_bytes / (1024**3),
                    desired_bytes / (1024**3),
                    self._contiguous_pool_front_clean,
                )
                return old_bytes, self._contiguous_pool_front_clean

            try:
                pre_release_reserved = int(torch.cuda.memory_reserved(self.device))
            except Exception:
                pre_release_reserved = old_bytes
            self._contiguous_pool_anchor = None
            gc.collect()
            torch.accelerator.empty_cache()
            try:
                post_release_reserved = int(torch.cuda.memory_reserved(self.device))
            except Exception:
                post_release_reserved = 0
            freed_bytes = pre_release_reserved - post_release_reserved
            if (
                old_bytes > 0
                and post_release_reserved >= desired_bytes
                and freed_bytes < (old_bytes // 2)
            ):
                self._contiguous_pool_anchor = torch.empty(
                    (2 * 1024 * 1024,), dtype=torch.uint8, device=self.device
                )
                logger.info(
                    "Skipped shrinking %.1f GiB contiguous CUDA pool to %.1f GiB "
                    "(freed %.1f GiB, %.1f GiB remained reserved after empty_cache)",
                    old_bytes / (1024**3),
                    desired_bytes / (1024**3),
                    freed_bytes / (1024**3),
                    post_release_reserved / (1024**3),
                )
                return old_bytes, self._contiguous_pool_front_clean

            from spark_ds41.direct_io.direct_loader import (
                set_preallocated_cuda_pool_bytes,
            )

            try:
                soak_bytes, unmov_sub_bytes, avail_bytes, front_clean = (
                    self._allocate_soaked_contiguous_pool(desired_bytes)
                )
            except (torch.OutOfMemoryError, RuntimeError) as exc:
                set_preallocated_cuda_pool_bytes(0)
                logger.warning(
                    "Allocating contiguous CUDA pool of %.1f GiB failed (%s); "
                    "falling back to standard allocator",
                    desired_bytes / (1024**3),
                    exc,
                )
                return 0, False

            set_preallocated_cuda_pool_bytes(
                desired_bytes,
                front_clean=front_clean,
                pool_range=self._contiguous_pool_range,
                resize_cb=None,
                release_cb=self._release_contiguous_cuda_pool,
            )
            logger.info(
                "Allocated exact %.1f GiB single contiguous CUDA pool for %.1f GiB weights "
                "(+%.2f GiB evacuated, prev %.1f GiB) in %.2f s (soaked %.2f/%.2f GiB "
                "Unmovable sub-O13, MemAvailable was %.1f GiB, front_clean=%s)",
                desired_bytes / (1024**3),
                model_bytes / (1024**3),
                evac_bytes / (1024**3),
                old_bytes / (1024**3),
                time.perf_counter() - t0,
                soak_bytes / (1024**3),
                unmov_sub_bytes / (1024**3),
                avail_bytes / (1024**3),
                front_clean,
            )
            return desired_bytes, front_clean
        finally:
            if evac_groups:
                self._restore_evacuated_tensors(evac_groups, evac_snapshots)

    def _preallocate_contiguous_cuda_pool(self) -> int:
        """Pre-allocate one large contiguous caching-allocator segment on 64 KiB
        integrated UMA CUDA hosts when native cudaMalloc caching is active.

        On 64 KiB ARM64 UMA hosts (GB10) with iommu.passthrough=0, hundreds of
        small cuMemCreate/cudaMalloc segments interleave immortal SMMU L3 page
        tables into 512 MiB order-13 pageblocks and cause permanent boot-to-boot
        slowdown. Pre-allocating one contiguous scratch segment keeps model
        construction inside a single cudaMalloc; bind_weight_arena then shrinks
        it to the rank's exact weight + draft + workspace footprint so every
        TP shape (TP1..TP8) and model size avoids pinning unused host RAM.
        """
        self._contiguous_pool_anchor: torch.Tensor | None = None
        self._contiguous_pool_bytes = 0
        self._contiguous_pool_range = (0, 0)
        self._contiguous_pool_max_bytes = 0
        self._contiguous_pool_front_clean = False
        self._contiguous_pool_finalized = False
        self._contiguous_pool_override = False
        from spark_ds41.direct_io.direct_loader import (
            set_preallocated_cuda_pool_bytes,
        )

        set_preallocated_cuda_pool_bytes(0)

        auto_fallback = getattr(self, "vllm_config", None) is not None

        def _fallback_zero(reason: str) -> int:
            if auto_fallback:
                self._enable_expandable_segments_fallback(reason)
            return 0

        raw_override = os.environ.get("VLLM_CUDA_PREALLOC_POOL_MIB", "").strip()
        if raw_override.lower() in ("0", "false", "off", "no"):
            return _fallback_zero("VLLM_CUDA_PREALLOC_POOL_MIB disabled contiguous pool")
        if not current_platform.is_cuda():
            return 0
        conf = torch._C._accelerator_getAllocatorSettings()
        if re.search(
            r"(?:^|,)\s*(?:expandable_segments\s*:\s*True|backend\s*:\s*cudaMallocAsync)\s*(?:,|$)",
            conf,
        ):
            return 0

        override_mib: int | None = None
        if raw_override:
            try:
                override_mib = int(raw_override)
            except ValueError:
                logger.warning(
                    "Ignoring invalid VLLM_CUDA_PREALLOC_POOL_MIB=%r", raw_override
                )
                return _fallback_zero(
                    f"invalid VLLM_CUDA_PREALLOC_POOL_MIB={raw_override!r}"
                )
            if override_mib <= 0:
                return _fallback_zero(
                    f"non-positive VLLM_CUDA_PREALLOC_POOL_MIB={raw_override!r}"
                )

        try:
            page_bytes = os.sysconf("SC_PAGE_SIZE")
        except (AttributeError, OSError, ValueError):
            page_bytes = 0
        if override_mib is None:
            from spark_ds41.cluster_features import get_expert_offload_config

            if get_expert_offload_config(getattr(self, "vllm_config", None)).enabled:
                logger.info(
                    "Skipping contiguous CUDA pool pre-allocation under expert offload "
                    "(routed MoE weights live in host-pinned slot cache; direct_loader "
                    "buddy hugepage sponge places target and draft weights without "
                    "pinning unused pool slack)"
                )
                return 0
            if page_bytes not in (4096, 65536):
                return _fallback_zero(
                    f"page size {page_bytes} B unsupported by contiguous pool"
                )
            try:
                props = torch.cuda.get_device_properties(self.device)
                is_integrated = bool(getattr(props, "is_integrated", False))
            except Exception:
                is_integrated = False
            if not is_integrated:
                return 0
            if auto_fallback and self._is_uvm_memory_saver_loaded() is False:
                return _fallback_zero(
                    "loaded nvidia_uvm lacks memory-saver leaf packing"
                )
        elif page_bytes <= 0:
            page_bytes = 65536

        block_bytes = 512 * 1024 * 1024
        o13_bytes, avail_bytes, _ = self._read_proc_uma_memory_state(page_bytes)

        if override_mib is not None:
            pool_bytes = (override_mib * 1024 * 1024 // block_bytes) * block_bytes
            if pool_bytes <= 0:
                pool_bytes = override_mib * 1024 * 1024
            self._contiguous_pool_max_bytes = pool_bytes
            self._contiguous_pool_override = True
            self._contiguous_pool_finalized = True
        else:
            # Auto-activate only when enough 512 MiB blocks exist to benefit;
            # on an already-fragmented host with memory-saver loaded, keep native
            # cudaMalloc and let direct_loader's buddy sponge allocate one single
            # contiguous virtual weight arena rather than 20 MiB VMM segments.
            if o13_bytes < 32 * 1024**3:
                return 0
            # Exclude explicit kv_cache_memory_bytes from the upper-bound weight
            # pool so weights + draft + workspace fit in Segment #1 and KV cache
            # takes one clean contiguous Segment #2 with zero slack spill.
            kv_bytes = int(getattr(self.cache_config, "kv_cache_memory_bytes", 0) or 0)
            req_bytes = int(self.requested_memory)
            if kv_bytes > 0 and req_bytes > kv_bytes + 16 * 1024**3:
                req_bytes -= kv_bytes
            headroom_bytes = 12 * 1024**3
            cap_bytes = (
                max(0, avail_bytes - headroom_bytes)
                if avail_bytes > 0
                else req_bytes
            )
            ceiling_bytes = (min(req_bytes, cap_bytes) // block_bytes) * block_bytes
            if ceiling_bytes < 4 * 1024**3:
                return 0
            # Pre-allocate one fixed 4.0 GiB (8 x 512 MiB Order-13) soaked
            # bootstrap segment so early runner buffers and <16 MiB non-deferred
            # model tensors stay inside a single cudaMalloc instead of scattering
            # dozens of small SMMU L3 page-table allocations; bind_weight_arena
            # then replaces it once with the exact model + draft + workspace pool.
            self._contiguous_pool_max_bytes = ceiling_bytes
            pool_bytes = 4 * 1024**3

        t0 = time.perf_counter()
        try:
            soak_bytes, unmov_sub_bytes, avail_bytes, front_clean = (
                self._allocate_soaked_contiguous_pool(
                    pool_bytes, page_bytes=page_bytes
                )
            )
        except (torch.OutOfMemoryError, RuntimeError) as exc:
            logger.warning(
                "Pre-allocation of %.1f GiB contiguous CUDA pool failed (%s); "
                "falling back to standard allocator",
                pool_bytes / (1024**3),
                exc,
            )
            return _fallback_zero("contiguous CUDA pool pre-allocation failed")

        set_preallocated_cuda_pool_bytes(
            pool_bytes,
            front_clean=front_clean,
            pool_range=self._contiguous_pool_range,
            resize_cb=(
                None
                if self._contiguous_pool_override
                else self._resize_contiguous_cuda_pool_for_model
            ),
            release_cb=self._release_contiguous_cuda_pool,
        )
        logger.info(
            "Pre-allocated %.1f GiB single contiguous CUDA pool in %.2f s "
            "(soaked %.2f/%.2f GiB Unmovable sub-O13, order-13 free was %.1f GiB, "
            "MemAvailable was %.1f GiB, front_clean=%s)",
            pool_bytes / (1024**3),
            time.perf_counter() - t0,
            soak_bytes / (1024**3),
            unmov_sub_bytes / (1024**3),
            o13_bytes / (1024**3),
            avail_bytes / (1024**3),
            front_clean,
        )
        return pool_bytes

    def _pp_p2p_runtimes(self) -> list[Any]:
        runtimes: list[Any] = []
        pp_p2p = getattr(self, "_pp_p2p", None)
        if pp_p2p is not None and not getattr(pp_p2p, "disabled", False):
            runtimes.append(pp_p2p)
        runner = getattr(self, "model_runner", None)
        pp_handler = getattr(runner, "pp_handler", None)
        pp_bcast = getattr(pp_handler, "_pp_bcast_p2p", None)
        if pp_bcast is not None and not getattr(pp_bcast, "disabled", False):
            runtimes.append(pp_bcast)
        return runtimes

    @staticmethod
    def _tp_communicator() -> Any:
        gpu_worker = sys.modules.get("vllm.v1.worker.gpu_worker")
        tp_group_fn = getattr(gpu_worker, "get_tp_group", get_tp_group)
        return tp_group_fn().device_communicator

    def _engram_disk_rows_runtimes(self) -> list[tuple[str, Any]]:
        runner = getattr(self, "model_runner", None)
        model = getattr(runner, "model", None)
        named_modules = getattr(model, "named_modules", None)
        if not callable(named_modules):
            return []
        runtimes: list[tuple[str, Any]] = []
        try:
            for name, mod in named_modules():
                disk_rows = getattr(mod, "disk_rows", None)
                if disk_rows is not None and callable(
                    getattr(disk_rows, "failure", None)
                ):
                    runtimes.append((name or "engram", disk_rows))
        except Exception:
            return []
        return runtimes

    def _roce_failure(self) -> str | None:
        """One-shot TP collective, PP P2P, and Engram disk-row failure report, or None."""
        parts: list[str] = []
        communicator = self._tp_communicator()
        failure = getattr(communicator, "roce_failure", None)
        if failure is not None:
            report = failure()
            if report:
                parts.append(report)
        for rt in self._pp_p2p_runtimes():
            report = rt.failure()
            if report:
                parts.append(report)
        for name, disk_rows in self._engram_disk_rows_runtimes():
            try:
                report = disk_rows.failure()
            except Exception:
                report = None
            if report:
                parts.append(f"Engram ({name}): {report}")
        return "; ".join(parts) if parts else None

    def _start_startup_heartbeat(self) -> None:
        if get_world_group().world_size == 1:
            return
        from spark_ds41.worker.startup_rendezvous import StartupHeartbeat
        store = torch.distributed.distributed_c10d._get_default_store()
        self._startup_heartbeat = StartupHeartbeat(
            store, get_world_group().rank, self._startup_progress
        ).start()

    def _startup_progress(self) -> str:
        from spark_ds41.tilelang.prepare import PROGRESS
        done, total = PROGRESS.snapshot()
        return f"prepared {done}/{total} kernels" if total else ""

    def _set_startup_phase(self, phase: str) -> None:
        if self._startup_heartbeat is not None:
            self._startup_heartbeat.phase = phase

    def _prepare_kernels(self) -> None:
        """Compile every declared JIT kernel before any distributed work.

        DeepSeek V4.1 declares each TileLang call its loaded modules can make;
        the runner's JIT registry holds the Triton kernels its samplers and
        model state registered, and the runner adds its step's kernels here, once
        the KV cache layout is set. They compile here on this rank alone,
        TileLang's in one thread pool, and TileLang's kernel cache is then frozen,
        so profiling, warm-up, capture and serving compile nothing: a kernel that
        was not declared fails by name on every rank alike.
        """
        registry = getattr(self.model_runner, "jit_warmup_registry", None)
        if registry is None:
            return
        self._set_startup_phase("preparing kernels")
        started = time.monotonic()
        # Declarations read the scheduler sizing and model configuration.
        with set_current_vllm_config(self.vllm_config):
            from spark_ds41.tilelang import prepare

            speculator = getattr(self.model_runner, "speculator", None)
            with registry.activate():
                prepare.declare_modules(
                    self.model_runner.model, getattr(speculator, "model", None)
                )
            tilelang_calls = prepare.prepare_declared(registry)
            if tilelang_calls:
                prepare.release_host_memory()
            with torch.inference_mode():
                prepare.warm_declared(registry)
            if tilelang_calls:
                prepare.release_host_memory()
            # A step's Triton kernels (input preparation, sampling, verification,
            # drafting), specialized on the runner's buffers, the loaded heads and
            # the block tables of the KV cache groups (the layout is set by now).
            declare_step_kernels = getattr(
                self.model_runner, "declare_step_kernels", None
            )
            if declare_step_kernels is not None:
                with registry.activate():
                    declare_step_kernels()
            registry.warmup()
            if tilelang_calls:
                prepare.release_host_memory()
        if tilelang_calls:
            prepare.freeze("every declared kernel was prepared before memory profiling")
            with set_current_vllm_config(self.vllm_config):
                prepare.bind_declared(registry)
            stripped = prepare.purge_compile_state(registry)
            if stripped:
                logger.info(
                    "Purged post-bind TileLang compile state from %d kernels.",
                    stripped,
                )
            # Nothing compiles from here on: the JIT monitor reports (or, in error
            # mode, refuses) any other compile, Triton's included, from profiling on.
            from vllm.utils.jit_monitor import activate as activate_jit_monitor

            if self.observability_config.jit_monitor_mode != "off":
                activate_jit_monitor(
                    mode=self.observability_config.jit_monitor_mode,
                    verbose=self.observability_config.jit_monitor_verbose,
                )
        with contextlib.suppress(Exception):
            from spark_ds41.worker.cpu_affinity import apply_worker_thread_affinity

            apply_worker_thread_affinity(getattr(self, "_cpu_affinity_plan", None))
        logger.info(
            "Prepared %d TileLang calls and the registry's other kernels in %.1f s.",
            tilelang_calls,
            time.monotonic() - started,
        )

    def _startup_rendezvous(self, phase: str) -> None:
        """Wait on the host until every rank reaches ``phase``.

        Ranks finish loading and preparing kernels at their own pace. The wait
        lasts while every missing rank is alive, however long it takes, and fails
        naming a rank whose heartbeat stopped (see ``startup_rendezvous``).
        """
        group = get_world_group()
        if group.world_size == 1:
            return
        from spark_ds41.worker.startup_rendezvous import rendezvous

        self._set_startup_phase(f"waiting before {phase}")
        waited = rendezvous(
            torch.distributed.distributed_c10d._get_default_store(),
            group.rank,
            group.world_size,
            phase,
            envs.VLLM_STARTUP_HEARTBEAT_TIMEOUT_S,
            logger.info,
        )
        self._set_startup_phase(phase)
        if waited >= 1.0:
            logger.info("Waited %.1f s for every rank before %s.", waited, phase)

    def _roce_health_check(self) -> Callable[[], None] | None:
        """The RoCEnante health check of the TP communicator and PP P2P runtimes.

        Returns:
            The check callable, or None when neither is in use.
        """
        communicator = self._tp_communicator()
        comm = getattr(communicator, "roce_ar_comm", None)
        tp_check = getattr(comm, "check_health", None)
        pp_runtimes = self._pp_p2p_runtimes()
        if not pp_runtimes:
            return tp_check
        checks: list[Callable[[], None]] = []
        if tp_check is not None:
            checks.append(tp_check)
        for rt in pp_runtimes:
            pp_check = getattr(rt, "check_health", None)
            if pp_check is not None:
                checks.append(pp_check)
        if not checks:
            return None
        if len(checks) == 1:
            return checks[0]

        def _check_all() -> None:
            for fn in checks:
                fn()

        return _check_all

    def _roce_guarded(self, output):
        """Fail-stop RoCEnante check once the step's output is on the host.

        A RoCEnante wait that timed out records itself and freezes the runtime.
        A synchronous output already holds the sampled tokens on the host, so
        every collective of the step has completed and the check runs now; an
        asynchronous output is wrapped so the check runs right after its
        ``get_output()`` completes the copy.
        """
        check = self._roce_health_check()
        if isinstance(output, AsyncModelRunnerOutput):
            if check is None:
                return output
            return _RoceCheckedAsyncOutput(
                output,
                check,
                self._roce_failure,
            )
        if check is not None:
            check()
        return output

    def _roce_release_stale_step_lease(self) -> None:
        api = getattr(self, "_roce_active_step_busy_api", None)
        if api is not None:
            self._roce_active_step_busy_api = None
            _roce_busy_exit_on_stream(api)

    @contextmanager
    def _roce_execute_model_guard(self, scheduler_output: Any):
        """Hold one RoCE busy lease across ``execute_model``, keeping ``"spin"``
        leases open into ``sample_tokens`` whenever sampling is deferred."""
        self._roce_release_stale_step_lease()
        mode = self._roce_step_busy_mode(scheduler_output)
        self._roce_step_busy_mode_value = mode
        pending_api = _roce_busy_enter(mode)

        def _finish(output: Any) -> Any:
            nonlocal pending_api
            api, pending_api = pending_api, None
            runner = getattr(self, "model_runner", None)
            deferred = getattr(runner, "execute_model_state", None) is not None
            if deferred and mode == "spin" and api is not None:
                self._roce_active_step_busy_api = api
                return self._roce_guarded(output)
            if api is not None:
                _roce_busy_exit_on_stream(api)
            return self._roce_guarded(output)

        failed = False
        try:
            yield _finish
        except Exception as error:
            failed = True
            report = self._roce_failure()
            if report is not None:
                logger.error("GPU fail-stop root cause: %s", report)
                raise RuntimeError(report) from error
            raise
        finally:
            if pending_api is not None:
                runner = getattr(self, "model_runner", None)
                deferred = (
                    not failed
                    and getattr(runner, "execute_model_state", None) is not None
                )
                if deferred and mode == "spin":
                    self._roce_active_step_busy_api = pending_api
                else:
                    _roce_busy_exit_on_stream(pending_api)

    @contextmanager
    def _roce_sample_tokens_guard(self):
        """Continue or acquire the step's RoCE busy lease across ``sample_tokens``
        (including ``speculator.propose``) and release it in GPU stream order on
        every TP rank via a single coalesced tail callback."""
        mode = getattr(self, "_roce_step_busy_mode_value", "spin")
        inherited = getattr(self, "_roce_active_step_busy_api", None)
        if inherited is not None:
            self._roce_active_step_busy_api = None
            pending_api = inherited
        else:
            pending_api = _roce_busy_enter(mode)

        def _finish(output: Any) -> Any:
            nonlocal pending_api
            api, pending_api = pending_api, None
            if api is not None:
                _roce_busy_exit_on_stream(api)
            return self._roce_guarded(output)

        try:
            yield _finish
        except Exception as error:
            report = self._roce_failure()
            if report is not None:
                logger.error("GPU fail-stop root cause: %s", report)
                raise RuntimeError(report) from error
            raise
        finally:
            if pending_api is not None:
                _roce_busy_exit_on_stream(pending_api)

    def _roce_step_has_eager_prefill(
        self, scheduler_output: Any, n_tok: int, max_cg: int
    ) -> bool:
        """Return ``True`` when ``scheduler_output`` carries prefill work that
        executes eagerly rather than inside a captured CUDA graph."""
        has_prefill = bool(
            getattr(scheduler_output, "has_prefill", False)
            or getattr(scheduler_output, "scheduled_new_reqs", None)
            or getattr(scheduler_output, "scheduled_encoder_inputs", None)
        )
        per_req = getattr(scheduler_output, "num_scheduled_tokens", None)
        max_req_tok = 0
        if isinstance(per_req, dict) and per_req:
            spec_map = getattr(scheduler_output, "scheduled_spec_decode_tokens", None)
            runner = getattr(self, "model_runner", None)
            model_state = getattr(runner, "model_state", None)
            bonus = int(
                getattr(model_state, "num_new_sampled_tokens_per_step", 1) or 1
            )
            decode_q = int(getattr(runner, "decode_query_len", 0) or 32)
            for req_id, raw_toks in per_req.items():
                toks = int(raw_toks or 0)
                if toks > max_req_tok:
                    max_req_tok = toks
                if not has_prefill:
                    if isinstance(spec_map, dict):
                        spec_toks = spec_map.get(req_id)
                        if toks > bonus + (len(spec_toks) if spec_toks else 0):
                            has_prefill = True
                    elif toks > decode_q:
                        has_prefill = True
        if not has_prefill:
            return False

        if max_cg > 0 and n_tok <= max_cg:
            runner = getattr(self, "model_runner", None)
            cg_mgr = getattr(runner, "cudagraph_manager", None)
            cg_mode = getattr(cg_mgr, "cudagraph_mode", None)
            mixed_fn = getattr(cg_mode, "mixed_mode", None)
            mixed_mode = mixed_fn() if callable(mixed_fn) else None
            if mixed_mode is not None and getattr(mixed_mode, "name", "NONE") != "NONE":
                model_state = getattr(runner, "model_state", None)
                single_prefill_cg = int(
                    getattr(model_state, "single_request_prefill_cudagraph_tokens", 0)
                    or 0
                )
                if (
                    getattr(cg_mgr, "use_breakable_cg", False)
                    and isinstance(per_req, dict)
                    and len(per_req) == 1
                    and n_tok == single_prefill_cg
                ):
                    return False
                max_cg_q = getattr(model_state, "max_cudagraph_query_len", None)
                if not isinstance(max_cg_q, int) or (0 < max_req_tok <= max_cg_q):
                    return False
        return True

    def _roce_step_busy_mode(self, scheduler_output: Any) -> str:
        """Select RoCE proxy busy mode for this step from runtime configuration.

        Returns ``"none"`` for empty steps, ``"poll"`` for large eager prefill
        chunks (>= 4,096 tokens) when ``SPARKNET_ROCE_PREFILL_POLL_BUSY=1`` is
        set in the shape's configuration, and ``"spin"`` otherwise (keeping all
        decode CUDA-graph steps and sub-4K prompt prefills free of futex
        polling latency).
        """
        n_tok = int(getattr(scheduler_output, "total_num_scheduled_tokens", 0) or 0)
        if n_tok <= 0:
            return "none"
        if os.environ.get("SPARKNET_ROCE_PREFILL_POLL_BUSY", "0") == "1":
            comp_cfg = getattr(self, "compilation_config", None)
            max_cg = int(getattr(comp_cfg, "max_cudagraph_capture_size", 0) or 0)
            if n_tok >= max(4096, max_cg + 1):
                return "poll"
        return "spin"

    def engine_grid(self, spec: str) -> dict:
        """The engine cost grid (``GPUModelRunner.engine_grid``) for the dev-mode
        collective RPC, whose arguments arrive as strings: ``spec`` is JSON."""
        import json

        grid = getattr(self.model_runner, "engine_grid", None)
        if grid is None:
            raise NotImplementedError("engine_grid needs the V2 GPU model runner")
        with _collective_cause(self._roce_failure):
            result = grid(json.loads(spec))
        result["rank"] = self.rank
        return result
