# SPDX-License-Identifier: Apache-2.0
"""CUDA graph node-priority instantiation helper for GB10."""
from __future__ import annotations

import ctypes
import logging
import sys
import time
import torch

_CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY = 0x08
_CUDART = None
_SPARKNET_WAKE = None
_SPARKNET_NOOP = False
_LAST_WAKE_NS = 0
_INTRA_STEP_WAKE_COALESCE_NS = 500_000  # 0.5 ms (50x below 25 ms idle spin)
_L2PF_MOD = None
_LOGGED_ARM5 = False


def _wake_sparknet_proxies() -> None:
    global _SPARKNET_WAKE, _SPARKNET_NOOP, _LAST_WAKE_NS, _LOGGED_ARM5
    if not _LOGGED_ARM5:
        _LOGGED_ARM5 = True
        logging.getLogger(__name__).info(
            "[solo-noop arm5] intra-step proxy wake coalescing enabled"
        )
    if _SPARKNET_NOOP:
        return
    now_ns = time.monotonic_ns()
    wake = _SPARKNET_WAKE
    if wake is not None:
        if now_ns - _LAST_WAKE_NS >= _INTRA_STEP_WAKE_COALESCE_NS:
            _LAST_WAKE_NS = now_ns
            wake()
        return
    proxy_mod = sys.modules.get("sparknet.oneshot._proxy")
    if proxy_mod is None:
        _SPARKNET_NOOP = True
        return
    lib = getattr(proxy_mod, "_LIB", None)
    if lib is None:
        _SPARKNET_NOOP = True
        return
    wake_fn = getattr(lib, "roce_wake_all", None)
    if wake_fn is None:
        _SPARKNET_NOOP = True
        return
    set_host_wake = getattr(lib, "roce_set_host_wake", None)
    if set_host_wake is not None:
        set_host_wake(1)
    _SPARKNET_WAKE = wake_fn
    _LAST_WAKE_NS = now_ns
    wake_fn()


def _mark_l2_prefetch_dirty() -> None:
    global _L2PF_MOD
    l2pf = _L2PF_MOD
    if l2pf is None:
        l2pf = sys.modules.get("spark_ds41.model.l2_prefetch")
        if l2pf is None:
            return
        _L2PF_MOD = l2pf
    if l2pf.ENABLED:
        l2pf._persist_dirty = True


def _get_cudart():
    global _CUDART
    if _CUDART is None:
        lib = ctypes.CDLL("libcudart.so")
        lib.cudaGraphInstantiateWithFlags.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_uint64,
        ]
        lib.cudaGraphInstantiateWithFlags.restype = ctypes.c_int
        lib.cudaGraphLaunch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.cudaGraphLaunch.restype = ctypes.c_int
        lib.cudaGraphExecDestroy.argtypes = [ctypes.c_void_p]
        lib.cudaGraphExecDestroy.restype = ctypes.c_int
        _CUDART = lib
    return _CUDART


class PriorityCUDAGraph(torch.cuda.CUDAGraph):
    """Single cudaGraphExec_t (UseNodePriority 0x08) without retaining cudaGraph_t."""

    def __new__(cls, keep_graph: bool = False, num_rng_states: int = 8):
        instance = super().__new__(
            cls, keep_graph=keep_graph, num_rng_states=num_rng_states
        )
        instance._priority_exec = ctypes.c_void_p()
        instance._priority_lib = None
        return instance

    def instantiate(self) -> None:
        raw_fn = getattr(self, "raw_cuda_graph", None)
        raw = raw_fn() if raw_fn is not None else 0
        if not raw:
            super().instantiate()
            return
        try:
            lib = _get_cudart()
            exec_ptr = ctypes.c_void_p()
            rc = lib.cudaGraphInstantiateWithFlags(
                ctypes.byref(exec_ptr),
                ctypes.c_void_p(raw),
                ctypes.c_uint64(_CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY),
            )
        except Exception:
            super().instantiate()
            return
        if rc != 0 or not exec_ptr.value:
            super().instantiate()
            return
        self._destroy_priority_exec()
        self._priority_exec = exec_ptr
        self._priority_lib = lib

    def replay(self) -> None:
        _mark_l2_prefetch_dirty()
        _wake_sparknet_proxies()
        exec_ptr = getattr(self, "_priority_exec", None)
        if exec_ptr and exec_ptr.value:
            stream = torch.cuda.current_stream().cuda_stream
            rc = self._priority_lib.cudaGraphLaunch(exec_ptr, ctypes.c_void_p(stream))
            if rc != 0:
                raise RuntimeError(f"cudaGraphLaunch failed with error {rc}")
            return
        super().replay()

    def _destroy_priority_exec(self) -> None:
        exec_ptr = getattr(self, "_priority_exec", None)
        lib = getattr(self, "_priority_lib", None)
        if exec_ptr and exec_ptr.value and lib is not None:
            lib.cudaGraphExecDestroy(exec_ptr)
            self._priority_exec = ctypes.c_void_p()

    def reset(self) -> None:
        self._destroy_priority_exec()
        super().reset()

    def __del__(self) -> None:
        try:
            self._destroy_priority_exec()
        except Exception:
            pass
        super_del = getattr(super(), "__del__", None)
        if super_del is not None:
            try:
                super_del()
            except Exception:
                pass


def _profiling_cudagraph_managers(runner) -> list:
    managers = []
    if getattr(runner, "cudagraph_manager", None) is not None:
        managers.append(runner.cudagraph_manager)
    speculator = getattr(runner, "speculator", None)
    if speculator is not None:
        for candidate in vars(speculator).values():
            manager = (
                candidate
                if hasattr(candidate, "pool")
                else getattr(candidate, "manager", None)
            )
            if (
                manager is not None
                and hasattr(manager, "pool")
                and all(manager is not existing for existing in managers)
            ):
                managers.append(manager)
    return managers
