# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernel preparation for DeepSeek V4.1's TileLang kernel family.

Every TileLang kernel the deployment can launch is declared as a call, exactly as its
call site makes it, by the object that owns it, when that object is built
(``declare(calls, bind)``). After loading, the worker compiles every declared call
before any distributed work, in one thread pool (``prepare_declared``, through
``tilelang.prepare``), freezes TileLang's kernel cache, and lets each owner store its
kernels (``bind_declared``). From then on a call that was not declared raises
``KernelNotPreparedError`` on every rank alike, whatever each rank's disk cache holds,
instead of compiling inside a distributed forward, where the ranks that already have
the kernel would wait in a collective for the one that is compiling.

``calls()`` runs when the worker prepares, after the weights are loaded, so a call may
depend on what loading produced. The call site makes its call through the same key
function, so the declared call and the launched call cannot drift apart. Weight
processing transforms weights only.
"""

from __future__ import annotations

import contextlib
import threading
import weakref
from collections.abc import Callable, Iterable
from dataclasses import dataclass, fields, is_dataclass
from typing import Any

from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry, VllmJitKernel

# (TileLang JIT function, positional arguments, keyword arguments), exactly as the
# call site makes the call.
TileLangCall = tuple[Any, tuple[Any, ...], dict[str, Any]]


def call(function: Any, *args: Any, **kwargs: Any) -> TileLangCall:
    """One declared call of a ``@tilelang.jit`` function."""
    return function, args, kwargs


class _CallKey:
    """A hashable call (TileLang argument values need not be hashable)."""

    __slots__ = ("function", "args", "kwargs", "_key")

    def __init__(self, function: Any, args: tuple[Any, ...], kwargs: dict) -> None:
        self.function = function
        self.args = tuple(args)
        self.kwargs = dict(kwargs)
        self._key = (id(function), repr((self.args, sorted(self.kwargs.items()))))

    def __hash__(self) -> int:
        return hash(self._key)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _CallKey) and self._key == other._key

    def __repr__(self) -> str:
        name = getattr(self.function, "__name__", repr(self.function))
        return f"{name}{self._key[1]}"


Calls = Callable[[], Iterable[TileLangCall]]


class TileLangKernels(VllmJitKernel[_CallKey]):
    """DeepSeek V4.1's declared TileLang calls in the runner's JIT registry.

    A registration is ``(calls, bind, warm)``: ``calls()`` lists the owner's calls
    when the worker prepares; ``warm()`` runs kernels whose keys the call itself
    computes (casts, norms, routing) once on placeholder inputs; ``bind()`` stores
    the owner's kernels once the cache is frozen.
    """

    def __init__(self) -> None:
        super().__init__()
        self._prepared_calls: weakref.WeakSet[Calls] = weakref.WeakSet()

    def declared_keys(
        self, calls: Calls | None, bind=None, warm=None
    ) -> list[_CallKey]:
        if calls is None:
            return []
        return [_CallKey(function, args, kwargs) for function, args, kwargs in calls()]

    def get_warmup_keys(
        self, calls: Calls | None, bind=None, warm=None
    ) -> list[_CallKey]:
        if calls is None or calls in self._prepared_calls:
            return []
        return self.declared_keys(calls, bind, warm)

    def mark_prepared(self, calls: Calls | None) -> None:
        if calls is not None:
            self._prepared_calls.add(calls)

    def compile(self, compile_key: _CallKey) -> None:
        self.compile_many([compile_key])

    def compile_many(self, compile_keys: Iterable[_CallKey]) -> None:
        pending = [(key.function, key.args, key.kwargs) for key in compile_keys]
        if not pending:
            return
        _prepare_with_warm_index(pending)


TILELANG = TileLangKernels()


def declare(
    calls: Calls | None = None,
    bind: Callable[[], None] | None = None,
    warm: Callable[[], None] | None = None,
) -> None:
    """Declare an owner's TileLang kernels.

    ``calls()`` lists the calls of the owner's own ``@tilelang.jit`` functions,
    exactly as its call sites make them; they compile in one thread pool.
    ``warm()`` runs kernels whose compile keys the call itself computes (the
    casts, norms, mHC and routing) once, on placeholder inputs of the shapes the
    owner launches, on this rank alone. ``bind()`` stores the owner's kernels.

    Under a runner whose JIT registry collects (model construction and loading),
    ``calls()`` and ``warm()`` run when the worker prepares kernels, after loading,
    and ``bind()`` once they are prepared and the cache is frozen. Elsewhere
    (kernel tests) all three run now.
    """
    if JitWarmupRegistry.active() is None:
        if calls is not None:
            import tilelang

            tilelang.prepare(list(calls()))
        if warm is not None:
            warm()
        if bind is not None:
            bind()
        return
    JitWarmupRegistry.register(TILELANG, calls, bind, warm)


def declare_modules(*models: Any) -> None:
    """Let the modules of ``models`` declare their kernels, after loading.

    Calls ``quant_method.declare_layer_kernels(module)`` on every module's linear
    method that does (methods are often attached after a layer is built, so
    construction is not where they can declare), then ``module.declare_kernels()``
    on every module that defines it. Must run while the runner's JIT registry
    collects.
    """
    try:
        from vllm.model_executor.models.utils import StageMissingLayer

        missing_layer_types: tuple[type, ...] = (StageMissingLayer,)
    except Exception:
        missing_layer_types = ()
    seen: set[int] = set()
    modules: list[Any] = []
    for model in models:
        if model is None:
            continue
        for module in model.modules():
            if id(module) in seen:
                continue
            if missing_layer_types and isinstance(module, missing_layer_types):
                continue
            seen.add(id(module))
            modules.append(module)
            head = getattr(module, "lm_head", None)
            processor = getattr(module, "logits_processor", None)
            bind_head = getattr(processor, "prepare_vocab_projection", None)
            if head is not None and callable(bind_head):
                bind_head(head)
            method = getattr(module, "quant_method", None)
            declare_layer = getattr(method, "declare_layer_kernels", None)
            if declare_layer is not None:
                declare_layer(module)
            moe_kernel = getattr(method, "moe_kernel", None)
            if moe_kernel is not None:
                impl = getattr(moe_kernel, "impl", moe_kernel)
                fused_experts = getattr(impl, "fused_experts", None)
                declare_fe = getattr(fused_experts, "declare_kernels", None)
                if callable(declare_fe):
                    declare_fe()
    for module in modules:
        declare_own = getattr(module, "declare_kernels", None)
        if declare_own is not None:
            declare_own()


class _Progress:
    """Kernels prepared so far, for the startup rendezvous's progress reports."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.done = 0
        self.total = 0

    def start(self, total: int) -> None:
        with self._lock:
            self.done, self.total = 0, total

    def report(self, done: int, total: int) -> None:
        with self._lock:
            # tilelang.prepare counts the calls it compiles; keep the larger figures.
            self.done = max(self.done, done)
            self.total = max(self.total, total)

    def snapshot(self) -> tuple[int, int]:
        with self._lock:
            return self.done, self.total


PROGRESS = _Progress()


def declared_calls(registry: JitWarmupRegistry) -> list[TileLangCall]:
    """Every distinct TileLang call declared in ``registry``."""
    calls: dict[_CallKey, TileLangCall] = {}
    for kernel, registrations in registry.registrations():
        if kernel is not TILELANG:
            continue
        for args, kwargs in registrations:
            for key in kernel.declared_keys(*args, **kwargs):
                calls.setdefault(key, (key.function, key.args, key.kwargs))
    return list(calls.values())


_COMPILE_RESERVE_GIB = 8.0
_COMPILE_MEM_PER_WORKER_GIB = 3.0
_PROCESS_COMPILE_MEM_PER_WORKER_GIB = 1.0  # measured, experiments/2026-12-29-compile-process-memory
_TIGHT_MEMORY_GIB = 24.0
_FAST_LOAD_TIGHT_GIB = 12.0


def available_memory_gib(meminfo_path: str | Any = "/proc/meminfo") -> float | None:
    """Return host ``MemAvailable`` in GiB from ``/proc/meminfo``, or ``None`` if unavailable."""
    from pathlib import Path

    try:
        for line in Path(meminfo_path).read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                kib = int(line.split()[1])
                return kib / (1024.0 * 1024.0)
    except (OSError, ValueError, IndexError):
        return None
    return None


def _env_float(name: str, default: float) -> float:
    import os

    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return val if val > 0 else default
    except ValueError:
        return default


def compile_workers(
    *,
    available_gib: float | None = None,
    meminfo_path: str | Any = "/proc/meminfo",
) -> int:
    """Memory-aware compile parallelism for unified-memory GPUs.

    Respects ``TILELANG_COMPILE_WORKERS`` or ``MAX_JOBS`` when set (otherwise
    ``min(cpu_count, 12)``), then caps parallelism against live ``MemAvailable``
    leaving ``TILELANG_COMPILE_RESERVE_GIB`` (default 8 GiB, above the 5 GiB
    startup memguard kill line) and budgeting ``TILELANG_COMPILE_MEM_PER_WORKER_GIB``
    (default 3 GiB) per compiler worker.
    """
    import os
    from vllm import envs

    explicit = os.environ.get("TILELANG_COMPILE_WORKERS", "").strip()
    if explicit:
        try:
            base_limit = max(1, int(explicit))
        except ValueError:
            base_limit = max(1, min(os.cpu_count() or 8, 12))
    elif envs.MAX_JOBS:
        base_limit = max(1, int(envs.MAX_JOBS))
    else:
        base_limit = max(1, min(os.cpu_count() or 8, 12))

    avail = available_memory_gib(meminfo_path) if available_gib is None else available_gib
    return _memory_capped_workers(base_limit, avail, _COMPILE_MEM_PER_WORKER_GIB)


def _memory_capped_workers(
    limit: int, avail_gib: float | None, default_per_worker_gib: float
) -> int:
    """``limit``, or as many workers as ``avail_gib`` holds above the reserve."""
    if avail_gib is None:
        return limit
    reserve_gib = _env_float("TILELANG_COMPILE_RESERVE_GIB", _COMPILE_RESERVE_GIB)
    per_worker_gib = max(
        0.5, _env_float("TILELANG_COMPILE_MEM_PER_WORKER_GIB", default_per_worker_gib)
    )
    if avail_gib <= reserve_gib:
        return 1
    return max(1, min(limit, int((avail_gib - reserve_gib) // per_worker_gib)))


def _compile_cpu_count() -> int:
    """Cores a compile process may run on (``widen_compile_process_affinity``)."""
    import os

    with contextlib.suppress(Exception):
        from spark_ds41.worker import cpu_affinity

        cpus = cpu_affinity.compile_process_cpus(cpu_affinity.partition_cpu_affinity())
        if cpus:
            return len(cpus)
    return os.cpu_count() or 8


def _process_compile_workers(
    *,
    available_gib: float | None = None,
    meminfo_path: str | Any = "/proc/meminfo",
) -> int:
    """Compile processes for ``_prepare_misses_in_processes``: one for each core they
    may run on. More than that are no faster and only take memory
    (experiments/2026-12-24-candidate-90).

    ``MAX_JOBS`` does not apply: it sizes extension builds, whose jobs are far larger
    than one kernel's, and the recipe's 2 left a cold boot compiling on two cores.
    ``TILELANG_COMPILE_WORKERS`` still sets the limit, and free memory always caps it.
    """
    import os

    limit = _compile_cpu_count()
    explicit = os.environ.get("TILELANG_COMPILE_WORKERS", "").strip()
    if explicit:
        with contextlib.suppress(ValueError):
            limit = int(explicit)
    avail = available_memory_gib(meminfo_path) if available_gib is None else available_gib
    return _memory_capped_workers(
        max(1, limit), avail, _PROCESS_COMPILE_MEM_PER_WORKER_GIB
    )


def _private_memory_gib(pids: Iterable[int], proc: str | Any = "/proc") -> float:
    """Resident memory the processes ``pids`` share with no other, in GiB."""
    import os
    from pathlib import Path

    pages = 0
    for pid in pids:
        with contextlib.suppress(OSError, ValueError, IndexError):
            fields = (Path(proc) / str(pid) / "statm").read_text().split()
            pages += int(fields[1]) - int(fields[2])
    return pages * os.sysconf("SC_PAGE_SIZE") / 2**30


def _fast_load_workers(
    count: int,
    *,
    available_gib: float | None = None,
    meminfo_path: str | Any = "/proc/meminfo",
) -> int:
    """Worker threads for warm disk-cache loads (dlopen + JSON params), throttled
    when host ``MemAvailable`` is tight after weight loading."""
    import os

    cpus = os.cpu_count() or 4
    avail = available_memory_gib(meminfo_path) if available_gib is None else available_gib
    cap = 2 if (avail is not None and avail < _FAST_LOAD_TIGHT_GIB) else 8
    return max(1, min(count, cpus, cap))


def _jit_function(value: Any) -> Any:
    """``value``, or the ``tilelang.jit`` function a ``functools`` cache wraps."""
    return value.__wrapped__ if hasattr(value, "cache_info") else value


def _resolve_jit_import(impl: Any) -> tuple[str, str] | None:
    import importlib
    import sys

    fn = getattr(impl, "func", None)
    orig = getattr(fn, "orig_func", fn)
    mod_name = getattr(orig, "__module__", None)
    attr_name = getattr(orig, "__name__", None)
    if not mod_name or mod_name == "__main__" or not attr_name:
        return None
    mod = sys.modules.get(mod_name)
    if mod is None:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            return None
    if _jit_function(getattr(mod, attr_name, None)) is impl:
        return (mod_name, attr_name)
    for name, value in vars(mod).items():
        if _jit_function(value) is impl:
            return (mod_name, name)
    return None


def _is_plain(value: Any) -> bool:
    """Whether ``value`` reaches another process unchanged. TVM objects do not: their
    pickle drops custom dtypes' bitwidths (#1395). A dtype by itself is a string."""
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return True
    if isinstance(value, (tuple, list)):
        return all(map(_is_plain, value))
    if isinstance(value, dict):
        return all(_is_plain(k) and _is_plain(v) for k, v in value.items())
    if is_dataclass(value) and not isinstance(value, type):
        return all(_is_plain(getattr(value, field.name)) for field in fields(value))
    return False


@dataclass(frozen=True)
class _CompileJob:
    """A declared call as a compile process makes it: the function by name, and what
    this process resolved its target to."""

    module: str
    attr: str
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    target: str
    target_host: str | None
    execution_backend: str
    cache_dir: str
    additional_config: dict[str, Any]


def _compile_job(call: TileLangCall, cache_dir: str) -> _CompileJob | None:
    """``call`` for a compile process, or ``None`` if only this process can trace it."""
    from tilelang.cache import _resolve_cache_dispatch

    from spark_ds41.cluster_features import get_additional_config

    impl, args, kwargs = call
    name = _resolve_jit_import(impl)
    if name is None or not _is_plain(args) or not _is_plain(kwargs):
        return None
    impl.initialize_jit_mode(*args, **kwargs)
    if not impl.is_lazy_mode():
        return None
    cache, context, _ = _resolve_cache_dispatch(
        impl.target, impl.target_host, impl.execution_backend, False
    )
    if not getattr(cache, "supports_disk_cache", False):
        return None
    host = context.target_host
    return _CompileJob(
        *name,
        args,
        kwargs,
        target=str(context.target),
        target_host=None if host is None else str(host),
        execution_backend=context.execution_backend.name,
        cache_dir=cache_dir,
        additional_config=get_additional_config(),
    )


def _compile_in_process(job: _CompileJob) -> tuple[str, bool]:
    """Entry point of a compile process: trace ``job``'s call, compile it and publish it
    to the disk cache. Returns its cache key, and whether the kernel returns outputs."""
    with contextlib.suppress(Exception):
        from spark_ds41.worker.cpu_affinity import widen_compile_process_affinity

        widen_compile_process_affinity()
    import importlib
    import traceback
    from copy import copy

    try:
        from tilelang import env as tl_env
        from tilelang.cache import _resolve_cache_dispatch
        from tilelang.jit import _merge_func_compile_args
        from tilelang.transform.pass_config import normalize_pass_configs

        from spark_ds41 import cluster_features

        tl_env.TILELANG_CACHE_DIR = job.cache_dir
        cluster_features._ACTIVE_ADDITIONAL_CONFIG = job.additional_config
        impl = copy(_jit_function(getattr(importlib.import_module(job.module), job.attr)))
        impl.target = job.target
        impl.mode = "lazy"
        func = impl.get_tir(*job.args, **job.kwargs)
        out_idx, pass_configs, compile_flags = _merge_func_compile_args(
            func, impl.out_idx, impl.pass_configs, impl.compile_flags
        )
        cache, context, verbose = _resolve_cache_dispatch(
            job.target, job.target_host, job.execution_backend, impl.verbose
        )
        options = dict(
            out_idx=out_idx,
            backend_context=context,
            pass_configs=normalize_pass_configs(pass_configs),
            compile_flags=compile_flags,
            verbose=verbose,
        )
        key, kernel = cache.lookup(func=func, **options)
        if kernel is None:
            cache.compile_to_disk(func, key=key, **options)
        return key, out_idx is not None
    except Exception as exc:
        # TVM exceptions can hold FFI objects, which do not pickle.
        raise RuntimeError(
            f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        ) from None


def _load_by_key(impl: Any, cache_key: str, callee_alloc: bool = False) -> Any:
    """The kernel ``cache_key`` names, from memory or the disk cache, without tracing the
    call it was compiled for; ``None`` if no root has it. Only for a kernel that writes in
    place or allocates its own outputs: others need their traced function."""
    import tilelang.cache as tl_cache
    from tilelang import env as tl_env
    from tilelang import tvm
    from tilelang.cache.kernel_cache import normalize_pass_configs

    cache, context, *_ = tl_cache._resolve_cache_dispatch(
        impl.target if impl.target is not None else tl_env.get_default_target(),
        impl.target_host,
        impl.execution_backend
        if impl.execution_backend is not None
        else tl_env.get_default_execution_backend(),
        False,
    )
    with cache._lock:
        kernel = cache._memory_cache.get(cache_key)
    if kernel is not None:
        return kernel
    stub = tvm.tirx.PrimFunc([], tvm.tirx.Evaluate(0)).with_attr("global_symbol", "main")
    if callee_alloc:
        stub = stub.with_attr("tl.callee_allocated_outputs", 1)
    kernel = cache._load_kernel_from_disk(
        cache_key,
        context,
        impl.out_idx,
        normalize_pass_configs(impl.pass_configs),
        impl.compile_flags,
        stub,
        False,
    )
    if kernel is None:
        return None
    with cache._lock:
        return cache._memory_cache.setdefault(cache_key, kernel)


# Fewer missing kernels than this compile in threads: a process pool costs more to start.
_PROCESS_PREPARE_MISSES = 4
# Free memory is read again, and the pool resized to it, every so many kernels.
_POOL_CHECK_KERNELS = 16

# The exchange of compiled kernels with the other ranks, while the worker prepares.
_SHARE: Any = None


def share_compiles(store: Any) -> None:
    """Share missing kernels over the worker group's startup store."""
    from spark_ds41.tilelang.kernel_share import KernelShare

    global _SHARE
    _SHARE = KernelShare(store)


def stop_sharing() -> None:
    """Free what this rank published. Every rank must have prepared its kernels."""
    global _SHARE
    if _SHARE is not None:
        _SHARE.delete_published()
        _SHARE = None


def _prepare_misses_in_processes(
    miss_calls: list[TileLangCall],
    progress: Callable[[int, int], None] | None,
    share: Any = None,
) -> list[Any] | None:
    """Trace and compile the calls no cache holds in one ``spawn`` process pool.

    Tracing a kernel takes this process about half a second and holds its interpreter,
    so the pool's processes trace what they compile and this one only loads the results.
    That also keeps TVM's, LLVM's and glibc's compiler heaps out of the worker that will
    serve, on GPUs that share its memory.

    With ``share`` (a ``KernelShare`` begun on these calls) a call another rank has
    claimed is submitted once that rank's files are in this rank's cache.

    Returns the ``JITKernel`` of each call, or ``None`` if a call cannot be made by
    another process, so the caller falls back to threads.
    """
    import concurrent.futures
    import multiprocessing
    import os
    from collections import deque
    from tilelang import env as tl_env
    from vllm.logger import init_logger

    from spark_ds41.cpu_lists import empty_cpu_lists
    from spark_ds41.worker.mem_utils import reclaim_uma_memory

    if not tl_env.is_cache_enabled():
        return None
    logger = init_logger(__name__)
    cache_dir = os.pathsep.join(tl_env.get_cache_read_dirs())
    calls = []
    for impl, args, kwargs in miss_calls:
        kwargs = dict(kwargs)
        kwargs.update(kwargs.pop("__tune_params", {}))
        calls.append((impl, args, kwargs))
    jobs = [_compile_job(call, cache_dir) for call in calls]
    if None in jobs:
        return None

    total = len(jobs)
    results: list[Any] = [None] * total
    done = 0
    pool: Any = None
    pool_workers = 0
    running: dict[Any, int] = {}
    left = deque(range(total))

    def workers() -> tuple[int, bool]:
        """Processes that free memory allows, counting what the pool already holds."""

        def available() -> float | None:
            free = available_memory_gib()
            if free is None:
                return None
            pids = list(getattr(pool, "_processes", None) or ())
            return free + _private_memory_gib(pids)

        free = available()
        tight = free is not None and free < _TIGHT_MEMORY_GIB
        if tight:
            reclaim_uma_memory(synchronize=False)
            if pool is None or _process_compile_workers(available_gib=free) < pool_workers:
                empty_cpu_lists()  # that memory is free too, but ``available`` leaves it out
            free = available()
        return _process_compile_workers(available_gib=free), tight

    def finish(futures: Iterable[Any]) -> None:
        nonlocal done
        for future in futures:
            index = running.pop(future)
            impl, args, kwargs = calls[index]
            try:
                key, has_outputs = future.result()
                if has_outputs:
                    # Its loader needs the traced function; the disk cache has the rest.
                    kernel = impl.compile(*args, **kwargs)
                else:
                    kernel = _load_by_key(impl, key)
                if kernel is None:
                    raise RuntimeError(f"no published cache entry {key}")
            except Exception:
                # The caller retries with threads. Name the failing specialization.
                logger.warning(
                    "TileLang process compilation failed for %s.%s (call=%d/%d workers=%d)",
                    jobs[index].module,
                    jobs[index].attr,
                    index + 1,
                    total,
                    pool_workers,
                )
                raise
            impl._record_prepared_kernel(impl.func.parse_args(*args, **kwargs)[0], kernel)
            results[index] = kernel
            done += 1
            if progress is not None:
                progress(done, total)
            if share is not None:
                share.finished(index, key)

    # MultiprocExecutor spawns node_rank=0 WorkerProc with daemon=True, which
    # Python's BaseProcess.start() blocks from spawning children unless cleared
    # for the lifetime of this bounded compile pool.
    cur_proc = multiprocessing.current_process()
    was_daemon = cur_proc.daemon
    if was_daemon:
        cur_proc.daemon = False

    try:
        while done < total:
            allowed, tight = workers()
            if pool is not None and allowed < pool_workers:
                finish(list(concurrent.futures.as_completed(running)))
                pool.shutdown(wait=True)
                pool = None
            if pool is None and done < total:
                pool_workers = allowed
                pool = concurrent.futures.ProcessPoolExecutor(
                    pool_workers,
                    mp_context=multiprocessing.get_context("spawn"),
                    # A compiler's heap grows with the kernels it has compiled.
                    max_tasks_per_child=32 if tight else 64,
                )
                logger.info(
                    "TileLang process compile: %d of %d kernels left, %d worker(s)",
                    total - done,
                    total,
                    pool_workers,
                )
            check_at = min(total, done + _POOL_CHECK_KERNELS)
            while done < check_at:
                # One job a process beyond those it runs, so none waits for this one.
                while left and len(running) < 2 * pool_workers:
                    index = left.popleft()
                    if share is None or share.claim(index):
                        running[pool.submit(_compile_in_process, jobs[index])] = index
                if share is not None and (ready := share.arrived(idle=not running)):
                    left.extend(ready)
                    continue
                finish(
                    concurrent.futures.wait(
                        running,
                        timeout=0.5 if share is not None and share.awaited else None,
                        return_when=concurrent.futures.FIRST_COMPLETED,
                    ).done
                )
    finally:
        if share is not None:
            share.end()
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        if was_daemon:
            cur_proc.daemon = True

    return results


def _prepare_index_provenance(cache_namespace: str) -> str:
    """Content-addressed digest of all DeepSeek V4.1 TileLang Python sources,
    cache namespace (root-independent so read-only multi-root caches share
    warm indexes under TileLang #3807), GPU capability, and codegen-affecting
    environment vars."""
    import hashlib
    import os
    from pathlib import Path
    import torch

    h = hashlib.sha256()
    h.update(b"vllm-ds41-prepare-index-v3\0")
    h.update(cache_namespace.encode("utf-8"))
    h.update(b"\0")
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability()
        h.update(f"sm_{cap[0]}_{cap[1]}\0".encode("utf-8"))

    # Hash all codegen/cache-affecting env vars
    for key in sorted(os.environ):
        if key.startswith(
            (
                "TILELANG_",
                "VLLM_DS41_",
                "SPARK_DS41F_",
            )
        ):
            if key in (
                "TILELANG_CACHE_DIR",
                "TILELANG_COMPILE_WORKERS",
                "TILELANG_COMPILE_RESERVE_GIB",
                "TILELANG_COMPILE_MEM_PER_WORKER_GIB",
                "SPARK_DS41F_ENGRAM_CACHE_ROWS",
            ):
                continue
            h.update(f"{key}={os.environ[key]}\0".encode("utf-8"))

    from spark_ds41.cluster_features import provenance_fingerprint

    fp = provenance_fingerprint()
    if fp:
        h.update(f"additional_config={fp}\0".encode("utf-8"))

    # Hash every .py file under spark_ds41/ using package-relative paths so
    # wheel installs and editable checkouts share warm indexes.
    pkg_root = Path(__file__).resolve().parents[1]
    py_files = sorted(pkg_root.rglob("*.py")) if pkg_root.is_dir() else []
    for path in py_files:
        h.update(str(path.relative_to(pkg_root)).encode("utf-8"))
        h.update(b"\0")
        try:
            h.update(path.read_bytes())
        except OSError:
            h.update(b"<unreadable>")
        h.update(b"\0")
    return h.hexdigest()


def _call_index_sig(impl: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> str | None:
    """Stable string key for a declared lazy-mode TileLang call."""
    fn = getattr(impl, "func", None)
    orig = getattr(fn, "orig_func", None) or getattr(fn, "func", fn)
    mod = getattr(orig, "__module__", None)
    qual = getattr(orig, "__qualname__", None)
    if not mod or not qual:
        return None
    try:
        from tilelang.cache.kernel_cache import normalize_pass_configs

        pc = normalize_pass_configs(impl.pass_configs)
        payload = (
            mod,
            qual,
            repr(args),
            repr(sorted(kwargs.items())),
            repr(impl.out_idx),
            repr(impl.execution_backend),
            repr(impl.target),
            repr(impl.target_host),
            repr(sorted(pc.items())) if isinstance(pc, dict) else repr(pc),
            repr(impl.compile_flags),
        )
        return repr(payload)
    except Exception:
        return None


def _prepare_with_warm_index(calls: list[TileLangCall]) -> None:
    """Load warm-cached declared kernels directly from TileLang's disk cache
    without re-elaborating Python AST -> TVM TIRScript (``impl.get_tir()``),
    falling back seamlessly to ``tilelang.prepare()`` on any miss, disabled
    cache, or unsupported output ABI."""
    import concurrent.futures
    import json
    import os
    import time
    from pathlib import Path
    import tilelang
    import tilelang.cache as tl_cache
    from tilelang import env as tl_env
    from vllm.logger import init_logger

    logger = init_logger(__name__)
    t_start = time.monotonic()

    if not calls or not tl_env.is_cache_enabled() or tl_cache.frozen() is not None:
        tilelang.prepare(calls, num_workers=compile_workers(), progress=PROGRESS.report)
        return

    try:
        default_kc, default_bc, *_ = tl_cache._resolve_cache_dispatch(
            tl_env.get_default_target(),
            None,
            tl_env.get_default_execution_backend(),
            False,
        )
        get_cache_path = getattr(default_kc, "_get_write_cache_path", None) or default_kc._get_cache_path
        cache_dir = get_cache_path("")
        cache_namespace = default_kc._get_cache_namespace()
        read_roots = (
            tl_env.get_cache_read_dirs()
            if hasattr(tl_env, "get_cache_read_dirs")
            else [str(Path(cache_dir).parent.parent)]
        )
    except Exception:
        cache_dir = None
        cache_namespace = None
        read_roots = []

    if not cache_dir or not cache_namespace:
        tilelang.prepare(calls, num_workers=compile_workers(), progress=PROGRESS.report)
        return

    prov = _prepare_index_provenance(cache_namespace)
    index_name = f"prepare-index-{prov[:16]}.json"
    index_path = Path(cache_dir).parent / index_name
    index: dict[str, dict[str, Any]] = {}
    # Load warm-index entries across all multi-root cache directories (#3807)
    # in reverse lookup order so higher-priority roots override lower ones.
    index_candidates = [Path(root) / cache_namespace / index_name for root in read_roots]
    if index_path not in index_candidates:
        index_candidates.insert(0, index_path)
    for cand_path in reversed(index_candidates):
        if not cand_path.is_file():
            continue
        try:
            loaded = json.loads(cand_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and loaded.get("provenance") == prov:
                entries = loaded.get("entries")
                if isinstance(entries, dict):
                    index.update(entries)
        except Exception:
            continue

    fast_jobs: list[tuple[Any, tuple[Any, ...], dict[str, Any], Any, str, dict[str, Any]]] = []
    miss_items: list[tuple[TileLangCall, str | None]] = []
    seen_fast: set[tuple[int, Any]] = set()

    for call_item in calls:
        impl, args, kwargs = call_item
        kw = dict(kwargs)
        kw.update(kw.pop("__tune_params", {}))
        try:
            impl.initialize_jit_mode(*args, **kw)
            if not impl.is_lazy_mode():
                miss_items.append((call_item, None))
                continue
            key = impl.func.parse_args(*args, **kw)[0]
        except Exception:
            miss_items.append((call_item, None))
            continue

        if impl._get_prepared_kernel(key) is not None:
            continue
        if (id(impl), key) in seen_fast:
            continue

        sig = _call_index_sig(impl, args, kw)
        entry = index.get(sig) if sig is not None else None
        # Only fast-load in-place (out_idx=None) or TVM-FFI callee-allocated
        # outputs: non-callee-allocated outputs need PrimFunc dynamic_symbolic_map.
        can_fast = (
            entry is not None
            and isinstance(entry.get("cache_key"), str)
            and (impl.out_idx is None or bool(entry.get("callee_alloc", False)))
        )
        if can_fast:
            seen_fast.add((id(impl), key))
            fast_jobs.append((impl, args, kw, key, sig, entry))
        else:
            miss_items.append((call_item, sig))

    done_count = 0
    total_count = len(fast_jobs) + len(miss_items)
    PROGRESS.start(total_count)

    if fast_jobs:
        def _load_one(job):
            impl, args, kw, key, sig, entry = job
            try:
                kernel = _load_by_key(
                    impl, entry["cache_key"], bool(entry.get("callee_alloc", False))
                )
            except Exception:
                kernel = None
            if kernel is None:
                import shutil

                stale = get_cache_path(entry["cache_key"])
                if os.path.exists(stale):
                    shutil.rmtree(stale, ignore_errors=True)
            return (impl, args, kw, key, sig, kernel)

        with concurrent.futures.ThreadPoolExecutor(
            _fast_load_workers(len(fast_jobs)), "tl-prepare-fast"
        ) as ex:
            for impl, args, kw, key, sig, kernel in ex.map(_load_one, fast_jobs):
                if kernel is not None:
                    impl._record_prepared_kernel(key, kernel)
                    done_count += 1
                    PROGRESS.report(done_count, total_count)
                else:
                    # Cache entry vanished or failed integrity check: fall back cleanly
                    miss_items.append(((impl, args, kw), sig))

    if miss_items:
        miss_calls = [item[0] for item in miss_items]
        base_done = done_count

        def _miss_progress(done: int, _tot: int) -> None:
            PROGRESS.report(base_done + done, total_count)

        compiled = None
        compile_backend = "thread"
        # The four vocabulary packing kernels run before the startup store is
        # attached. Starting a fresh process pool for each small batch is costly.
        if len(miss_calls) >= _PROCESS_PREPARE_MISSES and (
            _SHARE is not None or len(miss_calls) > 4
        ):
            try:
                if _SHARE is not None:
                    _SHARE.begin(prov, [sig for _, sig in miss_items], get_cache_path)
                compiled = _prepare_misses_in_processes(
                    miss_calls, _miss_progress, _SHARE
                )
                if compiled is not None:
                    compile_backend = "process"
                    if _SHARE is not None:
                        logger.info(
                            "TileLang process compile: %d of %d kernels came from other "
                            "ranks, %d differed here, %.1f MiB published so far",
                            _SHARE.received,
                            len(miss_calls),
                            _SHARE.differed,
                            _SHARE.published_bytes / 2**20,
                        )
            except Exception as exc:
                logger.warning(
                    "TileLang process-based prepare fell back to threads: %s", exc
                )
                compiled = None
        if compiled is None:
            compiled = tilelang.prepare(
                miss_calls, num_workers=compile_workers(), progress=_miss_progress
            )
        updated = False
        for (_, sig), kernel in zip(miss_items, compiled or ()):
            if sig is None:
                continue
            ckey = getattr(kernel, "_tilelang_cache_key", None)
            if not isinstance(ckey, str):
                continue
            adapter = getattr(kernel, "adapter", None)
            callee_alloc = bool(
                getattr(adapter, "_ffi_callee_allocated_output_abi", False)
            )
            new_entry = {"cache_key": ckey, "callee_alloc": callee_alloc}
            if index.get(sig) != new_entry:
                index[sig] = new_entry
                updated = True
        if updated:
            try:
                index_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = index_path.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
                tmp_path.write_text(
                    json.dumps(
                        {"provenance": prov, "entries": index},
                        separators=(",", ":"),
                        sort_keys=True,
                    ),
                    encoding="utf-8",
                )
                os.replace(tmp_path, index_path)
            except OSError:
                pass

    logger.info(
        "TileLang warm index: %d fast-loaded, %d compiled/missed (%s) in %.2f s (index=%s)",
        done_count,
        len(miss_items),
        compile_backend if miss_items else "warm",
        time.monotonic() - t_start,
        index_path.name,
    )


def prepare_declared(registry: JitWarmupRegistry) -> int:
    """Compile every TileLang call declared in ``registry`` in one thread pool;
    return the number of distinct calls."""
    calls = declared_calls(registry)
    _prepare_with_warm_index(calls)
    for kernel, registrations in registry.registrations():
        if kernel is not TILELANG:
            continue
        for args, _ in registrations:
            if args:
                TILELANG.mark_prepared(args[0])
    return len(calls)


def release_host_memory() -> None:
    """Return the compile threads' freed heap and warmup allocator blocks to the
    system (glibc keeps a malloc arena per thread and libc10 retains mimalloc
    CPU tensor segments), and what the ended compile processes left on the lists of
    their CPUs, so memory profiling starts from what serving holds."""
    from spark_ds41.cpu_lists import empty_cpu_lists
    from spark_ds41.worker.mem_utils import reclaim_uma_memory

    reclaim_uma_memory(synchronize=True)
    empty_cpu_lists()


_SAFE_CELL_ATOMS = (int, float, str, bytes, bool, type(None), type)


def _cell_key(value: Any) -> Any:
    if isinstance(value, _SAFE_CELL_ATOMS):
        return (type(value), value)
    if isinstance(value, tuple):
        return (tuple, tuple(_cell_key(x) for x in value))
    return ("id", id(value))


def _callback_dedup_key(callback: Callable[[], None], deduplicate_closures: bool) -> Any:
    if not deduplicate_closures:
        return ("id", id(callback))
    code = getattr(callback, "__code__", None)
    if code is None or getattr(callback, "__self__", None) is not None:
        return ("id", id(callback))
    closure = getattr(callback, "__closure__", None)
    if not closure:
        return ("code", code)
    try:
        cells = tuple(_cell_key(cell.cell_contents) for cell in closure)
    except (TypeError, ValueError):
        return ("id", id(callback))
    return ("closure", code, cells)


def _callbacks(
    registry: JitWarmupRegistry,
    index: int,
    *,
    deduplicate_closures: bool = False,
) -> list[Callable[[], None]]:
    found: dict[Any, Callable[[], None]] = {}
    for kernel, registrations in registry.registrations():
        if kernel is not TILELANG:
            continue
        for args, _ in registrations:
            callback = args[index] if len(args) > index else None
            if callback is not None:
                key = _callback_dedup_key(callback, deduplicate_closures)
                found.setdefault(key, callback)
    return list(found.values())


def warm_declared(registry: JitWarmupRegistry) -> int:
    """Run every owner's ``warm()`` (before ``freeze``); return how many ran."""
    callbacks = _callbacks(registry, 2, deduplicate_closures=True)
    for warm in callbacks:
        warm()
    return len(callbacks)


def freeze(reason: str) -> None:
    """Refuse every TileLang kernel that is not prepared, from now on."""
    from tilelang.cache import freeze as freeze_cache

    freeze_cache(reason)


def is_frozen() -> bool:
    """Return True once the TileLang kernel cache has been frozen."""
    from tilelang.cache import frozen

    return frozen() is not None


_BOUND_CACHE: dict[_CallKey, Any] | None = None


def launch(entry: TileLangCall) -> Any:
    """Return the prepared kernel for ``entry``, reusing bindings within ``bind_declared``."""
    function, args, kwargs = entry
    if _BOUND_CACHE is not None:
        key = _CallKey(function, args, kwargs)
        kernel = _BOUND_CACHE.get(key)
        if kernel is None:
            kernel = function(*args, **kwargs)
            _BOUND_CACHE[key] = kernel
        return kernel
    return function(*args, **kwargs)


def bind_declared(registry: JitWarmupRegistry) -> None:
    """Let every owner store its prepared kernels (after ``freeze``, so a bind that
    asks for an undeclared call fails by name)."""
    global _BOUND_CACHE
    _BOUND_CACHE = {}
    try:
        for bind in _callbacks(registry, 1):
            bind()
    finally:
        _BOUND_CACHE = None


def purge_compile_state(registry: JitWarmupRegistry | None = None) -> int:
    """Release post-bind TileLang/TVM IR and source strings kept only for
    compilation or debugging, clear in-memory compile caches, and return freed
    host heap pages to the OS.

    Safe after ``freeze`` and ``bind_declared``: every bound ``JITKernel`` has
    already finalized its runtime ``torch_function`` closure and loaded its
    shared library executable, so ``prim_func``, ``ir_module``, and source
    strings are no longer read on the serving path.
    """
    stripped = 0
    seen_kernels: set[int] = set()

    def _strip_kernel(kernel: Any) -> None:
        nonlocal stripped
        if kernel is None or id(kernel) in seen_kernels:
            return
        seen_kernels.add(id(kernel))
        if getattr(kernel, "torch_function", None) is None:
            return
        adapter = getattr(kernel, "adapter", None)
        if adapter is not None:
            for attr in (
                "ir_module",
                "wrapped_source",
                "kernel_global_source",
                "host_kernel_source",
                "device_kernel_source",
            ):
                if getattr(adapter, attr, None) is not None:
                    setattr(adapter, attr, None)
        if getattr(kernel, "prim_func", None) is not None:
            kernel.prim_func = None
        stripped += 1

    try:
        import tilelang.cache as tl_cache

        for map_name in ("_dispatch_map", "_ascend_dispatch_map", "_pto_dispatch_map"):
            dispatch_map = getattr(tl_cache, map_name, None)
            if not isinstance(dispatch_map, dict):
                continue
            for kc in dispatch_map.values():
                lock = getattr(kc, "_lock", None)
                mem = getattr(kc, "_memory_cache", None)
                if not isinstance(mem, dict):
                    continue
                if lock is not None:
                    with lock:
                        kernels = list(mem.values())
                else:
                    kernels = list(mem.values())
                for kernel in kernels:
                    _strip_kernel(kernel)
    except Exception:
        pass

    if registry is not None and hasattr(registry, "registrations"):
        seen_impls: set[int] = set()
        for entry in declared_calls(registry):
            fn = entry[0]
            impl = getattr(fn, "__wrapped__", fn)
            for candidate in (fn, impl):
                if id(candidate) in seen_impls:
                    continue
                seen_impls.add(id(candidate))
                kcache = getattr(candidate, "_kernel_cache", None)
                if isinstance(kcache, dict):
                    for kernel in list(kcache.values()):
                        _strip_kernel(kernel)
                cf_cache = getattr(candidate, "_call_form_cache", None)
                if isinstance(cf_cache, dict):
                    cf_cache.clear()

    release_host_memory()
    return stripped
