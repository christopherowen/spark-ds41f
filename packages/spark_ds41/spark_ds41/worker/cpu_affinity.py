# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deterministic CPU core affinity partitioning for heterogeneous ARMv9 / GB10 nodes.

On NVIDIA GB10 (20 ARMv9.2 cores across two asymmetric DSU L3 clusters:
- Cluster 0, 8 MiB shared L3: 5x Cortex-A725 efficiency cores cpu0..4 at 2.808 GHz /
  512 KiB L2 and 5x Cortex-X925 performance cores cpu5..9 at 3.900 GHz / 2048 KiB L2;
- Cluster 1, 16 MiB shared L3: 5x Cortex-A725 efficiency cores cpu10..14 [reserved
  outside container for host OS / client] and 5x Cortex-X925 performance cores
  cpu15..19 at 3.900 GHz / 2048 KiB L2, with prime core cpu19 at capacity 1024),

every process and thread is placed deterministically onto its matching processor tier
and L3 cache domain with zero overlap on critical serving cores:
- `proxy_cpus`: prime Cluster-1 Cortex-X925 (CPU 19) for `sparknet-proxy` (TP RoCE);
  empty `()` on single-node local shapes (`tp1`) where no RoCE proxy exists.
- `pp_proxy_cpus`: dedicated Cluster-1 Cortex-X925 (CPU 16) for `sparknet-p2p` when
  pipeline-parallel one-shot P2P (`VLLM_PP_SPARKNET_P2P=1`) is active.
- `worker_main_cpus`: dedicated Cluster-1 Cortex-X925 (CPU 18 on multi-node, sharing
  the 16 MiB L3 with `sparknet-proxy` and `EngineCore`; prime CPU 19 on `tp1`) for
  `VLLM::Worker_TP*`, with `torch.set_num_threads(1)` once steady-state serving starts.
- `engine_core_cpus`: dedicated Cluster-1 Cortex-X925 (CPU 17 on Rank 0; parked in
  C-state on headless worker nodes) for `VLLM::EngineCore`, with `torch.set_num_threads(1)`.
- `ipc_cpus`: dedicated Cluster-1 Cortex-X925 (CPU 15 on GB10, sharing the 16 MiB L3
  with `worker_main_cpus` and `engine_core_cpus`) for per-step critical-path IPC threads
  (`WorkerAsyncOutputCopy` and `ZMQbg/IO/*`).
- `engram_cpus`: dedicated Cluster-0 Cortex-X925 (CPU 5, 2 MiB private L2) for
  `engram-reader`.
- `api_server_cpus`: dedicated Cluster-0 Cortex-X925 cores (CPUs 6..9 on Rank 0;
  parked in C-state on headless worker nodes) for `APIServer` and renderer workers,
  completely outside Cluster 1's 16 MiB L3.
- `nccl_proxy_cpus`: Cluster-0 Cortex-A725 efficiency cores (CPUs 0..4 from
  `NCCL_PROXY_CPUSET`) preserved exclusively on efficiency cores for `NCCL Service`
  and `NCCL Progress` threads.
- `worker_aux_cpus`: Cluster-0 Cortex-A725 efficiency cores (CPUs 0..4, or dedicated
  Cluster-0 X925 CPU 6 when no efficiency cores are in `--cpuset-cpus`) for quiet
  control/poller threads (`gloo_tcp_loop`, `pt_nccl_watchdg`, `cuda-EvtHandlr`,
  `roce-lease-watcher`, and the PID-1 process supervisor).
- `compile_cpus`: all fast Cortex-X925 cores excluding active RDMA proxy and
  `EngineCore` cores, used during startup model loading and TileLang compilation
  before locking `VLLM::Worker_TP*` to `worker_main_cpus`.
"""

from __future__ import annotations

import contextlib
import os
import threading
from collections.abc import Iterable, Set
from dataclasses import dataclass
from pathlib import Path

from vllm.logger import init_logger

logger = init_logger(__name__)

ENV_ROCE_CPU_AFFINITY = "VLLM_ROCE_CPU_AFFINITY"
ENV_ROCE_AUX_EFFICIENCY = "VLLM_ROCE_AUX_EFFICIENCY_CORES"
ENV_CONTAINER_CPUSET = "VLLM_CONTAINER_CPUSET"
ENV_SPARKNET_PROXY_CPU = "SPARKNET_ROCE_PROXY_CPU"
ENV_SPARKNET_PP_PROXY_CPU = "SPARKNET_ROCE_PP_PROXY_CPU"
ENV_SPARKNET_MESH_WORKER_CPU = "SPARKNET_ROCE_MESH_WORKER_CPU"
ENV_SPARKNET_MESH_RELAY_CPU = "SPARKNET_ROCE_MESH_RELAY_CPU"
ENV_PP_SPARKNET_P2P = "VLLM_PP_SPARKNET_P2P"
ENV_ENGRAM_CPU_AFFINITY = "SPARK_DS41F_ENGRAM_CPU_AFFINITY"
_SYMBOLIC_PROXY_VALUES = {"", "big", "fast", "auto", "dedicated"}
_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off", "none"}
_NCCL_THREAD_PREFIXES = ("NCCL Progress", "NCCL Service")
# Linux truncates `/proc/<pid>/task/<tid>/comm` to TASK_COMM_LEN - 1 (15 bytes),
# so `"WorkerAsyncOutputCopy"` appears as `"WorkerAsyncOutp"` and
# `"ds41-expert-disk-writer"` appears as `"ds41-expert-dis"`.
_IPC_THREAD_PREFIXES = ("WorkerAsyncOut", "ZMQbg/IO")
_EXPERT_WRITER_PREFIX = "ds41-expert-dis"
_AUTO_OMP_NUM_THREADS: str | None = None


@dataclass(frozen=True)
class CpuAffinityPlan:
    allowed_cpus: tuple[int, ...]
    fast_cpus: tuple[int, ...]
    efficiency_cpus: tuple[int, ...]
    proxy_cpus: tuple[int, ...]
    worker_main_cpus: tuple[int, ...]
    worker_aux_cpus: tuple[int, ...]
    engine_core_cpus: tuple[int, ...]
    api_server_cpus: tuple[int, ...]
    aux_efficiency_cpus: tuple[int, ...] = ()
    cluster0_fast_cpus: tuple[int, ...] = ()
    pp_proxy_cpus: tuple[int, ...] = ()
    nccl_proxy_cpus: tuple[int, ...] = ()
    engram_cpus: tuple[int, ...] = ()
    compile_cpus: tuple[int, ...] = ()
    ipc_cpus: tuple[int, ...] = ()
    mesh_worker_cpus: tuple[int, ...] = ()
    mesh_relay_cpus: tuple[int, ...] = ()


def parse_cpu_list(spec: str) -> list[int]:
    """Parse a Linux CPU list string such as `'5-9,15-19'` into sorted unique ints."""
    cpus: set[int] = set()
    for raw_part in spec.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, stop_s = part.split("-", 1)
            start, stop = int(start_s), int(stop_s)
            if start < 0 or stop < start:
                raise ValueError(f"invalid CPU range {part!r} in {spec!r}")
            cpus.update(range(start, stop + 1))
        else:
            cpu = int(part)
            if cpu < 0:
                raise ValueError(f"invalid CPU number {part!r} in {spec!r}")
            cpus.add(cpu)
    return sorted(cpus)


def format_cpu_list(cpus: Iterable[int]) -> str:
    """Format a set/sequence of CPU IDs into compact range notation (`'5-9,15-19'`)."""
    ordered = sorted(set(int(c) for c in cpus))
    if not ordered:
        return ""
    ranges: list[str] = []
    start = prev = ordered[0]
    for cpu in ordered[1:]:
        if cpu == prev + 1:
            prev = cpu
            continue
        ranges.append(f"{start}-{prev}" if start != prev else f"{start}")
        start = prev = cpu
    ranges.append(f"{start}-{prev}" if start != prev else f"{start}")
    return ",".join(ranges)


def _parse_cache_kib(raw: str) -> int:
    text = raw.strip().upper()
    if not text:
        return 0
    if text.endswith("K"):
        return int(text[:-1])
    if text.endswith("M"):
        return int(text[:-1]) * 1024
    if text.endswith("G"):
        return int(text[:-1]) * 1024 * 1024
    return max(1, int(text) // 1024)


def _read_int(path: Path) -> int:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return -1


def _cpu_capacity_map(root: Path) -> dict[int, int]:
    if not root.is_dir():
        return {}
    out: dict[int, int] = {}
    for entry in root.iterdir():
        name = entry.name
        if name.startswith("cpu") and name[3:].isdigit():
            cpu = int(name[3:])
            cap = _read_int(entry / "cpu_capacity")
            if cap > 0:
                out[cpu] = cap
    return out


def _cpu_metric_map(root: Path) -> dict[int, int]:
    """Return a host-wide performance metric per CPU from sysfs.

    Prefers `cpufreq/cpuinfo_max_freq` (kHz), then `cpu_capacity`, then
    `cache/index2/size` (KiB).
    """
    if not root.is_dir():
        return {}
    cpus: list[int] = []
    for entry in root.iterdir():
        name = entry.name
        if name.startswith("cpu") and name[3:].isdigit():
            cpus.append(int(name[3:]))
    cpus.sort()
    if not cpus:
        return {}

    freqs = {
        cpu: _read_int(root / f"cpu{cpu}" / "cpufreq" / "cpuinfo_max_freq")
        for cpu in cpus
    }
    if any(v > 0 for v in freqs.values()):
        return {cpu: val for cpu, val in freqs.items() if val > 0}

    caps = {cpu: _read_int(root / f"cpu{cpu}" / "cpu_capacity") for cpu in cpus}
    if any(v > 0 for v in caps.values()):
        return {cpu: val for cpu, val in caps.items() if val > 0}

    l2s: dict[int, int] = {}
    for cpu in cpus:
        size_path = root / f"cpu{cpu}" / "cache" / "index2" / "size"
        try:
            kib = _parse_cache_kib(size_path.read_text(encoding="utf-8"))
        except OSError:
            continue
        if kib > 0:
            l2s[cpu] = kib
    return l2s


def get_container_cpuset(*, record_env: bool = True) -> set[int]:
    """Return the container/process initial allowed CPU set before role narrowing."""
    env_spec = os.environ.get(ENV_CONTAINER_CPUSET, "").strip()
    if env_spec:
        with contextlib.suppress(ValueError):
            parsed = parse_cpu_list(env_spec)
            if parsed:
                return set(parsed)
    allowed: set[int] = set()
    if hasattr(os, "sched_getaffinity"):
        with contextlib.suppress(OSError):
            allowed = set(os.sched_getaffinity(0))
    if not allowed:
        count = os.cpu_count() or 1
        allowed = set(range(count))
    if record_env and ENV_CONTAINER_CPUSET not in os.environ:
        os.environ[ENV_CONTAINER_CPUSET] = format_cpu_list(allowed)
    return allowed


def _cpu_l3_topology(root: Path) -> tuple[dict[int, int], dict[int, frozenset[int]]]:
    """Return `(l3_size_kib_by_cpu, l3_shared_siblings_by_cpu)` from sysfs `cache/index3`."""
    if not root.is_dir():
        return {}, {}
    l3_kib: dict[int, int] = {}
    l3_group: dict[int, frozenset[int]] = {}
    for entry in root.iterdir():
        name = entry.name
        if not (name.startswith("cpu") and name[3:].isdigit()):
            continue
        cpu = int(name[3:])
        idx3 = root / name / "cache" / "index3"
        with contextlib.suppress(OSError, ValueError):
            kib = _parse_cache_kib((idx3 / "size").read_text(encoding="utf-8"))
            if kib > 0:
                l3_kib[cpu] = kib
        with contextlib.suppress(OSError, ValueError):
            grp = frozenset(
                parse_cpu_list((idx3 / "shared_cpu_list").read_text(encoding="utf-8"))
            )
            if grp:
                l3_group[cpu] = grp
    return l3_kib, l3_group


def discover_cpu_topology(
    sysfs_root: str | os.PathLike[str] = "/sys/devices/system/cpu",
    allowed: Set[int] | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Classify allowed CPUs into `(fast_cpus, efficiency_cpus)`.

    The threshold is computed across all online CPUs in `sysfs_root` first so that
    containers started with `--cpuset-cpus=5-9,15-19` on GB10 still recognize all
    10 Cortex-X925 cores as fast performance cores.
    """
    root = Path(sysfs_root)
    allowed_set = (
        set(int(c) for c in allowed)
        if allowed is not None
        else get_container_cpuset()
    )
    metrics = _cpu_metric_map(root)
    if not metrics:
        ordered = tuple(sorted(allowed_set))
        return ordered, ()

    best = max(metrics.values())
    worst = min(metrics.values())
    threshold = (best + worst) // 2

    candidates = sorted(allowed_set) if allowed_set else sorted(metrics)
    fast: list[int] = []
    efficiency: list[int] = []
    for cpu in candidates:
        score = metrics.get(cpu)
        if score is None:
            continue
        if best == worst or score > threshold:
            fast.append(cpu)
        else:
            efficiency.append(cpu)

    if not fast and efficiency:
        return tuple(efficiency), ()
    if not fast and not efficiency:
        ordered = tuple(sorted(allowed_set))
        return ordered, ()
    l3_kib, _ = _cpu_l3_topology(root)
    caps = _cpu_capacity_map(root)
    if l3_kib or caps:
        # Order fast cores ascending by (L3 cache size, perf metric, cpu_capacity, CPU ID)
        # so the highest-ranked cores (selected for proxy, worker_main, engine_core, pp_proxy)
        # reside in the largest L3 cache cluster (16 MiB Cluster 1 on GB10), with the
        # highest-binned prime core (CPU 19, cap=1024) at `fast[-1]`.
        fast.sort(
            key=lambda c: (l3_kib.get(c, 0), metrics.get(c, 0), caps.get(c, 0), c)
        )
    return tuple(fast), tuple(efficiency)


def configure_from_vllm_config(vllm_config: object = None) -> None:
    """Propagate ``roce_aux_efficiency_cores`` and ``pipeline_parallel.sparknet_p2p``
    from ``vllm_config.additional_config`` before worker CPU affinity and P2P init."""
    from spark_ds41.cluster_features import (
        get_pp_sparknet_p2p,
        get_roce_aux_efficiency_cores,
    )

    aux = get_roce_aux_efficiency_cores(vllm_config)
    if aux is not None:
        os.environ[ENV_ROCE_AUX_EFFICIENCY] = "1" if aux else "0"
    pp_p2p = get_pp_sparknet_p2p(vllm_config)
    if pp_p2p is not None:
        os.environ[ENV_PP_SPARKNET_P2P] = "1" if pp_p2p else "0"


def _is_aux_efficiency_enabled(vllm_config: object = None) -> bool:
    """Default ``roce_aux_efficiency_cores`` to enabled unless explicitly set falsy."""
    if vllm_config is not None:
        from spark_ds41.cluster_features import get_roce_aux_efficiency_cores

        explicit = get_roce_aux_efficiency_cores(vllm_config)
        if explicit is not None:
            return explicit
    raw = os.environ.get(ENV_ROCE_AUX_EFFICIENCY, "").strip().lower()
    if not raw:
        return True
    return raw not in _FALSY


def _is_pp_p2p_enabled(pp_proxy_spec: str, vllm_config: object = None) -> bool:
    if pp_proxy_spec and pp_proxy_spec.lower() != "none":
        return True
    if vllm_config is not None:
        from spark_ds41.cluster_features import get_pp_sparknet_p2p

        explicit = get_pp_sparknet_p2p(vllm_config)
        if explicit is not None:
            return explicit
    return os.environ.get(ENV_PP_SPARKNET_P2P, "").strip().lower() in _TRUTHY


def _configure_omp_environment(
    num_threads: int | None = None,
    *,
    force_threads: bool = False,
) -> None:
    """Default ``OMP_WAIT_POLICY=PASSIVE`` and right-size ``OMP_NUM_THREADS`` so
    non-PyTorch OpenMP pools never inherit 8 busy-spinning threads on narrowed roles."""
    global _AUTO_OMP_NUM_THREADS
    if not os.environ.get("OMP_WAIT_POLICY", "").strip():
        os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
    if num_threads is None or num_threads < 1:
        return
    desired = str(int(num_threads))
    current = os.environ.get("OMP_NUM_THREADS", "").strip()
    if force_threads or not current or current == _AUTO_OMP_NUM_THREADS:
        os.environ["OMP_NUM_THREADS"] = desired
        _AUTO_OMP_NUM_THREADS = desired
        return
    try:
        cur_val = int(current)
    except ValueError:
        os.environ["OMP_NUM_THREADS"] = desired
        _AUTO_OMP_NUM_THREADS = desired
        return
    if cur_val < 1 or cur_val > num_threads:
        os.environ["OMP_NUM_THREADS"] = desired
        _AUTO_OMP_NUM_THREADS = desired


def _set_torch_threads(num_threads: int) -> None:
    if num_threads < 1:
        return
    with contextlib.suppress(Exception):
        import sys

        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and hasattr(torch_mod, "set_num_threads"):
            torch_mod.set_num_threads(int(num_threads))


def partition_cpu_affinity(
    allowed: Set[int] | None = None,
    sysfs_root: str | os.PathLike[str] = "/sys/devices/system/cpu",
    proxy_cpu_spec: str | None = None,
    pp_proxy_cpu_spec: str | None = None,
    vllm_config: object = None,
) -> CpuAffinityPlan:
    """Compute a deterministic, non-overlapping CPU core partition across roles."""
    allowed_set = (
        set(int(c) for c in allowed)
        if allowed is not None
        else get_container_cpuset()
    )
    fast_cpus, efficiency_cpus = discover_cpu_topology(
        sysfs_root=sysfs_root, allowed=allowed_set
    )
    ordered_allowed = tuple(sorted(allowed_set)) if allowed_set else fast_cpus
    if not fast_cpus:
        fast_cpus = ordered_allowed

    if proxy_cpu_spec is None:
        raw_proxy = os.environ.get(ENV_SPARKNET_PROXY_CPU)
        proxy_spec_explicit = raw_proxy is not None
        proxy_spec = (raw_proxy or "").strip()
    else:
        proxy_spec_explicit = True
        proxy_spec = proxy_cpu_spec.strip()

    if pp_proxy_cpu_spec is None:
        pp_spec = os.environ.get(ENV_SPARKNET_PP_PROXY_CPU, "").strip()
    else:
        pp_spec = pp_proxy_cpu_spec.strip()
    pp_enabled = _is_pp_p2p_enabled(pp_spec, vllm_config=vllm_config)

    # Single-node local mode (`tp1`: `NCCL_IB_DISABLE=1` and `SPARKNET_ROCE_PROXY_CPU`
    # stripped, or explicit `SPARKNET_ROCE_PROXY_CPU=none`): no RoCE proxy exists,
    # so do not waste prime CPU 19 on an empty `proxy_cpus` slot.
    ib_disabled = os.environ.get("NCCL_IB_DISABLE", "").strip() == "1"
    no_tp_proxy = proxy_spec.lower() == "none" or (
        not proxy_spec_explicit and ib_disabled and not pp_enabled
    )

    if no_tp_proxy:
        proxy_cpus: tuple[int, ...] = ()
        remaining_fast = fast_cpus
    else:
        explicit_proxy: list[int] = []
        if proxy_spec and proxy_spec.lower() not in _SYMBOLIC_PROXY_VALUES:
            with contextlib.suppress(ValueError):
                parsed = [
                    c
                    for c in parse_cpu_list(proxy_spec)
                    if c in fast_cpus or c in ordered_allowed
                ]
                if parsed:
                    explicit_proxy = [parsed[-1]]
        if explicit_proxy:
            proxy_cpus = (explicit_proxy[0],)
            remaining_fast = (
                tuple(c for c in fast_cpus if c != proxy_cpus[0]) or fast_cpus
            )
        else:
            proxy_cpus = (fast_cpus[-1],)
            remaining_fast = fast_cpus[:-1] if len(fast_cpus) > 1 else fast_cpus

    _, l3_groups = _cpu_l3_topology(Path(sysfs_root))
    hot_l3_anchors = (
        *proxy_cpus,
        *(remaining_fast[-2:] if len(remaining_fast) >= 2 else remaining_fast),
    )
    hot_l3_siblings: set[int] = set()
    for c in hot_l3_anchors:
        hot_l3_siblings.update(l3_groups.get(c, ()))

    nccl_proxy_set: set[int] = set()
    nccl_proxy_spec = os.environ.get("NCCL_PROXY_CPUSET", "").strip()
    if nccl_proxy_spec:
        with contextlib.suppress(ValueError):
            nccl_proxy_set.update(parse_cpu_list(nccl_proxy_spec))
    nccl_proxy_cpus = tuple(
        sorted(nccl_proxy_set & set(ordered_allowed))
        if ordered_allowed
        else sorted(nccl_proxy_set)
    )

    non_nccl_eff = tuple(c for c in efficiency_cpus if c not in nccl_proxy_set)
    isolated_non_nccl = tuple(c for c in non_nccl_eff if c not in hot_l3_siblings)
    isolated_all_eff = tuple(c for c in efficiency_cpus if c not in hot_l3_siblings)
    bg_eff_cpus = isolated_non_nccl if isolated_non_nccl else non_nccl_eff
    aux_eff_cpus = (
        isolated_non_nccl
        or isolated_all_eff
        or non_nccl_eff
        or efficiency_cpus
    )

    use_eff_aux = _is_aux_efficiency_enabled(vllm_config=vllm_config)
    cluster0_fast_cpus: tuple[int, ...] = ()
    pp_proxy_cpus: tuple[int, ...] = ()
    mesh_worker_cpus: tuple[int, ...] = ()
    mesh_relay_cpus: tuple[int, ...] = ()
    engram_cpus: tuple[int, ...] = ()
    ipc_cpus: tuple[int, ...] = ()

    n_rem = len(remaining_fast)
    if n_rem >= 5:
        worker_main_cpus = (remaining_fast[-1],)
        engine_core_cpus = (remaining_fast[-2],)
        pool_below_ec = remaining_fast[:-2]

        # Optional dedicated Cluster-1 X925 core for PP=2 `sparknet-p2p` (CPU 16 on GB10).
        if pp_enabled and len(pool_below_ec) >= 2:
            explicit_pp: list[int] = []
            if pp_spec and pp_spec.lower() not in _SYMBOLIC_PROXY_VALUES and pp_spec.lower() != "none":
                with contextlib.suppress(ValueError):
                    parsed_pp = [
                        c
                        for c in parse_cpu_list(pp_spec)
                        if c in pool_below_ec or c in ordered_allowed
                    ]
                    if parsed_pp:
                        explicit_pp = [parsed_pp[-1]]
            if explicit_pp:
                pp_proxy_cpus = (explicit_pp[0],)
                pool_below_ec = tuple(c for c in pool_below_ec if c != explicit_pp[0])
            else:
                pp_proxy_cpus = (pool_below_ec[-1],)
                pool_below_ec = pool_below_ec[:-1]

        # Separate remaining Cluster-1 fast cores (e.g. 15..16) from Cluster-0 fast
        # cores (5..9) using L3 sibling topology when available, or a balanced half
        # split of `fast_cpus` when sysfs lacks L3 `index3`.
        if hot_l3_siblings:
            cluster1_extra = tuple(c for c in pool_below_ec if c in hot_l3_siblings)
            cluster0_cand = tuple(c for c in pool_below_ec if c not in hot_l3_siblings)
        elif len(fast_cpus) >= 8:
            lower_half = set(fast_cpus[: len(fast_cpus) // 2])
            cluster1_extra = tuple(c for c in pool_below_ec if c not in lower_half)
            cluster0_cand = tuple(c for c in pool_below_ec if c in lower_half)
        else:
            api_fast_count = 2 if len(pool_below_ec) >= 4 else 1
            cluster1_extra = pool_below_ec[-api_fast_count:]
            cluster0_cand = pool_below_ec[:-api_fast_count]

        if cluster0_cand:
            cluster0_fast_cpus = cluster0_cand
        else:
            cluster0_fast_cpus = pool_below_ec

        # Dedicated Cluster-1 X925 core for DirectMesh async collective worker
        # (`sparknet-mesh`, CPU 16 on GB10 when PP=2 is off) and relay thread
        # (`sparknet-relay`, CPU 15 on GB10; parked at 0% CPU during decode).
        if len(cluster1_extra) >= 2:
            mesh_worker_cpus = (cluster1_extra[-1],)
            mesh_relay_cpus = (cluster1_extra[0],)
        elif len(cluster1_extra) == 1:
            mesh_worker_cpus = (cluster1_extra[0],)
            mesh_relay_cpus = (
                (cluster0_fast_cpus[-1],) if cluster0_fast_cpus else cluster1_extra
            )
        elif cluster0_fast_cpus:
            mesh_worker_cpus = (cluster0_fast_cpus[-1],)
            mesh_relay_cpus = (
                (cluster0_fast_cpus[-2],)
                if len(cluster0_fast_cpus) >= 2
                else mesh_worker_cpus
            )

        if use_eff_aux and aux_eff_cpus:
            # Multi-node GB10 (`--cpuset-cpus=0-9,15-19` or `0-19`):
            # - ipc_cpus -> dedicated Cluster-1 X925 (15,), sharing the 16 MiB L3
            #   with Worker_TP* (18) and EngineCore (17) for WorkerAsyncOutp & ZMQbg/IO
            # - worker_aux_cpus -> Cluster-0 A725 efficiency cores (0..4)
            # - engram_cpus -> disjoint Cluster-0 X925 P-cores (5..6) for Disk
            #   Engram io_uring lanes (completely outside Cluster 1's L3!)
            # - api_server_cpus -> disjoint Cluster-0 X925 P-cores (7..9) for
            #   API server & renderer workers, avoiding c=32 TTFT jitter when
            #   Disk Engram is active.
            worker_aux_cpus = tuple(aux_eff_cpus)
            if len(cluster0_fast_cpus) >= 5:
                engram_cpus = cluster0_fast_cpus[:2]
                api_server_cpus = cluster0_fast_cpus[2:]
                if cluster1_extra:
                    ipc_cpus = (cluster1_extra[0],)
            elif len(cluster0_fast_cpus) >= 2:
                engram_cpus = cluster0_fast_cpus[:1]
                api_server_cpus = cluster0_fast_cpus[1:]
                if cluster1_extra:
                    ipc_cpus = (cluster1_extra[0],)
            else:
                engram_cpus = cluster0_fast_cpus[:1]
                api_server_cpus = cluster1_extra or cluster0_fast_cpus
        elif use_eff_aux and not aux_eff_cpus and len(cluster0_fast_cpus) >= 3:
            # Fast-only container (`tp1` or `--cpuset-cpus=5-9,15-19`):
            # Keep Cluster 1's 16 MiB L3 isolated for serving (`worker_main`,
            # `engine_core`, `proxy`, and `ipc_cpus` on spare Cluster-1 core 15) and
            # partition Cluster-0 X925 (5..9) into disjoint roles:
            # - engram_cpus = (5, 7) (or (5,) if < 5 Cluster-0 P-cores)
            # - worker_aux_cpus = (6,)
            # - api_server_cpus = (8, 9) (or (7, ...) if < 5 Cluster-0 P-cores)
            worker_aux_cpus = (cluster0_fast_cpus[1],)
            if len(cluster0_fast_cpus) >= 5:
                engram_cpus = (cluster0_fast_cpus[0], cluster0_fast_cpus[2])
                api_server_cpus = cluster0_fast_cpus[3:]
            else:
                engram_cpus = (cluster0_fast_cpus[0],)
                api_server_cpus = cluster0_fast_cpus[2:]
            if cluster1_extra:
                ipc_cpus = (cluster1_extra[0],)
        else:
            # Explicit `VLLM_ROCE_AUX_EFFICIENCY_CORES=0` legacy layout:
            worker_aux_cpus = cluster0_fast_cpus
            engram_cpus = cluster0_fast_cpus[:1] if cluster0_fast_cpus else worker_aux_cpus[:1]
            api_fast = cluster1_extra or cluster0_fast_cpus[-1:]
            api_server_cpus = tuple(sorted(set(bg_eff_cpus) | set(api_fast)))
    elif n_rem == 4:
        worker_main_cpus = (remaining_fast[-1],)
        engine_core_cpus = (remaining_fast[-2],)
        worker_aux_cpus = tuple(aux_eff_cpus) if (use_eff_aux and aux_eff_cpus) else (remaining_fast[0],)
        engram_cpus = (remaining_fast[0],)
        api_server_cpus = (
            (remaining_fast[1], remaining_fast[2])
            if (use_eff_aux and aux_eff_cpus)
            else tuple(sorted(set(bg_eff_cpus) | {remaining_fast[-3]}))
        )
    elif n_rem == 3:
        worker_main_cpus = (remaining_fast[-1],)
        engine_core_cpus = (remaining_fast[-2],)
        worker_aux_cpus = tuple(aux_eff_cpus) if (use_eff_aux and aux_eff_cpus) else (remaining_fast[0],)
        engram_cpus = (remaining_fast[0],)
        api_server_cpus = (
            tuple(bg_eff_cpus)
            if bg_eff_cpus
            else ((remaining_fast[0],) if (use_eff_aux and aux_eff_cpus) else (remaining_fast[-2],))
        )
    elif n_rem == 2:
        worker_main_cpus = (remaining_fast[-1],)
        worker_aux_cpus = tuple(aux_eff_cpus) if (use_eff_aux and aux_eff_cpus) else (remaining_fast[0],)
        engram_cpus = (remaining_fast[0],)
        engine_core_cpus = tuple(bg_eff_cpus) if bg_eff_cpus else (remaining_fast[0],)
        api_server_cpus = tuple(bg_eff_cpus) if bg_eff_cpus else (remaining_fast[0],)
    else:
        worker_main_cpus = remaining_fast
        worker_aux_cpus = tuple(aux_eff_cpus) if (use_eff_aux and aux_eff_cpus) else remaining_fast
        engram_cpus = remaining_fast[:1]
        engine_core_cpus = tuple(bg_eff_cpus) if bg_eff_cpus else remaining_fast
        api_server_cpus = tuple(bg_eff_cpus) if bg_eff_cpus else remaining_fast

    reserved_rt = set(proxy_cpus) | set(pp_proxy_cpus) | set(engine_core_cpus)
    compile_fast = tuple(c for c in fast_cpus if c not in reserved_rt)
    compile_cpus = compile_fast or worker_main_cpus or fast_cpus

    return CpuAffinityPlan(
        allowed_cpus=ordered_allowed,
        fast_cpus=fast_cpus,
        efficiency_cpus=efficiency_cpus,
        proxy_cpus=proxy_cpus,
        worker_main_cpus=worker_main_cpus,
        worker_aux_cpus=worker_aux_cpus,
        engine_core_cpus=engine_core_cpus,
        api_server_cpus=api_server_cpus,
        aux_efficiency_cpus=tuple(aux_eff_cpus),
        cluster0_fast_cpus=tuple(cluster0_fast_cpus),
        pp_proxy_cpus=pp_proxy_cpus,
        nccl_proxy_cpus=nccl_proxy_cpus,
        engram_cpus=engram_cpus,
        compile_cpus=compile_cpus,
        ipc_cpus=ipc_cpus,
        mesh_worker_cpus=mesh_worker_cpus,
        mesh_relay_cpus=mesh_relay_cpus,
    )


def is_affinity_enabled() -> bool:
    return os.environ.get(ENV_ROCE_CPU_AFFINITY, "1").strip().lower() not in _FALSY


def configure_worker_cpu_affinity(
    local_rank: int = 0,
    sysfs_root: str | os.PathLike[str] = "/sys/devices/system/cpu",
    vllm_config: object = None,
) -> CpuAffinityPlan | None:
    """Prepare worker CPU environment variables and temporary background-thread
    affinity mask right before distributed/communicator initialization."""
    del local_rank
    if vllm_config is not None:
        configure_from_vllm_config(vllm_config)
    if not is_affinity_enabled() or not hasattr(os, "sched_setaffinity"):
        return None
    get_container_cpuset(record_env=True)
    _configure_omp_environment()
    plan = partition_cpu_affinity(sysfs_root=sysfs_root, vllm_config=vllm_config)
    if not plan.fast_cpus:
        return None

    raw_proxy = os.environ.get(ENV_SPARKNET_PROXY_CPU, "").strip()
    if raw_proxy.lower() in _SYMBOLIC_PROXY_VALUES and plan.proxy_cpus:
        os.environ[ENV_SPARKNET_PROXY_CPU] = format_cpu_list(plan.proxy_cpus)

    raw_pp_proxy = os.environ.get(ENV_SPARKNET_PP_PROXY_CPU, "").strip()
    if raw_pp_proxy.lower() in _SYMBOLIC_PROXY_VALUES and plan.pp_proxy_cpus:
        os.environ[ENV_SPARKNET_PP_PROXY_CPU] = format_cpu_list(plan.pp_proxy_cpus)

    raw_mesh_worker = os.environ.get(ENV_SPARKNET_MESH_WORKER_CPU, "").strip()
    if raw_mesh_worker.lower() in _SYMBOLIC_PROXY_VALUES and plan.mesh_worker_cpus:
        os.environ[ENV_SPARKNET_MESH_WORKER_CPU] = format_cpu_list(
            plan.mesh_worker_cpus
        )

    raw_mesh_relay = os.environ.get(ENV_SPARKNET_MESH_RELAY_CPU, "").strip()
    if raw_mesh_relay.lower() in _SYMBOLIC_PROXY_VALUES and plan.mesh_relay_cpus:
        os.environ[ENV_SPARKNET_MESH_RELAY_CPU] = format_cpu_list(plan.mesh_relay_cpus)

    engram_target = plan.engram_cpus or plan.cluster0_fast_cpus or plan.worker_aux_cpus
    if ENV_ENGRAM_CPU_AFFINITY not in os.environ and engram_target:
        os.environ[ENV_ENGRAM_CPU_AFFINITY] = format_cpu_list(engram_target)

    # Set the worker process mask while distributed groups (`gloo_tcp_loop`,
    # `pt_nccl_watchdg`, `pt_tcpstore_uv`, `cuda-EvtHandlr`) spawn so they inherit
    # `worker_aux_cpus` (efficiency cores 0..4 on GB10) instead of waking P-cores.
    # `promote_worker_main_for_startup` immediately widens `main_tid` back onto
    # `compile_cpus` before model construction, weight loading, and kernel compilation.
    if plan.worker_aux_cpus:
        with contextlib.suppress(OSError):
            os.sched_setaffinity(0, set(plan.worker_aux_cpus))
    return plan


def promote_worker_main_for_startup(
    plan: CpuAffinityPlan | None = None,
    *,
    sysfs_root: str | os.PathLike[str] = "/sys/devices/system/cpu",
    main_tid: int | None = None,
) -> tuple[int, ...]:
    """Place the worker main thread onto fast Cortex-X925 `compile_cpus` after
    distributed init so model construction, 100+ GB weight loading, and TileLang
    kernel preparation run on P-cores rather than efficiency cores or a single core."""
    if not is_affinity_enabled() or not hasattr(os, "sched_setaffinity"):
        return ()
    if plan is None:
        plan = partition_cpu_affinity(sysfs_root=sysfs_root)
    target = plan.compile_cpus or plan.fast_cpus
    if not target:
        return ()
    if main_tid is None:
        main_tid = threading.main_thread().native_id or 0
    with contextlib.suppress(OSError):
        os.sched_setaffinity(main_tid, set(target))
    startup_threads = min(8, len(target))
    _configure_omp_environment(startup_threads)
    _set_torch_threads(startup_threads)
    return target


def widen_compile_process_affinity(
    *,
    sysfs_root: str | os.PathLike[str] = "/sys/devices/system/cpu",
) -> tuple[int, ...]:
    """Ensure a spawned TileLang / C++ compiler worker process can schedule across
    all non-proxy fast `compile_cpus` even if spawned from a narrowed parent thread."""
    if not is_affinity_enabled() or not hasattr(os, "sched_setaffinity"):
        return ()
    plan = partition_cpu_affinity(sysfs_root=sysfs_root)
    target = plan.compile_cpus or plan.fast_cpus
    if target:
        _configure_omp_environment(min(8, len(target)))
        with contextlib.suppress(OSError):
            os.sched_setaffinity(0, set(target))
    else:
        _configure_omp_environment()
    return target


def pin_current_thread_for_worker_helper(
    comm: str = "",
    *,
    sysfs_root: str | os.PathLike[str] = "/sys/devices/system/cpu",
) -> tuple[int, ...]:
    """Pin a lazily spawned worker background thread (e.g. `roce-lease-watcher`,
    `ds41-expert-disk-writer`, `engram-timeline`) off `worker_main_cpus`."""
    if not is_affinity_enabled() or not hasattr(os, "sched_setaffinity"):
        return ()
    plan = partition_cpu_affinity(sysfs_root=sysfs_root)
    if comm.startswith(_EXPERT_WRITER_PREFIX) and len(plan.cluster0_fast_cpus) >= 2:
        target = (plan.cluster0_fast_cpus[1],)
    else:
        target = plan.worker_aux_cpus
    if target:
        tid = threading.get_native_id() if hasattr(threading, "get_native_id") else 0
        with contextlib.suppress(OSError):
            os.sched_setaffinity(tid, set(target))
    return target


def apply_worker_thread_affinity(
    plan: CpuAffinityPlan | None = None,
    *,
    sysfs_root: str | os.PathLike[str] = "/sys/devices/system/cpu",
    task_root: str | os.PathLike[str] = "/proc/self/task",
    main_tid: int | None = None,
    startup_phase: bool = False,
) -> dict[str, tuple[int, ...]]:
    """Pin the worker main thread, sparknet TP/PP proxies, NCCL proxy threads,
    `engram-reader`, and auxiliary worker threads to their disjoint core partitions.

    When `startup_phase=True` (right after `load_model` and before `_prepare_kernels`),
    background threads are placed immediately while `main_tid` stays on `compile_cpus`
    until kernel compilation completes.
    """
    if not is_affinity_enabled() or not hasattr(os, "sched_setaffinity"):
        return {}
    if plan is None:
        plan = partition_cpu_affinity(sysfs_root=sysfs_root)
    if not plan.fast_cpus:
        return {}
    _configure_omp_environment()

    if main_tid is None:
        main_tid = threading.main_thread().native_id or os.getpid()

    main_target = (
        (plan.compile_cpus or plan.worker_main_cpus)
        if startup_phase
        else plan.worker_main_cpus
    )
    engram_target = plan.engram_cpus or plan.cluster0_fast_cpus or plan.worker_aux_cpus
    aux_target = plan.worker_aux_cpus
    ipc_target = plan.ipc_cpus or aux_target
    nccl_target = plan.nccl_proxy_cpus or aux_target
    pp_proxy_target = plan.pp_proxy_cpus or plan.proxy_cpus or aux_target
    mesh_worker_target = plan.mesh_worker_cpus or plan.cluster0_fast_cpus[-1:] or aux_target
    mesh_relay_target = plan.mesh_relay_cpus or mesh_worker_target
    expert_writer_target = (
        (plan.cluster0_fast_cpus[1],)
        if len(plan.cluster0_fast_cpus) >= 2
        else aux_target
    )

    applied: dict[str, tuple[int, ...]] = {}
    task_dir = Path(task_root)
    if task_dir.is_dir():
        tasks: list[tuple[int, str]] = []
        for entry in sorted(task_dir.iterdir(), key=lambda p: p.name):
            if not entry.name.isdigit():
                continue
            tid = int(entry.name)
            comm = ""
            with contextlib.suppress(OSError):
                comm = (entry / "comm").read_text(encoding="utf-8").strip()
            tasks.append((tid, comm))

        for tid, comm in tasks:
            if comm == "sparknet-proxy":
                target = plan.proxy_cpus or main_target
                key = f"sparknet-proxy:{tid}"
            elif comm == "sparknet-p2p":
                target = pp_proxy_target
                key = f"sparknet-p2p:{tid}"
            elif comm == "sparknet-mesh":
                target = mesh_worker_target
                key = f"sparknet-mesh:{tid}"
            elif comm == "sparknet-relay":
                target = mesh_relay_target
                key = f"sparknet-relay:{tid}"
            elif tid == main_tid:
                target = main_target
                key = f"worker-main:{tid}"
            elif comm == "engram-reader":
                target = engram_target
                key = f"engram-reader:{tid}"
            elif comm.startswith(_NCCL_THREAD_PREFIXES):
                target = nccl_target
                key = f"{comm}:{tid}"
            elif comm.startswith(_IPC_THREAD_PREFIXES):
                target = ipc_target
                key = f"{comm}:{tid}"
            elif comm.startswith(_EXPERT_WRITER_PREFIX):
                target = expert_writer_target
                key = f"{comm}:{tid}"
            else:
                target = aux_target
                key = f"{comm or 'worker-aux'}:{tid}"
            if target:
                with contextlib.suppress(OSError):
                    os.sched_setaffinity(tid, set(target))
                    applied[key] = target
    else:
        if main_target:
            with contextlib.suppress(OSError):
                os.sched_setaffinity(0, set(main_target))
                applied[f"worker-main:{main_tid}"] = main_target

    if not startup_phase and main_target:
        # Match PyTorch's intraop thread count and OMP_NUM_THREADS to
        # `worker_main_cpus` (1 core) so single-core CPU tensor ops and
        # non-PyTorch OpenMP pools never fan out across 7 cross-cluster worker
        # threads parked on efficiency cores.
        _configure_omp_environment(len(main_target), force_threads=True)
        _set_torch_threads(len(main_target))
    return applied


def apply_role_cpu_affinity(
    role: str,
    *,
    sysfs_root: str | os.PathLike[str] = "/sys/devices/system/cpu",
    task_root: str | os.PathLike[str] = "/proc/self/task",
) -> tuple[int, ...]:
    """Pin an `engine_core`, `api_server`, or `supervisor` process (and its threads)
    to its disjoint CPU core set and right-size PyTorch's intraop thread count."""
    if not is_affinity_enabled() or not hasattr(os, "sched_setaffinity"):
        return ()
    get_container_cpuset(record_env=True)
    _configure_omp_environment()
    plan = partition_cpu_affinity(sysfs_root=sysfs_root)
    if role == "engine_core":
        target = plan.engine_core_cpus
        desired_torch_threads = max(1, len(target))
    elif role == "api_server":
        target = plan.api_server_cpus
        desired_torch_threads = max(1, min(4, len(target)))
    elif role == "supervisor":
        target = plan.worker_aux_cpus
        desired_torch_threads = 1
    else:
        raise ValueError(f"unknown CPU affinity role: {role!r}")
    if not target:
        return ()

    _configure_omp_environment(desired_torch_threads)
    _set_torch_threads(desired_torch_threads)
    target_set = set(target)
    ipc_set = set(plan.ipc_cpus) if (role == "engine_core" and plan.ipc_cpus) else None
    task_dir = Path(task_root)
    if task_dir.is_dir():
        for entry in task_dir.iterdir():
            if entry.name.isdigit():
                tid = int(entry.name)
                entry_target = target_set
                if ipc_set is not None:
                    comm = ""
                    with contextlib.suppress(OSError):
                        comm = (entry / "comm").read_text(encoding="utf-8").strip()
                    if comm.startswith(_IPC_THREAD_PREFIXES):
                        entry_target = ipc_set
                with contextlib.suppress(OSError):
                    os.sched_setaffinity(tid, entry_target)
    with contextlib.suppress(OSError):
        os.sched_setaffinity(0, target_set)
    logger.debug(
        "Pinned %s (pid=%d) to CPUs %s (proxy=%s, pp_proxy=%s, worker_main=%s, "
        "engram=%s, worker_aux=%s)",
        role,
        os.getpid(),
        format_cpu_list(target),
        format_cpu_list(plan.proxy_cpus),
        format_cpu_list(plan.pp_proxy_cpus),
        format_cpu_list(plan.worker_main_cpus),
        format_cpu_list(plan.engram_cpus),
        format_cpu_list(plan.worker_aux_cpus),
    )
    return target


__all__ = [
    "CpuAffinityPlan",
    "ENV_CONTAINER_CPUSET",
    "ENV_ENGRAM_CPU_AFFINITY",
    "ENV_PP_SPARKNET_P2P",
    "ENV_ROCE_AUX_EFFICIENCY",
    "ENV_ROCE_CPU_AFFINITY",
    "ENV_SPARKNET_PP_PROXY_CPU",
    "ENV_SPARKNET_PROXY_CPU",
    "apply_role_cpu_affinity",
    "apply_worker_thread_affinity",
    "configure_worker_cpu_affinity",
    "discover_cpu_topology",
    "format_cpu_list",
    "get_container_cpuset",
    "is_affinity_enabled",
    "parse_cpu_list",
    "partition_cpu_affinity",
    "pin_current_thread_for_worker_helper",
    "promote_worker_main_for_startup",
    "widen_compile_process_affinity",
]
