# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for GB10 heterogeneous CPU topology discovery and RoCE proxy / worker /
Rank-0 API server deterministic core affinity partitioning."""

from __future__ import annotations

from pathlib import Path

import pytest

from spark_ds41.engram_rows import host_hash
from spark_ds41.worker import cpu_affinity


def _populate_gb10_sysfs(
    root: Path,
    *,
    with_cpufreq: bool = True,
    with_capacity: bool = True,
    with_l2: bool = True,
) -> None:
    """Create a synthetic 20-core NVIDIA GB10 sysfs CPU hierarchy."""
    for cpu in range(20):
        is_x925 = (5 <= cpu <= 9) or (15 <= cpu <= 19)
        cpu_dir = root / f"cpu{cpu}"
        cpu_dir.mkdir(parents=True, exist_ok=True)
        if with_cpufreq:
            freq_dir = cpu_dir / "cpufreq"
            freq_dir.mkdir(exist_ok=True)
            (freq_dir / "cpuinfo_max_freq").write_text(
                "3900000\n" if is_x925 else "2808000\n",
                encoding="utf-8",
            )
        if with_capacity:
            (cpu_dir / "cpu_capacity").write_text(
                "1024\n" if is_x925 else "725\n",
                encoding="utf-8",
            )
        if with_l2:
            l2_dir = cpu_dir / "cache" / "index2"
            l2_dir.mkdir(parents=True, exist_ok=True)
            (l2_dir / "size").write_text(
                "2048K\n" if is_x925 else "512K\n",
                encoding="utf-8",
            )


def test_parse_and_format_cpu_list_round_trip():
    cpus = [5, 6, 7, 8, 9, 15, 16, 17, 18, 19]
    assert cpu_affinity.format_cpu_list(cpus) == "5-9,15-19"
    assert cpu_affinity.parse_cpu_list("5-9,15-19") == cpus
    assert cpu_affinity.parse_cpu_list("19") == [19]
    assert cpu_affinity.format_cpu_list([19]) == "19"
    with pytest.raises(ValueError):
        cpu_affinity.parse_cpu_list("9-5")


@pytest.mark.parametrize(
    "flags",
    [
        {"with_cpufreq": True, "with_capacity": True, "with_l2": True},
        {"with_cpufreq": False, "with_capacity": True, "with_l2": False},
        {"with_cpufreq": False, "with_capacity": False, "with_l2": True},
    ],
)
def test_discover_gb10_topology_across_metric_sources(tmp_path: Path, flags: dict):
    _populate_gb10_sysfs(tmp_path, **flags)
    fast, eff = cpu_affinity.discover_cpu_topology(
        sysfs_root=tmp_path, allowed=set(range(20))
    )
    assert fast == (5, 6, 7, 8, 9, 15, 16, 17, 18, 19)
    assert eff == (0, 1, 2, 3, 4, 10, 11, 12, 13, 14)

    # Even when the container cpuset only exposes the 10 Cortex-X925 cores,
    # host-wide threshold discovery still classifies all 10 as fast cores.
    fast_cpuset, eff_cpuset = cpu_affinity.discover_cpu_topology(
        sysfs_root=tmp_path, allowed={5, 6, 7, 8, 9, 15, 16, 17, 18, 19}
    )
    assert fast_cpuset == (5, 6, 7, 8, 9, 15, 16, 17, 18, 19)
    assert eff_cpuset == ()


def test_partition_gb10_cpuset_produces_strictly_disjoint_roles(tmp_path: Path):
    _populate_gb10_sysfs(tmp_path)

    # 1. Container cpuset = 5-9,15-19 (the promoted cluster.json cpuset)
    plan_10 = cpu_affinity.partition_cpu_affinity(
        allowed={5, 6, 7, 8, 9, 15, 16, 17, 18, 19},
        sysfs_root=tmp_path,
        proxy_cpu_spec="big",
    )
    assert plan_10.proxy_cpus == (19,)
    assert plan_10.worker_main_cpus == (18,)
    assert plan_10.engine_core_cpus == (17,)
    assert plan_10.api_server_cpus == (15, 16)
    assert plan_10.worker_aux_cpus == (5, 6, 7, 8, 9)

    roles_10 = [
        set(plan_10.proxy_cpus),
        set(plan_10.worker_main_cpus),
        set(plan_10.engine_core_cpus),
        set(plan_10.api_server_cpus),
        set(plan_10.worker_aux_cpus),
    ]
    for i, a in enumerate(roles_10):
        for j, b in enumerate(roles_10):
            if i != j:
                assert a.isdisjoint(b), f"role {i} ({a}) overlaps role {j} ({b})"

    # 2. Full 20-core host cpuset = 0-19 (API server also gets efficiency cores)
    plan_20 = cpu_affinity.partition_cpu_affinity(
        allowed=set(range(20)),
        sysfs_root=tmp_path,
        proxy_cpu_spec="big",
    )
    assert plan_20.proxy_cpus == (19,)
    assert plan_20.worker_main_cpus == (18,)
    assert plan_20.engine_core_cpus == (17,)
    assert plan_20.worker_aux_cpus == (5, 6, 7, 8, 9)
    assert plan_20.api_server_cpus == (0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 15, 16)
    assert set(plan_20.proxy_cpus).isdisjoint(plan_20.api_server_cpus)
    assert set(plan_20.worker_main_cpus).isdisjoint(plan_20.api_server_cpus)

    # 3. Container cpuset = 0-9,15-19 with NCCL_PROXY_CPUSET=0-4 reserves A725
    # cores 0-4 exclusively for NCCL proxy threads, keeping API server on X925.
    import os

    prev_nccl_cpuset = os.environ.get("NCCL_PROXY_CPUSET")
    os.environ["NCCL_PROXY_CPUSET"] = "0-4"
    try:
        plan_nccl = cpu_affinity.partition_cpu_affinity(
            allowed={0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 18, 19},
            sysfs_root=tmp_path,
            proxy_cpu_spec="big",
        )
    finally:
        if prev_nccl_cpuset is None:
            os.environ.pop("NCCL_PROXY_CPUSET", None)
        else:
            os.environ["NCCL_PROXY_CPUSET"] = prev_nccl_cpuset
    assert plan_nccl.proxy_cpus == (19,)
    assert plan_nccl.worker_main_cpus == (18,)
    assert plan_nccl.engine_core_cpus == (17,)
    assert plan_nccl.api_server_cpus == (15, 16)
    assert plan_nccl.worker_aux_cpus == (5, 6, 7, 8, 9)


def test_configure_and_apply_worker_and_role_thread_affinity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    sysfs = tmp_path / "sysfs"
    _populate_gb10_sysfs(sysfs)
    task_dir = tmp_path / "task"
    for tid, comm in [
        (100, "VLLM::Worker_TP"),
        (101, "gloo_tcp_loop"),
        (102, "pt_nccl_watchdg"),
        (103, "sparknet-proxy"),
        (104, "engram-reader"),
    ]:
        td = task_dir / str(tid)
        td.mkdir(parents=True)
        (td / "comm").write_text(f"{comm}\n", encoding="utf-8")

    calls: dict[int, set[int]] = {}
    monkeypatch.setattr(
        cpu_affinity.os,
        "sched_getaffinity",
        lambda pid: {5, 6, 7, 8, 9, 15, 16, 17, 18, 19},
        raising=False,
    )
    monkeypatch.setattr(
        cpu_affinity.os,
        "sched_setaffinity",
        lambda pid, cpus: calls.__setitem__(int(pid), set(cpus)),
        raising=False,
    )
    monkeypatch.delenv(cpu_affinity.ENV_CONTAINER_CPUSET, raising=False)
    monkeypatch.setenv(cpu_affinity.ENV_SPARKNET_PROXY_CPU, "big")
    monkeypatch.delenv(cpu_affinity.ENV_ENGRAM_CPU_AFFINITY, raising=False)

    plan = cpu_affinity.configure_worker_cpu_affinity(0, sysfs_root=sysfs)
    assert plan is not None
    assert cpu_affinity.os.environ[cpu_affinity.ENV_SPARKNET_PROXY_CPU] == "19"
    assert cpu_affinity.os.environ[cpu_affinity.ENV_ENGRAM_CPU_AFFINITY] == "5-9"
    assert calls[0] == {5, 6, 7, 8, 9}

    applied = cpu_affinity.apply_worker_thread_affinity(
        plan, sysfs_root=sysfs, task_root=task_dir, main_tid=100
    )
    assert calls[100] == {18}
    assert calls[103] == {19}
    assert calls[101] == {5, 6, 7, 8, 9}
    assert calls[102] == {5, 6, 7, 8, 9}
    assert calls[104] == {5, 6, 7, 8, 9}
    assert applied["worker-main:100"] == (18,)
    assert applied["sparknet-proxy:103"] == (19,)

    # EngineCore and APIServer roles use the saved container cpuset and pin to
    # disjoint cores (17 and 15-16).
    ec_cpus = cpu_affinity.apply_role_cpu_affinity(
        "engine_core", sysfs_root=sysfs, task_root=tmp_path / "no-task"
    )
    assert ec_cpus == (17,)
    assert calls[0] == {17}

    api_cpus = cpu_affinity.apply_role_cpu_affinity(
        "api_server", sysfs_root=sysfs, task_root=tmp_path / "no-task"
    )
    assert api_cpus == (15, 16)
    assert calls[0] == {15, 16}

    # HostEngramHash instantiated after worker main thread is pinned to {18}
    # keeps {18} instead of widening back to all 10 fast cores.
    monkeypatch.setattr(
        host_hash.os, "sched_getaffinity", lambda pid: {18}, raising=False
    )
    monkeypatch.setattr(
        host_hash.os,
        "sched_setaffinity",
        lambda pid, cpus: calls.__setitem__(int(pid), set(cpus)),
        raising=False,
    )
    pinned = host_hash.pin_to_max_l2_cpus(0, sysfs_root=sysfs)
    assert pinned == [18]
    assert calls[0] == {18}


def test_asymmetric_l3_clusters_select_largest_l3_and_isolate_sibling_efficiency_cores(
    tmp_path: Path,
):
    gb10 = tmp_path / "gb10"
    _populate_gb10_sysfs(gb10)
    for cpu in range(20):
        idx3 = gb10 / f"cpu{cpu}" / "cache" / "index3"
        idx3.mkdir(parents=True, exist_ok=True)
        (idx3 / "size").write_text("8192K\n" if cpu < 10 else "16384K\n", encoding="utf-8")
        (idx3 / "shared_cpu_list").write_text("0-9\n" if cpu < 10 else "10-19\n", encoding="utf-8")

    plan_gb10 = cpu_affinity.partition_cpu_affinity(
        allowed=set(range(20)), sysfs_root=gb10, proxy_cpu_spec="big"
    )
    assert plan_gb10.proxy_cpus == (19,)
    assert plan_gb10.worker_main_cpus == (18,)
    assert plan_gb10.engine_core_cpus == (17,)
    assert plan_gb10.api_server_cpus == (0, 1, 2, 3, 4, 15, 16)
    assert plan_gb10.worker_aux_cpus == (5, 6, 7, 8, 9)

    inv = tmp_path / "inverted"
    _populate_gb10_sysfs(inv)
    for cpu in range(20):
        idx3 = inv / f"cpu{cpu}" / "cache" / "index3"
        idx3.mkdir(parents=True, exist_ok=True)
        (idx3 / "size").write_text("16384K\n" if cpu < 10 else "8192K\n", encoding="utf-8")
        (idx3 / "shared_cpu_list").write_text("0-9\n" if cpu < 10 else "10-19\n", encoding="utf-8")

    plan_inv = cpu_affinity.partition_cpu_affinity(
        allowed=set(range(20)), sysfs_root=inv, proxy_cpu_spec="big"
    )
    assert plan_inv.proxy_cpus == (9,)
    assert plan_inv.worker_main_cpus == (8,)
    assert plan_inv.engine_core_cpus == (7,)
    assert plan_inv.worker_aux_cpus == (15, 16, 17, 18, 19)
    assert plan_inv.api_server_cpus == (5, 6, 10, 11, 12, 13, 14)


def test_aux_efficiency_cores_parks_x925_cluster0_with_nccl_proxy_cpuset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    gb10 = tmp_path / "gb10"
    _populate_gb10_sysfs(gb10)
    for cpu in range(20):
        idx3 = gb10 / f"cpu{cpu}" / "cache" / "index3"
        idx3.mkdir(parents=True, exist_ok=True)
        (idx3 / "size").write_text(
            "8192K\n" if cpu < 10 else "16384K\n", encoding="utf-8"
        )
        (idx3 / "shared_cpu_list").write_text(
            "0-9\n" if cpu < 10 else "10-19\n", encoding="utf-8"
        )

    monkeypatch.setenv("NCCL_PROXY_CPUSET", "0-4")
    monkeypatch.setenv("VLLM_ROCE_AUX_EFFICIENCY_CORES", "1")
    monkeypatch.delenv("VLLM_DS41_EXPERT_SLOTS", raising=False)
    plan = cpu_affinity.partition_cpu_affinity(
        allowed={0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 18, 19},
        sysfs_root=gb10,
        proxy_cpu_spec="big",
    )
    assert plan.proxy_cpus == (19,)
    assert plan.worker_main_cpus == (18,)
    assert plan.engine_core_cpus == (17,)
    # Rank-0 API server & renderer workers move to Cluster-0 X925 (6..9), leaving
    # (5,) dedicated to engram-reader and keeping Cluster 1 L3 (15..19) isolated
    # for EngineCore (17), Worker_TP0 (18), and sparknet-proxy (19); non-head
    # worker ranks have no api_server so (6..9, 15..16) stay parked in C-state.
    assert plan.api_server_cpus == (6, 7, 8, 9)
    assert plan.worker_aux_cpus == (0, 1, 2, 3, 4)
    assert plan.cluster0_fast_cpus == (5, 6, 7, 8, 9)
    worker_rank_used = (
        set(plan.proxy_cpus)
        | set(plan.worker_main_cpus)
        | set(plan.engine_core_cpus)
        | set(plan.worker_aux_cpus)
    )
    assert worker_rank_used.isdisjoint({5, 6, 7, 8, 9, 15, 16})
    assert set(plan.api_server_cpus).isdisjoint({15, 16, 17, 18, 19})
    assert set(plan.api_server_cpus).isdisjoint({5})

    # Verify fresh partition_cpu_affinity with VLLM_ROCE_AUX_EFFICIENCY_CORES=1
    # still pins engram-reader to X925 (5,), never slow A725 (0,).
    calls: dict[int, set[int]] = {}
    monkeypatch.setattr(
        cpu_affinity.os,
        "sched_getaffinity",
        lambda pid: {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 18, 19},
        raising=False,
    )
    monkeypatch.setattr(
        cpu_affinity.os,
        "sched_setaffinity",
        lambda pid, cpus: calls.__setitem__(int(pid), set(cpus)),
        raising=False,
    )
    monkeypatch.delenv(cpu_affinity.ENV_CONTAINER_CPUSET, raising=False)
    monkeypatch.delenv(cpu_affinity.ENV_SPARKNET_PROXY_CPU, raising=False)
    monkeypatch.delenv(cpu_affinity.ENV_ENGRAM_CPU_AFFINITY, raising=False)
    live_plan = cpu_affinity.configure_worker_cpu_affinity(0, sysfs_root=gb10)
    assert live_plan is not None
    assert cpu_affinity.os.environ[cpu_affinity.ENV_ENGRAM_CPU_AFFINITY] == "5"
    task_dir = tmp_path / "live_eff_tasks"
    for tid, comm in [(200, "VLLM::Worker_TP"), (201, "gloo_tcp_loop"), (204, "engram-reader")]:
        td = task_dir / str(tid)
        td.mkdir(parents=True)
        (td / "comm").write_text(f"{comm}\n", encoding="utf-8")
    calls.clear()
    cpu_affinity.apply_worker_thread_affinity(
        live_plan, sysfs_root=gb10, task_root=task_dir, main_tid=200
    )
    assert calls[200] == {18}
    assert calls[201] == {0, 1, 2, 3, 4}
    assert calls[204] == {5}


def test_apply_worker_thread_affinity_auto_parks_diskless_ranks_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    sysfs = tmp_path / "sysfs"
    _populate_gb10_sysfs(sysfs)
    for cpu in range(20):
        idx3 = sysfs / f"cpu{cpu}" / "cache" / "index3"
        idx3.mkdir(parents=True, exist_ok=True)
        (idx3 / "size").write_text(
            "8192K\n" if cpu < 10 else "16384K\n", encoding="utf-8"
        )
        (idx3 / "shared_cpu_list").write_text(
            "0-9\n" if cpu < 10 else "10-19\n", encoding="utf-8"
        )

    monkeypatch.setenv("NCCL_PROXY_CPUSET", "0-4")
    monkeypatch.delenv("VLLM_ROCE_AUX_EFFICIENCY_CORES", raising=False)
    monkeypatch.delenv("VLLM_DS41_EXPERT_SLOTS", raising=False)

    plan = cpu_affinity.partition_cpu_affinity(
        allowed={0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 18, 19},
        sysfs_root=sysfs,
        proxy_cpu_spec="big",
    )
    assert plan.worker_aux_cpus == (5, 6, 7, 8, 9)
    assert plan.aux_efficiency_cpus == (0, 1, 2, 3, 4)

    calls: dict[int, set[int]] = {}
    monkeypatch.setattr(
        cpu_affinity.os,
        "sched_setaffinity",
        lambda pid, cpus: calls.__setitem__(int(pid), set(cpus)),
        raising=False,
    )

    # 1. Default (unset VLLM_ROCE_AUX_EFFICIENCY_CORES): keeps NCCL_PROXY_CPUSET (0..4)
    # dedicated to NCCL RoCE proxy threads and pins worker aux threads to X925 (5..9).
    diskless_dir = tmp_path / "task_diskless"
    for tid, comm in [
        (100, "VLLM::Worker_TP"),
        (101, "gloo_tcp_loop"),
        (102, "pt_nccl_watchdg"),
        (103, "sparknet-proxy"),
    ]:
        td = diskless_dir / str(tid)
        td.mkdir(parents=True)
        (td / "comm").write_text(f"{comm}\n", encoding="utf-8")

    cpu_affinity.apply_worker_thread_affinity(
        plan, sysfs_root=sysfs, task_root=diskless_dir, main_tid=100
    )
    assert calls[100] == {18}
    assert calls[103] == {19}
    assert calls[101] == {5, 6, 7, 8, 9}
    assert calls[102] == {5, 6, 7, 8, 9}

    # 2. Explicit VLLM_ROCE_AUX_EFFICIENCY_CORES=1 (tp6/7/8-switched):
    # parks aux threads on A725 (0..4), leaving X925 5..9 thread-free.
    calls.clear()
    monkeypatch.setenv("VLLM_ROCE_AUX_EFFICIENCY_CORES", "1")
    cpu_affinity.apply_worker_thread_affinity(
        plan, sysfs_root=sysfs, task_root=diskless_dir, main_tid=100
    )
    assert calls[101] == {0, 1, 2, 3, 4}
    assert calls[102] == {0, 1, 2, 3, 4}

    # 3. With explicit VLLM_ROCE_AUX_EFFICIENCY_CORES=1 and engram-reader present:
    # pins engram-reader to dedicated X925 core (5,), background pollers to A725 (0..4).
    calls.clear()
    td_eng = diskless_dir / "104"
    td_eng.mkdir(parents=True)
    (td_eng / "comm").write_text("engram-reader\n", encoding="utf-8")
    cpu_affinity.apply_worker_thread_affinity(
        plan, sysfs_root=sysfs, task_root=diskless_dir, main_tid=100
    )
    assert calls[101] == {0, 1, 2, 3, 4}
    assert calls[102] == {0, 1, 2, 3, 4}
    assert calls[104] == {5}

    # 4. Multi-threaded NVMe expert-offload rank (tp2-direct / tp2-switched: EXPERT_SLOTS > 0):
    # keeps all 5 Cluster-0 X925 cores (5..9) active even if VLLM_ROCE_AUX_EFFICIENCY_CORES=1.
    calls.clear()
    monkeypatch.setenv("VLLM_DS41_EXPERT_SLOTS", "240")
    cpu_affinity.apply_worker_thread_affinity(
        plan, sysfs_root=sysfs, task_root=diskless_dir, main_tid=100
    )
    assert calls[101] == {5, 6, 7, 8, 9}
    assert calls[104] == {5, 6, 7, 8, 9}
