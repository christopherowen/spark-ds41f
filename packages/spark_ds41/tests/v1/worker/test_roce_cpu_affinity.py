# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for GB10 heterogeneous CPU topology discovery and deterministic role,
L3-domain, and startup-to-serving phase core affinity partitioning."""

from __future__ import annotations

import types
from pathlib import Path

import pytest

from spark_ds41.engram_rows import host_hash
from spark_ds41.worker import cpu_affinity


@pytest.fixture(autouse=True)
def _isolate_process_environ():
    import os

    saved = os.environ.copy()
    saved_auto_omp = cpu_affinity._AUTO_OMP_NUM_THREADS
    cpu_affinity._AUTO_OMP_NUM_THREADS = None
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)
        cpu_affinity._AUTO_OMP_NUM_THREADS = saved_auto_omp


def _populate_gb10_sysfs(
    root: Path,
    *,
    with_cpufreq: bool = True,
    with_capacity: bool = True,
    with_l2: bool = True,
    with_l3: bool = False,
) -> None:
    """Create a synthetic 20-core NVIDIA GB10 sysfs CPU hierarchy matching real hardware:
    - Cluster 0 (8 MiB L3, cpu0..9): cpu0..4 A725 (2.808 GHz, 512K L2, cap=718),
      cpu5..9 X925 (3.900 GHz, 2048K L2, cap=997).
    - Cluster 1 (16 MiB L3, cpu10..19): cpu10..14 A725 (2.808 GHz, 512K L2, cap=731),
      cpu15..18 X925 (3.900 GHz, 2048K L2, cap=1017), cpu19 prime X925 (cap=1024).
    """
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
            if cpu == 19:
                cap = 1024
            elif 15 <= cpu <= 18:
                cap = 1017
            elif 5 <= cpu <= 9:
                cap = 997
            elif 10 <= cpu <= 14:
                cap = 731
            else:
                cap = 718
            (cpu_dir / "cpu_capacity").write_text(f"{cap}\n", encoding="utf-8")
        if with_l2:
            l2_dir = cpu_dir / "cache" / "index2"
            l2_dir.mkdir(parents=True, exist_ok=True)
            (l2_dir / "size").write_text(
                "2048K\n" if is_x925 else "512K\n",
                encoding="utf-8",
            )
        if with_l3:
            l3_dir = cpu_dir / "cache" / "index3"
            l3_dir.mkdir(parents=True, exist_ok=True)
            (l3_dir / "size").write_text(
                "8192K\n" if cpu < 10 else "16384K\n",
                encoding="utf-8",
            )
            (l3_dir / "shared_cpu_list").write_text(
                "0-9\n" if cpu < 10 else "10-19\n",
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
        {"with_cpufreq": True, "with_capacity": True, "with_l2": True, "with_l3": True},
        {"with_cpufreq": False, "with_capacity": True, "with_l2": False, "with_l3": False},
        {"with_cpufreq": False, "with_capacity": False, "with_l2": True, "with_l3": False},
    ],
)
def test_discover_gb10_topology_across_metric_sources(tmp_path: Path, flags: dict):
    _populate_gb10_sysfs(tmp_path, **flags)
    fast, eff = cpu_affinity.discover_cpu_topology(
        sysfs_root=tmp_path, allowed=set(range(20))
    )
    assert fast == (5, 6, 7, 8, 9, 15, 16, 17, 18, 19)
    assert fast[-1] == 19
    assert eff == (0, 1, 2, 3, 4, 10, 11, 12, 13, 14)

    # Even when the container cpuset only exposes the 10 Cortex-X925 cores,
    # host-wide threshold discovery still classifies all 10 as fast cores.
    fast_cpuset, eff_cpuset = cpu_affinity.discover_cpu_topology(
        sysfs_root=tmp_path, allowed={5, 6, 7, 8, 9, 15, 16, 17, 18, 19}
    )
    assert fast_cpuset == (5, 6, 7, 8, 9, 15, 16, 17, 18, 19)
    assert eff_cpuset == ()


def test_partition_gb10_multi_node_default_isolates_cluster1_l3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _populate_gb10_sysfs(tmp_path, with_l3=True)
    monkeypatch.setenv("NCCL_PROXY_CPUSET", "0-4")
    monkeypatch.delenv("VLLM_ROCE_AUX_EFFICIENCY_CORES", raising=False)
    monkeypatch.delenv("VLLM_PP_SPARKNET_P2P", raising=False)
    monkeypatch.delenv("SPARKNET_ROCE_PP_PROXY_CPU", raising=False)
    monkeypatch.setenv("NCCL_IB_DISABLE", "0")

    # 1. Production multi-node container cpuset = 0-9,15-19:
    # - Cluster 1 (16 MiB L3): proxy=(19,), worker_main=(18,), engine_core=(17,);
    #   15..16 completely unused (parked in C-state).
    # - Cluster 0 (8 MiB L3): engram=(5,), api_server=(6, 7, 8, 9) (4 pure X925 cores),
    #   nccl_proxy=(0..4), worker_aux=(0..4).
    plan = cpu_affinity.partition_cpu_affinity(
        allowed={0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 18, 19},
        sysfs_root=tmp_path,
        proxy_cpu_spec="big",
    )
    assert plan.proxy_cpus == (19,)
    assert plan.worker_main_cpus == (18,)
    assert plan.engine_core_cpus == (17,)
    assert plan.ipc_cpus == (15,)
    assert plan.pp_proxy_cpus == ()
    assert plan.engram_cpus == (5, 6)
    assert plan.api_server_cpus == (7, 8, 9)
    assert plan.nccl_proxy_cpus == (0, 1, 2, 3, 4)
    assert plan.worker_aux_cpus == (0, 1, 2, 3, 4)
    assert plan.compile_cpus == (5, 6, 7, 8, 9, 15, 16, 18)

    disjoint_roles = [
        set(plan.proxy_cpus),
        set(plan.worker_main_cpus),
        set(plan.engine_core_cpus),
        set(plan.ipc_cpus),
        set(plan.engram_cpus),
        set(plan.api_server_cpus),
        set(plan.worker_aux_cpus),
    ]
    assert set(plan.engram_cpus).isdisjoint(
        set(plan.proxy_cpus)
        | set(plan.worker_main_cpus)
        | set(plan.engine_core_cpus)
        | set(plan.ipc_cpus)
        | set(plan.worker_aux_cpus)
    )
    for i, a in enumerate(disjoint_roles):
        for j, b in enumerate(disjoint_roles):
            if i != j:
                assert a.isdisjoint(b), f"role {i} ({a}) overlaps role {j} ({b})"
    assert set(plan.api_server_cpus).isdisjoint({0, 1, 2, 3, 4, 15, 16, 17, 18, 19})

    # 2. Full 20-core host cpuset (0..19) still keeps api_server on pure X925 (6..9)
    # and worker_aux on Cluster-0 A725 (0..4), never touching Cluster-1 A725 (10..14).
    plan_20 = cpu_affinity.partition_cpu_affinity(
        allowed=set(range(20)),
        sysfs_root=tmp_path,
        proxy_cpu_spec="big",
    )
    assert plan_20.engram_cpus == (5, 6)
    assert plan_20.api_server_cpus == (7, 8, 9)
    assert plan_20.worker_aux_cpus == (0, 1, 2, 3, 4)
    assert set(plan_20.worker_aux_cpus).isdisjoint({10, 11, 12, 13, 14})

    # 3. Fast-only multi-node cpuset (5-9,15-19) partitions Cluster 0 cleanly into
    # engram=(5, 7), worker_aux=(6,), api_server=(8, 9), leaving 15..16 idle.
    plan_10 = cpu_affinity.partition_cpu_affinity(
        allowed={5, 6, 7, 8, 9, 15, 16, 17, 18, 19},
        sysfs_root=tmp_path,
        proxy_cpu_spec="big",
    )
    assert plan_10.proxy_cpus == (19,)
    assert plan_10.worker_main_cpus == (18,)
    assert plan_10.engine_core_cpus == (17,)
    assert plan_10.engram_cpus == (5, 7)
    assert plan_10.worker_aux_cpus == (6,)
    assert plan_10.api_server_cpus == (8, 9)


def test_opt_out_aux_efficiency_preserves_nccl_proxy_threads_on_a725(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _populate_gb10_sysfs(tmp_path, with_l3=True)
    monkeypatch.setenv("NCCL_PROXY_CPUSET", "0-4")
    monkeypatch.setenv("VLLM_ROCE_AUX_EFFICIENCY_CORES", "0")
    monkeypatch.delenv("VLLM_PP_SPARKNET_P2P", raising=False)

    plan = cpu_affinity.partition_cpu_affinity(
        allowed={0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 18, 19},
        sysfs_root=tmp_path,
        proxy_cpu_spec="big",
    )
    assert plan.proxy_cpus == (19,)
    assert plan.worker_main_cpus == (18,)
    assert plan.engine_core_cpus == (17,)
    assert plan.worker_aux_cpus == (5, 6, 7, 8, 9)
    assert plan.nccl_proxy_cpus == (0, 1, 2, 3, 4)

    task_dir = tmp_path / "tasks_opt_out"
    for tid, comm in [
        (100, "VLLM::Worker_TP"),
        (101, "gloo_tcp_loop"),
        (102, "NCCL Progress 0"),
        (103, "NCCL Service  0"),
        (104, "sparknet-proxy"),
    ]:
        td = task_dir / str(tid)
        td.mkdir(parents=True)
        (td / "comm").write_text(f"{comm}\n", encoding="utf-8")

    calls: dict[int, set[int]] = {}
    monkeypatch.setattr(
        cpu_affinity.os,
        "sched_setaffinity",
        lambda pid, cpus: calls.__setitem__(int(pid), set(cpus)),
        raising=False,
    )
    cpu_affinity.apply_worker_thread_affinity(
        plan, sysfs_root=tmp_path, task_root=task_dir, main_tid=100
    )
    assert calls[100] == {18}
    assert calls[104] == {19}
    assert calls[101] == {5, 6, 7, 8, 9}
    # NCCL proxy threads MUST remain on NCCL_PROXY_CPUSET (0..4), never clobbered to 5..9!
    assert calls[102] == {0, 1, 2, 3, 4}
    assert calls[103] == {0, 1, 2, 3, 4}


def test_pp2_dual_roce_proxy_reserves_dedicated_cluster1_core(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    sysfs = tmp_path / "sysfs"
    _populate_gb10_sysfs(sysfs, with_l3=True)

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
    monkeypatch.delenv(cpu_affinity.ENV_ROCE_AUX_EFFICIENCY, raising=False)
    monkeypatch.delenv(cpu_affinity.ENV_ENGRAM_CPU_AFFINITY, raising=False)
    monkeypatch.delenv(cpu_affinity.ENV_SPARKNET_PP_PROXY_CPU, raising=False)
    monkeypatch.setenv(cpu_affinity.ENV_SPARKNET_PROXY_CPU, "big")
    monkeypatch.setenv(cpu_affinity.ENV_PP_SPARKNET_P2P, "1")
    monkeypatch.setenv("NCCL_PROXY_CPUSET", "0-4")
    monkeypatch.setenv("NCCL_IB_DISABLE", "0")

    plan = cpu_affinity.configure_worker_cpu_affinity(0, sysfs_root=sysfs)
    assert plan is not None
    assert plan.proxy_cpus == (19,)
    assert plan.worker_main_cpus == (18,)
    assert plan.engine_core_cpus == (17,)
    assert plan.pp_proxy_cpus == (16,)
    assert plan.engram_cpus == (5, 6)
    assert plan.api_server_cpus == (7, 8, 9)
    assert plan.worker_aux_cpus == (0, 1, 2, 3, 4)
    assert plan.compile_cpus == (5, 6, 7, 8, 9, 15, 18)
    assert cpu_affinity.os.environ[cpu_affinity.ENV_SPARKNET_PROXY_CPU] == "19"
    assert cpu_affinity.os.environ[cpu_affinity.ENV_SPARKNET_PP_PROXY_CPU] == "16"
    assert cpu_affinity.os.environ[cpu_affinity.ENV_ENGRAM_CPU_AFFINITY] == "5-6"

    task_dir = tmp_path / "pp2_tasks"
    for tid, comm in [
        (300, "VLLM::Worker_TP"),
        (301, "sparknet-proxy"),
        (302, "sparknet-p2p"),
        (303, "engram-reader"),
        (304, "NCCL Service  0"),
        (305, "gloo_tcp_loop"),
    ]:
        td = task_dir / str(tid)
        td.mkdir(parents=True)
        (td / "comm").write_text(f"{comm}\n", encoding="utf-8")

    calls.clear()
    applied = cpu_affinity.apply_worker_thread_affinity(
        plan, sysfs_root=sysfs, task_root=task_dir, main_tid=300
    )
    assert calls[300] == {18}
    assert calls[301] == {19}
    assert calls[302] == {16}
    assert calls[303] == {5, 6}
    assert calls[304] == {0, 1, 2, 3, 4}
    assert calls[305] == {0, 1, 2, 3, 4}
    assert applied["sparknet-p2p:302"] == (16,)


def test_tp1_local_uniproc_claims_prime_core_19_and_isolates_16mb_l3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    sysfs = tmp_path / "sysfs_tp1"
    _populate_gb10_sysfs(sysfs, with_l3=True)

    monkeypatch.delenv(cpu_affinity.ENV_SPARKNET_PROXY_CPU, raising=False)
    monkeypatch.delenv(cpu_affinity.ENV_SPARKNET_PP_PROXY_CPU, raising=False)
    monkeypatch.delenv(cpu_affinity.ENV_PP_SPARKNET_P2P, raising=False)
    monkeypatch.delenv(cpu_affinity.ENV_ROCE_AUX_EFFICIENCY, raising=False)
    monkeypatch.delenv("NCCL_PROXY_CPUSET", raising=False)
    monkeypatch.setenv("NCCL_IB_DISABLE", "1")

    plan = cpu_affinity.partition_cpu_affinity(
        allowed={5, 6, 7, 8, 9, 15, 16, 17, 18, 19},
        sysfs_root=sysfs,
    )
    assert plan.proxy_cpus == ()
    assert plan.worker_main_cpus == (19,)
    assert plan.engine_core_cpus == (18,)
    assert plan.engram_cpus == (5, 7)
    assert plan.worker_aux_cpus == (6,)
    assert plan.api_server_cpus == (8, 9)
    assert plan.compile_cpus == (5, 6, 7, 8, 9, 15, 16, 17, 19)


def test_startup_to_serving_lifecycle_torch_threads_and_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    sysfs = tmp_path / "sysfs_lifecycle"
    _populate_gb10_sysfs(sysfs, with_l3=True)

    calls: dict[int, set[int]] = {}
    torch_thread_calls: list[int] = []
    fake_torch = types.SimpleNamespace(
        set_num_threads=lambda n: torch_thread_calls.append(int(n))
    )
    monkeypatch.setitem(
        __import__("sys").modules, "torch", fake_torch
    )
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
    monkeypatch.delenv(cpu_affinity.ENV_ROCE_AUX_EFFICIENCY, raising=False)
    monkeypatch.delenv(cpu_affinity.ENV_ENGRAM_CPU_AFFINITY, raising=False)
    monkeypatch.setenv(cpu_affinity.ENV_SPARKNET_PROXY_CPU, "big")
    monkeypatch.setenv("NCCL_PROXY_CPUSET", "0-4")
    monkeypatch.setenv("NCCL_IB_DISABLE", "0")

    # Phase 1: distributed init masks process to worker_aux_cpus (0..4).
    plan = cpu_affinity.configure_worker_cpu_affinity(0, sysfs_root=sysfs)
    assert plan is not None
    assert calls[0] == {0, 1, 2, 3, 4}

    # Phase 2: promote main_tid to compile_cpus (8x X925 P-cores) for weight load & compile.
    promoted = cpu_affinity.promote_worker_main_for_startup(
        plan, sysfs_root=sysfs, main_tid=500
    )
    assert promoted == (5, 6, 7, 8, 9, 15, 16, 18)
    assert calls[500] == {5, 6, 7, 8, 9, 15, 16, 18}
    assert torch_thread_calls[-1] == 8

    # Phase 3: post-load_model startup_phase=True pins background threads while keeping
    # main_tid on compile_cpus until TileLang kernel compilation finishes.
    task_dir = tmp_path / "lifecycle_tasks"
    for tid, comm in [
        (500, "VLLM::Worker_TP"),
        (501, "sparknet-proxy"),
        (502, "engram-reader"),
        (503, "ds41-expert-dis"),  # 15-byte Linux TASK_COMM_LEN truncation
        (504, "gloo_tcp_loop"),
        (505, "WorkerAsyncOutp"),
        (506, "ZMQbg/IO/0"),
        (507, "ZMQbg/Reaper"),
    ]:
        td = task_dir / str(tid)
        td.mkdir(parents=True)
        (td / "comm").write_text(f"{comm}\n", encoding="utf-8")

    calls.clear()
    cpu_affinity.apply_worker_thread_affinity(
        plan, sysfs_root=sysfs, task_root=task_dir, main_tid=500, startup_phase=True
    )
    assert calls[500] == {5, 6, 7, 8, 9, 15, 16, 18}
    assert calls[501] == {19}
    assert calls[502] == {5, 6}
    assert calls[503] == {6}
    assert calls[504] == {0, 1, 2, 3, 4}
    assert calls[505] == {15}
    assert calls[506] == {15}
    assert calls[507] == {0, 1, 2, 3, 4}

    # Spawned TileLang compiler worker widens back to compile_cpus.
    calls.clear()
    widened = cpu_affinity.widen_compile_process_affinity(sysfs_root=sysfs)
    assert widened == (5, 6, 7, 8, 9, 15, 16, 18)
    assert calls[0] == {5, 6, 7, 8, 9, 15, 16, 18}

    # Phase 4: steady-state serving locks main_tid to {18}, torch threads to 1,
    # OMP_NUM_THREADS to "1", and OMP_WAIT_POLICY to "PASSIVE".
    calls.clear()
    torch_thread_calls.clear()
    cpu_affinity.apply_worker_thread_affinity(
        plan, sysfs_root=sysfs, task_root=task_dir, main_tid=500, startup_phase=False
    )
    assert calls[500] == {18}
    assert torch_thread_calls == [1]
    assert cpu_affinity.os.environ["OMP_WAIT_POLICY"] == "PASSIVE"
    assert cpu_affinity.os.environ["OMP_NUM_THREADS"] == "1"

    # Roles: engine_core -> {17} (1 thread, with ZMQbg/IO on {15}),
    # api_server -> {6..9} (4 threads), supervisor -> {0..4} (1 thread).
    ec_task_dir = tmp_path / "ec_tasks"
    for tid, comm in [(600, "VLLM::EngineCor"), (601, "ZMQbg/IO/0"), (602, "ZMQbg/Reaper")]:
        td = ec_task_dir / str(tid)
        td.mkdir(parents=True)
        (td / "comm").write_text(f"{comm}\n", encoding="utf-8")
    calls.clear()
    torch_thread_calls.clear()
    assert (
        cpu_affinity.apply_role_cpu_affinity(
            "engine_core", sysfs_root=sysfs, task_root=ec_task_dir
        )
        == (17,)
    )
    assert calls[600] == {17}
    assert calls[601] == {15}
    assert calls[602] == {17}
    assert calls[0] == {17}
    assert torch_thread_calls[-1] == 1
    assert cpu_affinity.os.environ["OMP_NUM_THREADS"] == "1"

    assert (
        cpu_affinity.apply_role_cpu_affinity(
            "api_server", sysfs_root=sysfs, task_root=tmp_path / "no-task"
        )
        == (7, 8, 9)
    )
    assert torch_thread_calls[-1] == 3
    assert cpu_affinity.os.environ["OMP_NUM_THREADS"] == "3"

    assert (
        cpu_affinity.apply_role_cpu_affinity(
            "supervisor", sysfs_root=sysfs, task_root=tmp_path / "no-task"
        )
        == (0, 1, 2, 3, 4)
    )
    assert torch_thread_calls[-1] == 1
    assert cpu_affinity.os.environ["OMP_NUM_THREADS"] == "1"

    # Lazy helper threads self-pin off worker_main_cpus.
    assert (
        cpu_affinity.pin_current_thread_for_worker_helper(
            "roce-lease-watcher", sysfs_root=sysfs
        )
        == (0, 1, 2, 3, 4)
    )
    assert (
        cpu_affinity.pin_current_thread_for_worker_helper(
            "ds41-expert-disk-writer", sysfs_root=sysfs
        )
        == (6,)
    )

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
    assert host_hash.pin_to_max_l2_cpus(0, sysfs_root=sysfs) == [18]


def test_asymmetric_l3_inverted_clusters_select_largest_l3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    inv = tmp_path / "inverted"
    _populate_gb10_sysfs(inv)
    for cpu in range(20):
        idx3 = inv / f"cpu{cpu}" / "cache" / "index3"
        idx3.mkdir(parents=True, exist_ok=True)
        (idx3 / "size").write_text(
            "16384K\n" if cpu < 10 else "8192K\n", encoding="utf-8"
        )
        (idx3 / "shared_cpu_list").write_text(
            "0-9\n" if cpu < 10 else "10-19\n", encoding="utf-8"
        )

    monkeypatch.delenv(cpu_affinity.ENV_ROCE_AUX_EFFICIENCY, raising=False)
    monkeypatch.delenv("NCCL_PROXY_CPUSET", raising=False)
    monkeypatch.setenv("NCCL_IB_DISABLE", "0")

    plan_inv = cpu_affinity.partition_cpu_affinity(
        allowed=set(range(20)), sysfs_root=inv, proxy_cpu_spec="big"
    )
    assert plan_inv.proxy_cpus == (9,)
    assert plan_inv.worker_main_cpus == (8,)
    assert plan_inv.engine_core_cpus == (7,)
    assert plan_inv.engram_cpus == (15, 16)
    assert plan_inv.api_server_cpus == (17, 18, 19)
    assert plan_inv.worker_aux_cpus == (10, 11, 12, 13, 14)


def test_openmp_wait_policy_and_thread_counts_are_right_sized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    sysfs = tmp_path / "sysfs_omp"
    _populate_gb10_sysfs(sysfs, with_l3=True)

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
    monkeypatch.setenv(cpu_affinity.ENV_SPARKNET_PROXY_CPU, "big")
    monkeypatch.setenv("NCCL_PROXY_CPUSET", "0-4")
    monkeypatch.setenv("NCCL_IB_DISABLE", "0")

    # 1. Container inherits OMP_NUM_THREADS=8 and no OMP_WAIT_POLICY:
    monkeypatch.delenv("OMP_WAIT_POLICY", raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "8")

    plan = cpu_affinity.configure_worker_cpu_affinity(0, sysfs_root=sysfs)
    assert plan is not None
    assert cpu_affinity.os.environ["OMP_WAIT_POLICY"] == "PASSIVE"

    cpu_affinity.promote_worker_main_for_startup(plan, sysfs_root=sysfs, main_tid=700)
    assert cpu_affinity.os.environ["OMP_NUM_THREADS"] == "8"

    # Startup phase keeps OMP_NUM_THREADS=8 for kernel compilation; steady-state
    # locks OMP_NUM_THREADS to "1" on single-core worker_main_cpus.
    cpu_affinity.apply_worker_thread_affinity(
        plan,
        sysfs_root=sysfs,
        task_root=tmp_path / "no-task",
        main_tid=700,
        startup_phase=True,
    )
    assert cpu_affinity.os.environ["OMP_NUM_THREADS"] == "8"

    cpu_affinity.apply_worker_thread_affinity(
        plan,
        sysfs_root=sysfs,
        task_root=tmp_path / "no-task",
        main_tid=700,
        startup_phase=False,
    )
    assert cpu_affinity.os.environ["OMP_NUM_THREADS"] == "1"

    # 2. Inherited container OMP_NUM_THREADS=8 is clamped down per role so
    # EngineCore (1 core), APIServer (3 cores), and Supervisor never spawn 8 threads.
    for role, expected in (("engine_core", "1"), ("api_server", "3"), ("supervisor", "1")):
        cpu_affinity._AUTO_OMP_NUM_THREADS = None
        monkeypatch.setenv("OMP_NUM_THREADS", "8")
        monkeypatch.delenv("OMP_WAIT_POLICY", raising=False)
        cpu_affinity.apply_role_cpu_affinity(
            role, sysfs_root=sysfs, task_root=tmp_path / "no-task"
        )
        assert cpu_affinity.os.environ["OMP_WAIT_POLICY"] == "PASSIVE"
        assert cpu_affinity.os.environ["OMP_NUM_THREADS"] == expected

    # 3. Unset OMP_NUM_THREADS is populated with desired_torch_threads, while an
    # explicit user OMP_WAIT_POLICY or tighter OMP_NUM_THREADS cap is respected.
    cpu_affinity._AUTO_OMP_NUM_THREADS = None
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setenv("OMP_WAIT_POLICY", "ACTIVE")
    cpu_affinity.apply_role_cpu_affinity(
        "api_server", sysfs_root=sysfs, task_root=tmp_path / "no-task"
    )
    assert cpu_affinity.os.environ["OMP_WAIT_POLICY"] == "ACTIVE"
    assert cpu_affinity.os.environ["OMP_NUM_THREADS"] == "3"

    cpu_affinity._AUTO_OMP_NUM_THREADS = None
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    cpu_affinity.apply_role_cpu_affinity(
        "api_server", sysfs_root=sysfs, task_root=tmp_path / "no-task"
    )
    assert cpu_affinity.os.environ["OMP_NUM_THREADS"] == "2"
