# SPDX-License-Identifier: Apache-2.0
"""Unit tests for memory-aware TileLang JIT preparation and generic kernel pruning."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from spark_ds41.tilelang import collectives, moe, prepare
from spark_ds41.worker import cpu_affinity


def _write_meminfo(tmp_path: Path, avail_gib: float) -> Path:
    path = tmp_path / "meminfo"
    avail_kib = int(avail_gib * 1024 * 1024)
    path.write_text(
        f"MemTotal:       128000000 kB\nMemAvailable:   {avail_kib} kB\n",
        encoding="utf-8",
    )
    return path


def test_available_memory_gib_reads_proc_meminfo(tmp_path: Path):
    meminfo = _write_meminfo(tmp_path, 22.5)
    got = prepare.available_memory_gib(meminfo)
    assert got is not None
    assert abs(got - 22.5) < 1e-3
    assert prepare.available_memory_gib(tmp_path / "missing") is None


def test_compile_workers_scales_with_mem_available(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("TILELANG_COMPILE_WORKERS", raising=False)
    monkeypatch.delenv("TILELANG_COMPILE_RESERVE_GIB", raising=False)
    monkeypatch.delenv("TILELANG_COMPILE_MEM_PER_WORKER_GIB", raising=False)
    monkeypatch.setattr("vllm.envs.MAX_JOBS", None, raising=False)
    monkeypatch.setattr("os.cpu_count", lambda: 20)

    # Tight UMA headroom (< reserve 8 GiB): single worker
    assert prepare.compile_workers(meminfo_path=_write_meminfo(tmp_path, 6.5)) == 1
    # 11.5 GiB -> (11.5 - 8) // 3 = 1 worker
    assert prepare.compile_workers(meminfo_path=_write_meminfo(tmp_path, 11.5)) == 1
    # 15.0 GiB -> (15 - 8) // 3 = 2 workers
    assert prepare.compile_workers(meminfo_path=_write_meminfo(tmp_path, 15.0)) == 2
    # 25.0 GiB -> (25 - 8) // 3 = 5 workers
    assert prepare.compile_workers(meminfo_path=_write_meminfo(tmp_path, 25.0)) == 5
    # 80.0 GiB -> capped at 12 by CPU cap
    assert prepare.compile_workers(meminfo_path=_write_meminfo(tmp_path, 80.0)) == 12

    # MAX_JOBS caps the upper bound when ample RAM exists, but memory still caps below MAX_JOBS
    monkeypatch.setattr("vllm.envs.MAX_JOBS", "4", raising=False)
    assert prepare.compile_workers(meminfo_path=_write_meminfo(tmp_path, 80.0)) == 4
    assert prepare.compile_workers(meminfo_path=_write_meminfo(tmp_path, 10.0)) == 1

    # Explicit TILELANG_COMPILE_WORKERS overrides MAX_JOBS, still memory-capped
    monkeypatch.setenv("TILELANG_COMPILE_WORKERS", "6")
    assert prepare.compile_workers(meminfo_path=_write_meminfo(tmp_path, 80.0)) == 6
    assert prepare.compile_workers(meminfo_path=_write_meminfo(tmp_path, 14.5)) == 2


def test_fast_load_workers_throttles_when_tight(tmp_path: Path):
    assert (
        prepare._fast_load_workers(
            50, meminfo_path=_write_meminfo(tmp_path, 9.5)
        )
        == 2
    )
    assert (
        prepare._fast_load_workers(
            50, meminfo_path=_write_meminfo(tmp_path, 40.0)
        )
        >= 4
    )


def test_moe_plan_deduplicates_across_num_slots_and_prunes_bounded_rows():
    # Two layers with distinct offload slot budgets produce identical grouped GEMM keys
    p233 = moe.MoeExpertsV41Plan(
        384, 6, 5120, 1152, num_slots=233, narrow_codes=False
    )
    p242 = moe.MoeExpertsV41Plan(
        384, 6, 5120, 1152, num_slots=242, narrow_codes=False
    )
    k233 = {
        prepare._CallKey(fn, args, kw)
        for fn, args, kw in p233.kernels().values()
    }
    k242 = {
        prepare._CallKey(fn, args, kw)
        for fn, args, kw in p242.kernels().values()
    }
    assert k233 == k242

    # Bounded DSpark draft plan (max_rows=160, 128 experts, topk=3) prunes mid & prefill tiers
    draft = moe.MoeExpertsV41Plan(
        128, 3, 5120, 1152, max_rows=160, narrow_codes=True
    )
    draft_names = set(draft.kernels().keys())
    assert "gate_up" in draft_names
    assert "down" in draft_names
    assert "mid_gate_up" not in draft_names
    assert "prefill_gate_up" not in draft_names
    assert len(draft._dispatches()) == len(draft.decode_dispatch)

    # Non-offload main and draft down GEMMs normalize unused topk to 1 so they share kernels
    main_tp4 = moe.MoeExpertsV41Plan(384, 6, 5120, 576, narrow_codes=True)
    draft_tp4 = moe.MoeExpertsV41Plan(
        128, 3, 5120, 576, max_rows=160, narrow_codes=True
    )
    assert prepare._CallKey(*main_tp4.kernels()["down"]) == prepare._CallKey(
        *draft_tp4.kernels()["down"]
    )
    assert prepare._CallKey(*main_tp4.kernels()["late_down"]) == prepare._CallKey(
        *draft_tp4.kernels()["late_down"]
    )


def test_rank_order_sum_calls_prunes_unused_float16_on_bf16(monkeypatch):
    fake_group = SimpleNamespace(
        world_size=2,
        device_communicator=SimpleNamespace(rank_order_reduce_scatter=True),
    )
    monkeypatch.setattr("vllm.distributed.get_tp_group", lambda: fake_group)
    fake_cfg = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16))
    monkeypatch.setattr(
        "vllm.config.get_current_vllm_config_or_none", lambda: fake_cfg
    )
    calls = collectives.rank_order_sum_calls()
    dtypes = {
        args[1]
        for fn, args, _ in calls
        if fn is collectives.rank_order_strided_kernel
    }
    assert dtypes == {"bfloat16", "float32"}


def test_aux_efficiency_cores_option_moves_worker_aux(monkeypatch, tmp_path: Path):
    # Synthesize GB10 topology: 0..4, 10..14 A725 (2.8 GHz); 5..9, 15..19 X925 (3.9 GHz)
    # Cluster 0 L3: 0..9 (8 MiB), Cluster 1 L3: 10..19 (16 MiB)
    for cpu in range(20):
        cdir = tmp_path / f"cpu{cpu}"
        (cdir / "cpufreq").mkdir(parents=True)
        freq = 3900000 if (5 <= cpu <= 9 or 15 <= cpu <= 19) else 2808000
        (cdir / "cpufreq" / "cpuinfo_max_freq").write_text(f"{freq}\n")
        (cdir / "cache" / "index3").mkdir(parents=True)
        if cpu < 10:
            (cdir / "cache" / "index3" / "size").write_text("8192K\n")
            (cdir / "cache" / "index3" / "shared_cpu_list").write_text("0-9\n")
        else:
            (cdir / "cache" / "index3" / "size").write_text("16384K\n")
            (cdir / "cache" / "index3" / "shared_cpu_list").write_text("10-19\n")

    monkeypatch.delenv("SPARKNET_ROCE_PROXY_CPU", raising=False)
    monkeypatch.setenv("VLLM_ROCE_AUX_EFFICIENCY_CORES", "0")
    plan_default = cpu_affinity.partition_cpu_affinity(
        allowed=set(range(20)), sysfs_root=tmp_path
    )
    assert plan_default.proxy_cpus == (19,)
    assert plan_default.worker_main_cpus == (18,)
    assert plan_default.worker_aux_cpus == (5, 6, 7, 8, 9)

    monkeypatch.setenv("VLLM_ROCE_AUX_EFFICIENCY_CORES", "1")
    plan_eff = cpu_affinity.partition_cpu_affinity(
        allowed=set(range(20)), sysfs_root=tmp_path
    )
    assert plan_eff.proxy_cpus == (19,)
    assert plan_eff.worker_main_cpus == (18,)
    assert plan_eff.engine_core_cpus == (17,)
    assert plan_eff.worker_aux_cpus == (0, 1, 2, 3, 4)


def test_process_task_rebuilds_custom_dtype_kernels():
    from dataclasses import dataclass
    from spark_ds41.tilelang import vocab

    @dataclass
    class _FakeTask:
        func: object

    # Standard-dtype kernel stays unwrapped.
    std_call = prepare.call(
        vocab.drafter_mxfp8_markov_partials_kernel,
        256,
        256,
        block_M=16,
        block_N=64,
        block_K=128,
        threads=128,
        tiles_per_cta=4,
    )
    std_pf = std_call[0].get_tir(*std_call[1], **std_call[2])
    std_task = prepare._process_task(_FakeTask(func=std_pf), std_call)
    assert std_task.func is std_pf

    # Custom-dtype FP4 kernels (vocab MXFP4 + grouped MoE) wrap into
    # _RebuildKernelSource so spawned workers rebuild custom[...] dtypes cleanly.
    p_moe = moe.MoeExpertsV41Plan(384, 6, 5120, 576, narrow_codes=True)
    custom_calls = [
        prepare.call(
            vocab.drafter_mxfp4_lm_head_kernel,
            256,
            256,
            block_M=16,
            block_N=64,
            block_K=128,
            stages=2,
            threads=128,
        ),
        prepare.call(
            vocab.drafter_mxfp4_lm_head_pp256_kernel,
            256,
            256,
            block_N=64,
            block_K=128,
            threads=256,
        ),
        p_moe.kernels()["gate_up"],
    ]
    for call in custom_calls:
        impl, args, kwargs = call
        kw = dict(kwargs)
        kw.update(kw.pop("__tune_params", {}))
        pf = impl.get_tir(*args, **kw)
        wrapped = prepare._process_task(_FakeTask(func=pf), call)
        assert isinstance(wrapped.func, prepare._RebuildKernelSource)
        rebuilt = wrapped.func.rebuild(impl.target)
        assert prepare._RebuildKernelSource.fingerprint(rebuilt) == wrapped.func.digest
