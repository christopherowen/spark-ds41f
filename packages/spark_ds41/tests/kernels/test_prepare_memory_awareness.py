# SPDX-License-Identifier: Apache-2.0
"""Unit tests for memory-aware TileLang JIT preparation and generic kernel pruning."""

from __future__ import annotations

from dataclasses import is_dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from spark_ds41.tilelang import collectives, moe, prepare, roce_direct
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


def test_process_compile_workers_ignore_max_jobs(monkeypatch, tmp_path: Path):
    """The recipe's MAX_JOBS=2 is for extension builds; it held a cold boot's
    kernel compile to two processes."""
    for name in (
        "TILELANG_COMPILE_WORKERS",
        "TILELANG_COMPILE_RESERVE_GIB",
        "TILELANG_COMPILE_MEM_PER_WORKER_GIB",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("vllm.envs.MAX_JOBS", "2", raising=False)
    monkeypatch.setattr(prepare, "_compile_cpu_count", lambda: 8)

    def workers(avail_gib):
        return prepare._process_compile_workers(available_gib=avail_gib)

    # TP4, TP3, TP2 and TP1 after their weights load: 8 GiB kept, 1.5 GiB a process.
    assert [workers(gib) for gib in (39.0, 22.0, 15.0, 10.5)] == [8, 8, 4, 1]
    assert workers(6.0) == 1
    monkeypatch.setattr(prepare, "_compile_cpu_count", lambda: 4)
    assert workers(80.0) == 4

    monkeypatch.setenv("TILELANG_COMPILE_WORKERS", "3")
    assert workers(80.0) == 3
    assert workers(10.5) == 1
    monkeypatch.setenv("TILELANG_COMPILE_WORKERS", "many")
    assert workers(80.0) == 4
    monkeypatch.delenv("TILELANG_COMPILE_WORKERS")
    monkeypatch.setenv("TILELANG_COMPILE_MEM_PER_WORKER_GIB", "6")
    monkeypatch.setenv("TILELANG_COMPILE_RESERVE_GIB", "10")
    assert workers(28.0) == 3


def test_compile_processes_match_the_cores_they_may_use(monkeypatch):
    def plan(**cpus):
        cpus = {"compile_cpus": (), "fast_cpus": (), "worker_aux_cpus": (), **cpus}
        monkeypatch.setattr(
            cpu_affinity, "partition_cpu_affinity", lambda: SimpleNamespace(**cpus)
        )

    monkeypatch.setattr("os.cpu_count", lambda: 20)
    # A GB10 in the service's cpuset: all but the RDMA proxy's cores.
    plan(
        compile_cpus=(5, 6, 7, 8, 9, 15, 16, 18),
        fast_cpus=tuple(range(10)),
        worker_aux_cpus=(0, 1, 2, 3, 4),
    )
    assert prepare._compile_cpu_count() == 13
    plan(fast_cpus=(5, 6, 7))
    assert prepare._compile_cpu_count() == 3
    # No topology to read.
    plan()
    assert prepare._compile_cpu_count() == 20


def test_private_memory_counts_unshared_pages_of_live_processes(tmp_path: Path):
    page = __import__("os").sysconf("SC_PAGE_SIZE")
    pages = 2**30 // page
    for pid, resident, shared in ((11, 3 * pages, pages), (12, pages, 0)):
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "statm").write_text(f"0 {resident} {shared} 0 0 0 0\n")
    # 13 has exited.
    assert prepare._private_memory_gib((11, 12, 13), tmp_path) == pytest.approx(3.0)
    assert prepare._private_memory_gib(()) == 0.0


class _Pool:
    """A process pool that runs each task when it is submitted, in this process."""

    made: list = []

    def __init__(self, workers, *, mp_context=None, max_tasks_per_child=None):
        self.workers = workers
        self.max_tasks_per_child = max_tasks_per_child
        self.tasks = 0
        self.closed = False
        _Pool.made.append(self)

    def submit(self, fn, item):
        from concurrent.futures import Future

        assert not self.closed
        self.tasks += 1
        future: Future = Future()
        try:
            future.set_result(fn(item))
        except Exception as exc:
            future.set_exception(exc)
        return future

    def shutdown(self, wait=True, cancel_futures=False):
        self.closed = True


class _Impl:
    func = SimpleNamespace(parse_args=lambda *args, **kw: (args, kw))

    def __init__(self):
        self.prepared = {}

    def compile(self, n):
        return f"traced-here-{n}"

    def _record_prepared_kernel(self, key, kernel):
        self.prepared[key] = kernel


@pytest.fixture
def compile_in_process(monkeypatch):
    """``_prepare_misses_in_processes`` with stand-ins for the pool and for what its
    processes do; returns a function that compiles ``count`` kernels at the given
    MemAvailable readings."""
    import concurrent.futures

    from tilelang import env as tl_env

    from spark_ds41 import cpu_lists
    from spark_ds41.worker import mem_utils

    monkeypatch.setattr(cpu_lists, "empty_cpu_lists", lambda: 0)
    monkeypatch.setattr(tl_env, "is_cache_enabled", lambda: True)
    monkeypatch.setattr(
        prepare,
        "_compile_job",
        lambda call, cache_dir: SimpleNamespace(module="m", attr="f", n=call[1][0]),
    )
    monkeypatch.setattr(
        prepare, "_compile_in_process", lambda job: (f"key-{job.n}", False)
    )
    monkeypatch.setattr(prepare, "_load_by_key", lambda impl, key: f"kernel-{key}")
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", _Pool)
    monkeypatch.setattr(mem_utils, "reclaim_uma_memory", lambda **kw: None)
    monkeypatch.setattr(prepare, "_compile_cpu_count", lambda: 16)
    monkeypatch.delenv("TILELANG_COMPILE_WORKERS", raising=False)
    _Pool.made = []

    def run(count, *readings, expected="kernel-key-{}"):
        left = list(readings)
        monkeypatch.setattr(
            prepare,
            "available_memory_gib",
            lambda *a: left.pop(0) if len(left) > 1 else left[0],
        )
        impl = _Impl()
        seen = []
        kernels = prepare._prepare_misses_in_processes(
            [(impl, (n,), {}) for n in range(count)],
            lambda done, total: seen.append((done, total)),
        )
        assert kernels == [expected.format(n) for n in range(count)]
        assert impl.prepared == {(n,): kernel for n, kernel in enumerate(kernels)}
        assert seen == [(n + 1, count) for n in range(count)]
        assert all(pool.closed for pool in _Pool.made)
        return _Pool.made

    return run


def test_one_pool_compiles_every_kernel(compile_in_process):
    (pool,) = compile_in_process(700, 39.0)
    assert (pool.workers, pool.max_tasks_per_child, pool.tasks) == (16, 64, 700)


def test_the_pool_is_replaced_only_when_memory_shrinks_it(compile_in_process):
    # Short of memory, a check reads it twice, before and after reclaiming it. The first
    # two checks each start 18 kernels on 9 workers; more memory than the pool was made
    # for leaves it alone, and less replaces it.
    pools = compile_in_process(100, 22.0, 22.0, 23.0, 23.0, 14.0, 14.0)
    assert [(p.workers, p.max_tasks_per_child) for p in pools] == [(9, 32), (4, 32)]
    assert [p.tasks for p in pools] == [36, 64]


def test_memory_on_the_lists_of_the_cpus_counts_for_the_pool(
    compile_in_process, monkeypatch
):
    from spark_ds41 import cpu_lists

    emptied = []
    monkeypatch.setattr(cpu_lists, "empty_cpu_lists", lambda: emptied.append(True))
    # 1.5 GiB waits on the lists before the pool starts, 2 GiB at the third check, where
    # nine workers would be too many. The second check finds enough and leaves the lists.
    (pool,) = compile_in_process(100, 20.0, 21.5, 23.0, 23.0, 19.5, 21.5, 22.0)
    assert (pool.workers, pool.tasks, len(emptied)) == (9, 100, 2)


def test_a_failed_compile_closes_the_pool(compile_in_process, monkeypatch):
    def fail(job):
        raise RuntimeError("nvcc")

    monkeypatch.setattr(prepare, "_compile_in_process", fail)
    with pytest.raises(RuntimeError, match="nvcc"):
        compile_in_process(20, 39.0)
    assert [pool.closed for pool in _Pool.made] == [True]


def test_a_kernel_with_outputs_is_loaded_with_its_traced_function(
    compile_in_process, monkeypatch
):
    monkeypatch.setattr(
        prepare, "_compile_in_process", lambda job: (f"key-{job.n}", True)
    )
    compile_in_process(20, 39.0, expected="traced-here-{}")


def test_a_call_no_other_process_can_make_leaves_all_to_threads(monkeypatch):
    impl = _Impl()  # no module holds it
    assert prepare._prepare_misses_in_processes([(impl, (1,), {})], None) is None


def test_only_values_that_pickle_unchanged_are_plain():
    import pickle

    import tilelang.language as T
    from tilelang import tvm

    spec = roce_direct.DirectRoceSpec
    assert prepare._is_plain((1, 2.0, "a", None, True, [b"x"], {"k": (1,)}))
    assert is_dataclass(spec) and not prepare._is_plain(spec)
    # A data type is a string; an expression holds one as a TVM object.
    dtype = T.float4_e2m1_unpacked
    assert prepare._is_plain(dtype) and pickle.loads(pickle.dumps(dtype)) == dtype
    assert not prepare._is_plain((1, tvm.tirx.IntImm("int32", 1)))


def test_a_compile_process_gets_the_key_this_process_would(tmp_path, monkeypatch):
    """What a pool process traces from a pickled job has the cache key of a trace made
    here, custom dtypes (#1395) and function-level options included."""
    import importlib
    import pickle

    from tilelang import env as tl_env
    from tilelang.cache import _resolve_cache_dispatch
    from tilelang.transform.pass_config import normalize_pass_configs

    from spark_ds41 import cluster_features
    from spark_ds41.tilelang import vocab

    monkeypatch.setattr(tl_env, "TILELANG_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cluster_features, "_ACTIVE_ADDITIONAL_CONFIG", {"a": 1})
    monkeypatch.setattr(cpu_affinity, "widen_compile_process_affinity", lambda: None)
    merge = importlib.import_module("tilelang.jit")._merge_func_compile_args
    cache = _resolve_cache_dispatch(None, None, None, False)[0]
    monkeypatch.setattr(cache, "_memory_cache", {})
    published = []
    monkeypatch.setattr(
        cache, "compile_to_disk", lambda func, *, key, **kw: published.append(key)
    )
    fp4 = dict(block_N=64, block_K=128)
    calls = [
        prepare.call(
            vocab.drafter_mxfp8_markov_partials_kernel,
            256, 256, block_M=16, threads=128, tiles_per_cta=4, **fp4,
        ),
        prepare.call(
            vocab.drafter_mxfp4_lm_head_kernel,
            256, 256, block_M=16, stages=2, threads=128, **fp4,
        ),
        prepare.call(
            vocab.drafter_mxfp4_lm_head_pp256_kernel, 256, 256, threads=256, **fp4
        ),
        moe.MoeExpertsV41Plan(384, 6, 5120, 576, narrow_codes=True).kernels()["gate_up"],
        # Behind a function cache in its module.
        prepare.call(vocab.packed_bf16_histogram.__wrapped__, 256),
    ]  # fmt: skip
    for impl, args, kwargs in calls:
        kwargs = {**kwargs, **kwargs.get("__tune_params", {})}
        kwargs.pop("__tune_params", None)
        job = prepare._compile_job((impl, args, kwargs), str(tmp_path))
        key, has_outputs = prepare._compile_in_process(pickle.loads(pickle.dumps(job)))
        func = impl.get_tir(*args, **kwargs)
        out_idx, pass_configs, compile_flags = merge(
            func, impl.out_idx, impl.pass_configs, impl.compile_flags
        )
        here, _ = cache.lookup(
            func=func,
            out_idx=out_idx,
            backend_context=_resolve_cache_dispatch(
                impl.target, impl.target_host, impl.execution_backend, False
            )[1],
            pass_configs=normalize_pass_configs(pass_configs),
            compile_flags=compile_flags,
        )
        assert (key, has_outputs) == (here, False)
        assert published.pop() == here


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


def test_worker_helper_threads_run_on_efficiency_cores(monkeypatch, tmp_path: Path):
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

    monkeypatch.setenv("SPARKNET_ROCE_PROXY_CPU", "big")  # as the recipe sets it; without it a single node has no proxy
    plan_eff = cpu_affinity.partition_cpu_affinity(
        allowed=set(range(20)), sysfs_root=tmp_path
    )
    assert plan_eff.proxy_cpus == (19,)
    assert plan_eff.worker_main_cpus == (18,)
    assert plan_eff.engine_core_cpus == (17,)
    assert plan_eff.worker_aux_cpus == (0, 1, 2, 3, 4)
