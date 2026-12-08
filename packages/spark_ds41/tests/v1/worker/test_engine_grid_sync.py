# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import contextmanager
import gc
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch


def _load_engine_grid_fn():
    """Import GPUModelRunner.engine_grid directly when the GPU runtime is present,
    or fall back to SparkModelRunnerMixin.engine_grid."""
    try:
        from vllm.v1.worker.gpu import model_runner as mr_mod

        fn = mr_mod.GPUModelRunner.engine_grid
    except (ImportError, AttributeError):
        from spark_ds41.runner import mixin as mixin_mod

        fn = mixin_mod.SparkModelRunnerMixin.engine_grid
    return fn, sys.modules[fn.__module__]


class _FakeEvent:
    def __init__(self, enable_timing: bool = False):
        self.enable_timing = enable_timing

    def record(self) -> None:
        pass

    def elapsed_time(self, other: "_FakeEvent") -> float:
        return 12.5


class _FakeStepTiming:
    @contextmanager
    def collect(self):
        yield []


class _FakeRunner:
    def __init__(self, trace: list, *, fail_on_call: int | None = None):
        self.trace = trace
        self.fail_on_call = fail_on_call
        self.calls = 0
        self.step_timing = _FakeStepTiming()

    def _fill_real_context(self, context_len: int, **kwargs) -> None:
        self.trace.append(("fill", context_len))

    def _dummy_run(self, **kwargs) -> None:
        self.calls += 1
        self.trace.append(("run", self.calls, gc.isenabled()))
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise RuntimeError("injected dummy failure")


def _patch_target(monkeypatch, target, name: str, value: Any) -> None:
    if isinstance(target, dict):
        monkeypatch.setitem(target, name, value)
    else:
        monkeypatch.setattr(target, name, value)


def test_engine_grid_synchronizes_tp_ranks_and_pauses_gc(monkeypatch):
    engine_grid_fn, target = _load_engine_grid_fn()
    trace: list = []
    cpu_group = object()

    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda: trace.append(("cuda_sync", gc.isenabled()))
    )
    monkeypatch.setattr(
        gc, "collect", lambda *a, **kw: trace.append(("gc_collect", gc.isenabled())) or 0
    )
    _patch_target(monkeypatch, target, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    _patch_target(
        monkeypatch, target, "get_tp_group", lambda: SimpleNamespace(cpu_group=cpu_group)
    )
    monkeypatch.setattr(
        torch.distributed,
        "barrier",
        lambda group=None: trace.append(("barrier", group is cpu_group)),
    )

    was_enabled = gc.isenabled()
    gc.enable()
    try:
        runner = _FakeRunner(trace)
        spec = {
            "shapes": [{"num_tokens": 6, "num_reqs": 1, "context_len": 4096}],
            "replays": 2,
            "warmup": 1,
            "settle": 1,
        }
        out = engine_grid_fn(runner, spec)
        assert out["replays"] == 2
        assert len(out["shapes"][0]["step_ms"]) == 2
        assert gc.isenabled() is True
    finally:
        if not was_enabled:
            gc.disable()

    assert trace == [
        ("fill", 0),
        ("run", 1, True),
        ("cuda_sync", True),
        ("gc_collect", True),
        ("barrier", True),
        ("run", 2, False),
        ("run", 3, False),
        ("run", 4, False),
        ("run", 5, False),
        ("cuda_sync", False),
    ]


def test_engine_grid_restores_gc_on_exception(monkeypatch):
    engine_grid_fn, target = _load_engine_grid_fn()
    trace: list = []
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    _patch_target(monkeypatch, target, "get_tensor_model_parallel_world_size", lambda: 1)

    was_enabled = gc.isenabled()
    gc.enable()
    try:
        runner = _FakeRunner(trace, fail_on_call=2)
        spec = {
            "shapes": [{"num_tokens": 6, "num_reqs": 1, "context_len": 4096}],
            "replays": 1,
            "warmup": 1,
            "settle": 1,
        }
        with pytest.raises(RuntimeError, match="injected dummy failure"):
            engine_grid_fn(runner, spec)
        assert gc.isenabled() is True
    finally:
        if not was_enabled:
            gc.disable()


def test_real_context_pool_layout_handles_lcm_blocks_and_swa_at_1m():
    from spark_ds41.runner.mixin import SparkModelRunnerMixin

    class _PoolHarness(SparkModelRunnerMixin):
        pass

    # Exact 19-group TP3 1M geometry: 7x SWA-128, 1x ring-256, 3x paged-32, 8x paged-128.
    block_sizes = [128] * 7 + [256] + [32] * 3 + [128] * 8
    ring_flags = [False] * 7 + [True] + [False] * 11
    sw_reach = [2048] * 7 + [0] * 12
    widths = [8192] * 7 + [2] + [32768] * 3 + [8192] * 8
    num_blocks = 21460

    harness = _PoolHarness()
    harness._real_context_depths = {4096, 32768, 131072, 262144, 524288, 1048576}
    harness.kv_cache_config = SimpleNamespace(
        num_blocks=num_blocks,
        kv_cache_groups=[
            SimpleNamespace(layer_names=[f"layer_{i}"]) for i in range(19)
        ],
    )
    harness.compilation_config = SimpleNamespace(static_forward_context={})
    harness.block_tables = SimpleNamespace(
        input_block_tables=[torch.empty((16, w), dtype=torch.int32) for w in widths],
        block_sizes=block_sizes,
        _sliding_window_reach=sw_reach,
        max_num_reqs=16,
    )
    harness._ring_kv_groups = lambda: ring_flags

    # Without static_forward_context kv_cache tensors, falls back to LCM ratios.
    assert harness._group_blocks_per_kv() == [2] * 7 + [1] + [8] * 3 + [2] * 8

    # With realistic unified-page (~270 KiB) kv_cache tensors on TP3 (21,460 blocks):
    # SWA-128 packs 4 sub-blocks/page, ring-256 uses 1, indexer-32 packs 64, and
    # compressed-KV-128 packs 8.
    unified_bpk = [4] * 7 + [1] + [64] * 3 + [8] * 8
    harness.compilation_config.static_forward_context = {
        f"layer_{i}": SimpleNamespace(
            kv_cache=torch.empty((bpk_i * num_blocks, 1), dtype=torch.uint8)
        )
        for i, bpk_i in enumerate(unified_bpk)
    }
    bpk = harness._group_blocks_per_kv()
    assert bpk == unified_bpk

    usable, spans = harness._real_context_pool_layout()
    assert usable == num_blocks - 1
    assert isinstance(spans, tuple) and len(spans) == 19

    # Disjoint contiguous spans within usable pool.
    prev_end = 0
    for base, g_share in spans:
        assert base == prev_end
        assert g_share >= 1
        prev_end = base + g_share
    assert prev_end <= usable

    # Every 1M full-paged group meets its 1,048,576-token unified-page block count + margin:
    # 32-tok indexer groups: ceil(32768 / 64) = 512 + 9; 128-tok KV groups: ceil(8192 / 8) = 1024 + 34.
    for g in range(8, 11):
        assert spans[g][1] >= 512 + 9, f"indexer group {g} share {spans[g][1]} < 521"
    for g in range(11, 19):
        assert spans[g][1] >= 1024 + 34, f"kv group {g} share {spans[g][1]} < 1058"

    # SWA groups preserve target-depth windows disjoint from recycled scratch blocks.
    win_k, win_kv, scratch_kv, windows = harness._swa_real_context_geometry(128, 4, 2048)
    assert len(windows) == 6
    snap_offsets = {
        harness._swa_kv_col_offset(c, scratch_kv, windows)
        for lo, hi, _ in windows
        for c in range(lo, hi)
    }
    assert all(off >= scratch_kv for off in snap_offsets)
    assert max(snap_offsets) < spans[0][1]
