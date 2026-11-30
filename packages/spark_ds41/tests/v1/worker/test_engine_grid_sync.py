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
