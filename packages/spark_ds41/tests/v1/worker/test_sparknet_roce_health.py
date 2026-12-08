# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Placement of the SparkNet RoCEnante fail-stop health check in the GPU worker.

Pins where the worker runs the check relative to the step's device-to-host
completion: immediately for a synchronous output (or ``None``), and only after
``get_output()`` for an asynchronous output.
"""

import contextlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from spark_ds41.worker.mixin import _RoceCheckedAsyncOutput
import vllm.v1.worker.gpu_worker as gpu_worker_module
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm.v1.worker.gpu_worker import Worker


class _AsyncOutput(AsyncModelRunnerOutput):
    def __init__(self, result: ModelRunnerOutput, trace: list[str]) -> None:
        self._result = result
        self._trace = trace

    def get_output(self) -> ModelRunnerOutput:
        self._trace.append("get_output")
        return self._result

    def get_kv_connector_output(self):
        return None


def _worker_with_communicator(monkeypatch, comm) -> Worker:
    worker = Worker.__new__(Worker)  # no GPU, no init: only the helpers are used
    group = SimpleNamespace(device_communicator=SimpleNamespace(roce_ar_comm=comm))
    monkeypatch.setattr(gpu_worker_module, "get_tp_group", lambda: group)
    return worker


def _sync_output() -> ModelRunnerOutput:
    return ModelRunnerOutput(
        req_ids=["r0"],
        sampled_token_ids=[[1]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def test_sync_output_is_checked_immediately(monkeypatch):
    comm = Mock()
    worker = _worker_with_communicator(monkeypatch, comm)
    output = _sync_output()
    assert worker._roce_guarded(output) is output
    comm.check_health.assert_called_once_with()


def test_none_output_is_checked_and_passed_through(monkeypatch):
    comm = Mock()
    worker = _worker_with_communicator(monkeypatch, comm)
    assert worker._roce_guarded(None) is None
    comm.check_health.assert_called_once_with()


def test_async_output_is_checked_after_completion(monkeypatch):
    trace: list[str] = []
    comm = Mock()
    comm.check_health.side_effect = lambda: trace.append("check")
    worker = _worker_with_communicator(monkeypatch, comm)
    result = _sync_output()
    wrapped = worker._roce_guarded(_AsyncOutput(result, trace))
    assert isinstance(wrapped, _RoceCheckedAsyncOutput)
    assert isinstance(wrapped, AsyncModelRunnerOutput)
    assert trace == []  # nothing checked before the copy to host completes
    assert wrapped.get_output() is result
    assert trace == ["get_output", "check"]


def test_failure_propagates_from_sync_and_async(monkeypatch):
    comm = Mock()
    comm.check_health.side_effect = RuntimeError("poisoned")
    worker = _worker_with_communicator(monkeypatch, comm)
    with pytest.raises(RuntimeError, match="poisoned"):
        worker._roce_guarded(_sync_output())
    wrapped = worker._roce_guarded(_AsyncOutput(_sync_output(), []))
    with pytest.raises(RuntimeError, match="poisoned"):
        wrapped.get_output()


def test_no_roce_communicator_means_no_wrapping(monkeypatch):
    for comm in (None, SimpleNamespace()):  # no adapter, or one without a check
        worker = _worker_with_communicator(monkeypatch, comm)
        output = _sync_output()
        assert worker._roce_guarded(output) is output
        async_output = _AsyncOutput(output, [])
        assert worker._roce_guarded(async_output) is async_output


REPORT = (
    "RoCE collective on rank 0 saw nothing from rank 2, HCA 1, for 10.001 s "
    "(timeout 10 s) at sequence 4855; the GPU was stopped there"
)


class _StoppedAsyncOutput(AsyncModelRunnerOutput):
    def get_output(self) -> ModelRunnerOutput:
        raise RuntimeError("CUDA error: unspecified launch failure")

    def get_kv_connector_output(self):
        return None


def _worker_with_failure(monkeypatch, report) -> Worker:
    worker = Worker.__new__(Worker)
    communicator = SimpleNamespace(roce_ar_comm=Mock(), roce_failure=lambda: report)
    group = SimpleNamespace(device_communicator=communicator)
    monkeypatch.setattr(gpu_worker_module, "get_tp_group", lambda: group)
    return worker


def test_a_stopped_collective_is_named_as_the_cause(monkeypatch):
    """A one-shot collective that timed out stopped the GPU; CUDA's launch
    failure is re-raised as the collective's report, in a step and when an
    asynchronous output completes."""
    worker = _worker_with_failure(monkeypatch, REPORT)
    with (
        pytest.raises(RuntimeError, match="saw nothing from rank 2") as raised,
        gpu_worker_module._collective_cause(worker._roce_failure),
    ):
        raise RuntimeError("CUDA error: unspecified launch failure")
    assert "unspecified launch failure" in str(raised.value.__cause__)
    wrapped = worker._roce_guarded(_StoppedAsyncOutput())
    with pytest.raises(RuntimeError, match="saw nothing from rank 2"):
        wrapped.get_output()


def test_errors_without_a_stopped_collective_pass_unchanged(monkeypatch):
    worker = _worker_with_failure(monkeypatch, None)
    error = ValueError("unrelated")
    with (
        pytest.raises(ValueError) as raised,
        gpu_worker_module._collective_cause(worker._roce_failure),
    ):
        raise error
    assert raised.value is error


def test_profiling_and_warm_up_name_a_stopped_collective(monkeypatch):
    """Memory profiling and warm-up run the model outside execute_model; a
    collective that stops the GPU there is named as the cause too."""
    worker = _worker_with_failure(monkeypatch, REPORT)

    def stopped(*args, **kwargs):
        raise RuntimeError("CUDA error: unspecified launch failure")

    monkeypatch.setattr(Worker, "_determine_available_memory", stopped)
    with pytest.raises(RuntimeError, match="saw nothing from rank 2") as raised:
        worker.determine_available_memory()
    assert "unspecified launch failure" in str(raised.value.__cause__)

    worker.model_runner = SimpleNamespace(
        eplb=SimpleNamespace(suppress=contextlib.nullcontext)
    )
    monkeypatch.setattr(Worker, "_startup_rendezvous", lambda self, phase: None)
    monkeypatch.setattr(Worker, "_compile_or_warm_up_model", stopped)
    with pytest.raises(RuntimeError, match="saw nothing from rank 2"):
        worker.compile_or_warm_up_model()


def test_stopped_engram_disk_rows_is_named_as_the_cause(monkeypatch):
    """When an Engram disk-row reader fails or its GPU wait traps, CUDA's
    unspecified launch failure is re-raised with the Engram trap report."""
    worker = _worker_with_failure(monkeypatch, None)
    engram_report = (
        "the GPU waited 30000123 us for the rows of Engram step 42 and stopped; "
        "the reader is failed on step 42, last published 41; timed out waiting for IDs"
    )
    fake_engram = SimpleNamespace(
        disk_rows=SimpleNamespace(failure=lambda: engram_report)
    )
    fake_model = SimpleNamespace(
        named_modules=lambda: [("model.layers.1.engram.embed_tokens", fake_engram)]
    )
    worker.model_runner = SimpleNamespace(model=fake_model)

    with (
        pytest.raises(RuntimeError, match="Engram step 42") as raised,
        gpu_worker_module._collective_cause(worker._roce_failure),
    ):
        raise RuntimeError("CUDA error: unspecified launch failure")
    assert "model.layers.1.engram.embed_tokens" in str(raised.value)
    assert "unspecified launch failure" in str(raised.value.__cause__)


def test_collective_cause_busy_modes(monkeypatch):
    import spark_ds41.worker.mixin as worker_mixin

    events: list[str] = []
    fake_api = (
        lambda: events.append("spin_enter"),
        lambda: events.append("spin_exit"),
        object(),
        lambda: events.append("poll_enter"),
        lambda: events.append("poll_exit"),
        object(),
        lambda *args: 1,
    )
    monkeypatch.setattr(worker_mixin, "_get_roce_busy_api", lambda: fake_api)
    monkeypatch.setattr(worker_mixin.torch.cuda, "is_initialized", lambda: False)

    with worker_mixin._collective_cause(lambda: None, busy_mode="spin"):
        pass
    with worker_mixin._collective_cause(lambda: None, busy_mode="poll"):
        pass
    with worker_mixin._collective_cause(lambda: None, busy_mode="none"):
        pass
    assert events == ["spin_enter", "spin_exit", "poll_enter", "poll_exit"]

    events.clear()
    wrapped = _RoceCheckedAsyncOutput(
        _AsyncOutput(_sync_output(), []), lambda: None, lambda: None
    )
    wrapped.get_output()
    assert events == []


def test_roce_step_busy_mode_is_config_driven(monkeypatch):
    worker = Worker.__new__(Worker)
    worker.compilation_config = SimpleNamespace(max_cudagraph_capture_size=203)

    monkeypatch.delenv("SPARKNET_ROCE_PREFILL_POLL_BUSY", raising=False)
    assert worker._roce_step_busy_mode(SimpleNamespace(total_num_scheduled_tokens=0)) == "none"
    assert worker._roce_step_busy_mode(SimpleNamespace(total_num_scheduled_tokens=32)) == "spin"
    assert worker._roce_step_busy_mode(SimpleNamespace(total_num_scheduled_tokens=16192)) == "spin"

    monkeypatch.setenv("SPARKNET_ROCE_PREFILL_POLL_BUSY", "1")
    assert worker._roce_step_busy_mode(SimpleNamespace(total_num_scheduled_tokens=0)) == "none"
    assert worker._roce_step_busy_mode(SimpleNamespace(total_num_scheduled_tokens=32)) == "spin"
    assert worker._roce_step_busy_mode(SimpleNamespace(total_num_scheduled_tokens=256)) == "spin"
    assert worker._roce_step_busy_mode(SimpleNamespace(total_num_scheduled_tokens=16192)) == "poll"


def test_spin_decode_step_coalesces_lease_and_releases_on_gpu_stream(monkeypatch):
    """Deferred spin decode steps enter RoCE busy once in execute_model and
    release in GPU stream order at the tail of sample_tokens across all TP ranks
    (including non-driver ranks where get_output() is never called)."""
    import gc
    import spark_ds41.worker.mixin as worker_mixin

    events: list[str] = []
    fake_api = (
        lambda: events.append("spin_enter"),
        lambda: events.append("spin_exit"),
        object(),
        lambda: events.append("poll_enter"),
        lambda: events.append("poll_exit"),
        object(),
        lambda *args: events.append("host_func") or 0,
    )
    monkeypatch.setattr(worker_mixin, "_get_roce_busy_api", lambda: fake_api)
    monkeypatch.setattr(worker_mixin.torch.cuda, "is_initialized", lambda: False)
    stream_exits: list[str] = []
    monkeypatch.setattr(
        worker_mixin,
        "_roce_busy_exit_on_stream",
        lambda api: (stream_exits.append("stream_exit"), api[0]()),
    )

    comm = Mock()
    comm.check_health.side_effect = lambda: events.append("check_health")
    worker = _worker_with_communicator(monkeypatch, comm)
    worker.compilation_config = SimpleNamespace(max_cudagraph_capture_size=203)
    worker.model_runner = SimpleNamespace(execute_model_state=object())

    sched = SimpleNamespace(total_num_scheduled_tokens=16)
    with worker._roce_execute_model_guard(sched) as finish_exec:
        exec_out = finish_exec(None)
    assert exec_out is None
    # Lease remains open across execute_model -> sample_tokens with zero stream exits.
    assert events == ["spin_enter", "check_health"]
    assert stream_exits == []

    worker.model_runner.execute_model_state = None
    with worker._roce_sample_tokens_guard() as finish_sample:
        sampled_out = finish_sample(_AsyncOutput(_sync_output(), events))
    assert isinstance(sampled_out, _RoceCheckedAsyncOutput)
    assert events == ["spin_enter", "check_health", "spin_exit"]
    assert stream_exits == ["stream_exit"]

    final = sampled_out.get_output()
    assert final.sampled_token_ids == [[1]]
    assert events == [
        "spin_enter",
        "check_health",
        "spin_exit",
        "get_output",
        "check_health",
    ]
    assert stream_exits == ["stream_exit"]

    # Non-driver TP ranks discard sample_tokens() return value without calling
    # get_output(); release still goes strictly through _roce_busy_exit_on_stream.
    events.clear()
    stream_exits.clear()
    worker.model_runner.execute_model_state = object()
    with worker._roce_execute_model_guard(sched) as finish_exec:
        finish_exec(None)
    worker.model_runner.execute_model_state = None
    with worker._roce_sample_tokens_guard() as finish_sample:
        abandoned = finish_sample(_AsyncOutput(_sync_output(), events))
    del abandoned
    gc.collect()
    assert stream_exits == ["stream_exit"]
    assert events == ["spin_enter", "check_health", "spin_exit"]


def test_session_roce_spin_lease_avoids_per_step_callbacks_on_live_cuda(monkeypatch):
    """When CUDA is initialized, back-to-back decode steps hold one continuous
    spin lease with zero per-step cudaLaunchHostFunc callbacks or spin_exit/enter
    bounces, transition cleanly across poll prefill steps, and release once idle."""
    import spark_ds41.worker.mixin as worker_mixin

    events: list[str] = []
    fake_api = (
        lambda: events.append("spin_enter"),
        lambda: events.append("spin_exit"),
        object(),
        lambda: events.append("poll_enter"),
        lambda: events.append("poll_exit"),
        object(),
        lambda *args: events.append("host_func") or 0,
    )
    fake_stream = SimpleNamespace(
        query=lambda: True,
        synchronize=lambda: events.append("stream_sync"),
    )
    monkeypatch.setattr(worker_mixin, "_get_roce_busy_api", lambda: fake_api)
    monkeypatch.setattr(worker_mixin.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        worker_mixin.torch.cuda, "is_current_stream_capturing", lambda: False
    )
    monkeypatch.setattr(
        worker_mixin.torch.cuda, "current_stream", lambda *a, **kw: fake_stream
    )
    monkeypatch.setenv("SPARKNET_ROCE_PREFILL_POLL_BUSY", "1")

    worker = _worker_with_communicator(monkeypatch, None)
    worker.compilation_config = SimpleNamespace(max_cudagraph_capture_size=203)
    worker.model_runner = SimpleNamespace(execute_model_state=None)
    decode_sched = SimpleNamespace(total_num_scheduled_tokens=16)
    prefill_sched = SimpleNamespace(total_num_scheduled_tokens=16384)

    worker_mixin.flush_roce_busy_lease()
    try:
        # Three back-to-back decode steps: spin_enter runs once, zero host_func/spin_exit!
        for _ in range(3):
            worker.model_runner.execute_model_state = object()
            with worker._roce_execute_model_guard(decode_sched) as finish_exec:
                finish_exec(None)
            worker.model_runner.execute_model_state = None
            with worker._roce_sample_tokens_guard() as finish_sample:
                finish_sample(_sync_output())
        assert events == ["spin_enter"]

        # Eager prefill chunk transitions spin -> poll without dropping busy count to 0.
        with worker._roce_execute_model_guard(prefill_sched) as finish_exec:
            finish_exec(_sync_output())
        assert events == ["spin_enter", "poll_enter", "spin_exit"]

        # Next decode step transitions poll -> spin seamlessly.
        with worker._roce_execute_model_guard(decode_sched) as finish_exec:
            finish_exec(_sync_output())
        assert events == [
            "spin_enter",
            "poll_enter",
            "spin_exit",
            "spin_enter",
            "poll_exit",
        ]

        worker_mixin.flush_roce_busy_lease()
        assert events[-1] == "spin_exit"
        assert "host_func" not in events
    finally:
        worker_mixin.flush_roce_busy_lease()
