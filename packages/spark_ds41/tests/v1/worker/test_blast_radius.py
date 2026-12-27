# SPDX-License-Identifier: Apache-2.0
"""Blast-radius containment tests for router non-finite rows, sampling corruption
quarantine, scheduler per-request termination, late-admission pass gating, and
poisoned-CUDA-context worker shutdown."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spark_ds41.direct_io import direct_loader
from spark_ds41.sampling.sink import (
    RUNAWAY_RESIDUAL_THRESHOLD,
    SinkEvent,
    SinkOutcome,
    SinkRow,
    events_to_dict,
)
from spark_ds41.scheduler.mixin import SparkSchedulerMixin
from spark_ds41.worker.late_admission import LayerProgress
from spark_ds41.worker.mixin import SparkWorkerMixin


def test_route_partials_quarantines_non_finite_row_without_device_assert():
    """A single NaN/Inf row in route_partials must produce (-1, 0.0) on that row
    alone while sibling rows (including the paired warp in the same 2-warp CTA)
    route bit-identically and the CUDA context stays healthy."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from spark_ds41.tilelang.router import route_partials

    torch.manual_seed(41)
    device = torch.device("cuda:0")
    shards, rows, experts, topk = 8, 18, 384, 6
    partials = torch.randn(shards, rows, experts, dtype=torch.float32, device=device)
    bias = torch.randn(experts, dtype=torch.float32, device=device) * 0.1
    dummy_b = torch.zeros(1, dtype=torch.bool, device=device)

    kernel = route_partials(topk, experts, shards, False, False)
    ref_ids = torch.empty((rows, topk), dtype=torch.int64, device=device)
    ref_w = torch.empty((rows, topk), dtype=torch.float32, device=device)
    kernel(partials, bias, bias, dummy_b, bias, dummy_b, ref_ids, ref_w, 2.5)

    # Corrupt row 6 (block [3, 0, 0] warp 0, matching the 3-req crash report)
    # with NaN and row 13 (warp 1 of block [6, 0, 0]) with +Inf.
    corrupt_partials = partials.clone()
    corrupt_partials[3, 6, 197] = float("nan")
    corrupt_partials[5, 13, 11] = float("inf")

    out_ids = torch.empty((rows, topk), dtype=torch.int64, device=device)
    out_w = torch.empty((rows, topk), dtype=torch.float32, device=device)
    kernel(corrupt_partials, bias, bias, dummy_b, bias, dummy_b, out_ids, out_w, 2.5)
    torch.cuda.synchronize(device)

    assert (out_ids[6] == -1).all()
    assert (out_w[6] == 0.0).all()
    assert (out_ids[13] == -1).all()
    assert (out_w[13] == 0.0).all()

    healthy = [r for r in range(rows) if r not in (6, 13)]
    assert torch.equal(out_ids[healthy], ref_ids[healthy])
    assert torch.equal(out_w[healthy], ref_w[healthy])


def test_moe_topk_gate_forward_quarantines_non_finite_row():
    """Prefill router moe_topk_gate_forward must quarantine NaN/Inf rows without
    asserting the CUDA device."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from spark_ds41.tilelang import pdl

    torch.manual_seed(42)
    device = torch.device("cuda:0")
    rows, experts, topk = 9, 384, 6
    logits = torch.randn(rows, experts, dtype=torch.float32, device=device)
    bias = torch.randn(experts, dtype=torch.float32, device=device) * 0.1

    ref_ids, ref_w = pdl.moe_topk_gate_forward(
        logits,
        topk,
        use_shared_as_routed=False,
        num_shared_experts=0,
        routed_scaling_factor=2.5,
        ep_rank=0,
        bias=bias,
    )

    corrupt = logits.clone()
    corrupt[4, 300] = float("-inf")
    corrupt[7, 15] = float("nan")
    out_ids, out_w = pdl.moe_topk_gate_forward(
        corrupt,
        topk,
        use_shared_as_routed=False,
        num_shared_experts=0,
        routed_scaling_factor=2.5,
        ep_rank=0,
        bias=bias,
    )
    torch.cuda.synchronize(device)

    assert (out_ids[4] == -1).all()
    assert (out_w[4] == 0.0).all()
    assert (out_ids[7] == -1).all()
    assert (out_w[7] == 0.0).all()

    healthy = [r for r in range(rows) if r not in (4, 7)]
    assert torch.equal(out_ids[healthy], ref_ids[healthy])
    assert torch.equal(out_w[healthy], ref_w[healthy])


def test_quarantine_corrupt_requests_isolates_nan_and_runaway_overflow():
    """quarantine_corrupt_requests flags NaN/Inf in active hidden rows and
    runaway residual overflow (>= 1e8), while ignoring ordinary BOS sinks
    (~125,440) and unaccepted speculative tail rows (r >= num_sampled)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from spark_ds41.sampling import tilelang_sampling

    device = torch.device("cuda:0")
    # 4 requests, 3 logits rows each -> 12 total rows
    cu = torch.tensor([0, 3, 6, 9, 12], dtype=torch.int32, device=device)
    logits_indices = torch.arange(12, dtype=torch.int64, device=device)
    num_sampled = torch.tensor([2, 1, 2, 1], dtype=torch.int32, device=device)

    hidden = torch.ones((12, 512), dtype=torch.bfloat16, device=device)
    columns = torch.full((12, 4), 250.0, dtype=torch.float32, device=device)
    # Req 0: normal BOS sink (125,440 < 1e8) on row 0, and NaN on rejected row 2
    # (r = 2 >= num_sampled[0] = 2 -> must NOT corrupt req 0).
    columns[0, 1] = 125440.0
    hidden[2, 17] = float("nan")
    # Req 1: runaway residual 2.5e9 on active row 0 -> CORRUPTED.
    columns[3, 2] = 2.5e9
    # Req 2: NaN hidden state on active row 1 (global row 7, r = 1 < 2) -> CORRUPTED.
    hidden[7, 333] = float("nan")
    # Req 3: clean -> untouched NONE.

    events = torch.tensor(
        [
            [SinkOutcome.REJECTED, SinkRow.DRAFT_ZERO, 0, -1, 125440, 0],
            [SinkOutcome.REJECTED, SinkRow.DRAFT_ZERO, 0, -1, 2147483647, 0],
            [SinkOutcome.NONE, SinkRow.DRAFT_ZERO, 0, -1, 0, -1],
            [SinkOutcome.NONE, SinkRow.DRAFT_ZERO, 0, -1, 0, -1],
        ],
        dtype=torch.int32,
        device=device,
    )
    out = tilelang_sampling.quarantine_corrupt_requests(
        hidden,
        columns,
        logits_indices,
        cu,
        num_sampled,
        4,
        events,
        runaway_threshold=RUNAWAY_RESIDUAL_THRESHOLD,
    )
    host_dict = events_to_dict(out.cpu().tolist(), ["r0", "r1", "r2", "r3"])
    assert host_dict is not None
    assert host_dict["r0"].outcome == SinkOutcome.REJECTED
    assert host_dict["r1"].outcome == SinkOutcome.CORRUPTED
    assert host_dict["r1"].value == 2147483647
    assert host_dict["r1"].value_row == 0
    assert host_dict["r2"].outcome == SinkOutcome.CORRUPTED
    assert host_dict["r2"].value_row == 1
    assert "r3" not in host_dict


def test_scheduler_mixin_isolates_corrupted_request_from_healthy_peers():
    """A SinkOutcome.CORRUPTED event must suppress the corrupted request's
    sampled tokens, drop its provisional state, and enqueue it into
    grammar_compile_error_reqs while leaving healthy peer requests untouched."""

    class DummyScheduler(SparkSchedulerMixin):
        def __init__(self):
            self.requests = {}
            self.grammar_compile_error_reqs = {}
            self.calls = []

        def update_from_output(self, scheduler_output, model_runner_output):
            self.calls.append(
                (
                    [list(toks) for toks in model_runner_output.sampled_token_ids],
                    model_runner_output.sink_events,
                    dict(self.grammar_compile_error_reqs),
                )
            )
            return "ok"

    sched = DummyScheduler()
    r0 = SimpleNamespace(
        request_id="req-0",
        num_output_tokens=100,
        num_stale_output_tokens=0,
        sink_provisional=11,
        sink_provisional_logprobs="lp0",
        sink_draft_zero=True,
        is_finished=lambda: False,
    )
    r1 = SimpleNamespace(
        request_id="req-1",
        num_output_tokens=2432,
        num_stale_output_tokens=0,
        sink_provisional=22,
        sink_provisional_logprobs="lp1",
        sink_draft_zero=True,
        is_finished=lambda: False,
    )
    r2 = SimpleNamespace(
        request_id="req-2",
        num_output_tokens=50,
        num_stale_output_tokens=0,
        sink_provisional=33,
        sink_provisional_logprobs="lp2",
        sink_draft_zero=True,
        is_finished=lambda: False,
    )
    sched.requests = {"req-0": r0, "req-1": r1, "req-2": r2}

    sched_out = SimpleNamespace(
        num_scheduled_tokens={"req-0": 6, "req-1": 6, "req-2": 6}
    )
    mro = SimpleNamespace(
        req_ids=["req-0", "req-1", "req-2"],
        sampled_token_ids=[[101, 102], [999, 998], [301]],
        sink_events={
            "req-0": SinkEvent(
                SinkOutcome.REJECTED, SinkRow.DRAFT_ZERO, 0, -1, value=118000, value_row=0
            ),
            "req-1": SinkEvent(
                SinkOutcome.CORRUPTED,
                SinkRow.DRAFT_ZERO,
                0,
                -1,
                value=2147483647,
                value_row=0,
            ),
        },
    )

    assert sched.update_from_output(sched_out, mro) == "ok"
    sampled_seen, events_seen, err_seen = sched.calls[0]
    assert sampled_seen == [[101, 102], [], [301]]
    assert events_seen is not None and list(events_seen.keys()) == ["req-0"]
    assert "req-1" in err_seen and "req-0" not in err_seen and "req-2" not in err_seen
    # The error travels to the API server as EngineCoreOutput.error, typed
    # RequestError; a plain string there fails its decoder and stops the server.
    from vllm.outputs import RequestError

    assert isinstance(err_seen["req-1"], RequestError)
    assert err_seen["req-1"].code == "numerical_corruption"
    assert "2.14748e+09" in err_seen["req-1"].message
    assert r1.sink_provisional is None and r1.sink_draft_zero is False
    assert r0.sink_provisional == 11 and r2.sink_provisional == 33



def test_scheduler_mixin_corruption_error_crosses_engine_output_decoder(monkeypatch):
    """The containment error must survive the engine-to-API-server msgpack hop:
    a corrupted request finishes with its error while the server keeps running
    (a plain string there raised msgspec.ValidationError in the output handler
    and shut the API server down)."""
    from vllm.outputs import RequestError
    from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder
    from vllm.v1.core.sched import scheduler as sched_module
    from vllm.entrypoints.serve.exception_handling.error_response import (
        create_error_response,
    )
    from vllm.exceptions import GenerationError

    messages = []
    monkeypatch.setattr(
        sched_module.logger, "error", lambda fmt, *args: messages.append(fmt % args)
    )

    class DummyScheduler(SparkSchedulerMixin):
        def __init__(self):
            self.requests = {}
            self.grammar_compile_error_reqs = {}
            self.errors = None

        def update_from_output(self, scheduler_output, model_runner_output):
            self.errors = dict(self.grammar_compile_error_reqs)
            return "ok"

    sched = DummyScheduler()
    sched.requests = {
        "req-1": SimpleNamespace(
            request_id="req-1",
            num_output_tokens=568,
            num_stale_output_tokens=0,
            sink_provisional=None,
            sink_provisional_logprobs=None,
            sink_draft_zero=False,
            is_finished=lambda: False,
        )
    }
    mro = SimpleNamespace(
        req_ids=["req-1"],
        sampled_token_ids=[[7]],
        sink_events={
            "req-1": SinkEvent(
                SinkOutcome.CORRUPTED, SinkRow.DRAFT_ZERO, 0, -1, value=2147483647, value_row=0
            )
        },
    )
    assert sched.update_from_output(SimpleNamespace(num_scheduled_tokens={"req-1": 6}), mro) == "ok"

    error = sched.errors["req-1"]
    frames = MsgpackEncoder().encode(
        EngineCoreOutputs(
            outputs=[
                EngineCoreOutput(
                    request_id="req-1",
                    new_token_ids=[],
                    finish_reason=FinishReason.ERROR,
                    error=error,
                )
            ]
        )
    )
    decoded = MsgpackDecoder(EngineCoreOutputs).decode(frames)
    assert decoded.outputs[0].finish_reason == FinishReason.ERROR
    assert decoded.outputs[0].error == error
    exposed = decoded.outputs[0].error.to_exception()
    assert isinstance(exposed, GenerationError)
    response = create_error_response(exposed).error
    assert response.code == 500
    message = response.message
    assert "during decode" in message and "output position 568 " in message
    assert "at row 0" in message and "scheduled_tokens=6" in message
    assert "req-1" not in message and "batch_requests" not in message
    incident = message.split("incident=")[1].split()[0]
    assert len(incident) == 16 and int(incident, 16) >= 0
    assert any(
        f"incident={incident}" in msg and "batch_requests=1" in msg
        for msg in messages
    )
    streamed = create_error_response(
        str(exposed), err_type="InternalServerError", status_code=exposed.status_code
    )
    assert streamed.error.message == message


def test_late_admission_skips_non_final_loop_passes():
    """LayerProgress must skip event.record() while _skip_late_admission_record
    is set on an intermediate recurrent-depth pass."""
    records = []

    class FakeEvent:
        def record(self):
            records.append(1)

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(4)])
    progress = LayerProgress(model, layer=2, event_factory=FakeEvent)

    model.layers[2]._skip_late_admission_record = True
    _ = model.layers[2](torch.zeros(1))
    assert len(records) == 0

    model.layers[2]._skip_late_admission_record = False
    _ = model.layers[2](torch.zeros(1))
    assert len(records) == 1
    del progress


def test_release_contiguous_cuda_pool_survives_sticky_cuda_error(monkeypatch):
    """_release_contiguous_cuda_pool must not raise during worker.shutdown()
    when a prior device-side assert poisoned the CUDA context."""

    class DummyWorker(SparkWorkerMixin):
        pass

    worker = DummyWorker()
    worker.device = torch.device("cuda:0")
    worker._contiguous_pool_anchor = object()
    worker._contiguous_pool_bytes = 256 * 1024**2
    worker._contiguous_pool_range = (0x1000, 0x2000)
    worker._contiguous_pool_front_clean = True
    worker._contiguous_pool_finalized = False
    direct_loader.set_preallocated_cuda_pool_bytes(256 * 1024**2)

    monkeypatch.setattr(
        worker,
        "_cuda_context_has_sticky_error",
        lambda: False,
    )

    def boom_evacuate(*_args, **_kwargs):
        raise RuntimeError(
            "CUDA error: device-side assert triggered\nSticky error detected"
        )

    monkeypatch.setattr(worker, "_evacuate_tensors_in_pool_range", boom_evacuate)
    worker._release_contiguous_cuda_pool()

    assert worker._contiguous_pool_anchor is None
    assert worker._contiguous_pool_bytes == 0
    assert worker._contiguous_pool_range == (0, 0)
    assert worker._contiguous_pool_finalized is True
    assert direct_loader._PREALLOCATED_CUDA_POOL_BYTES == 0
