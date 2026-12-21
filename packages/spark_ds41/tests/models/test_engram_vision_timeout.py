# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for Engram reader gather-timeout handling across vision steps.

Verifies that:
1. Vision embedding work (``prepare_inputs_embeds``) and multimodal request
   admission drains do not charge elapsed time against ``EngramDiskRows``'s
   inter-step gather liveness bound (``ids_timeout_s``).
2. A genuinely hung GPU gather during normal forward execution (timeout not
   suspended) still fails closed within ``ids_timeout_s``.
"""

from __future__ import annotations

import os
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spark_ds41.engram_rows.rows import EngramDiskRows
from spark_ds41.model.model_state import DeepseekV41ModelState
from vllm.v1.worker.gpu.model_states.default import DefaultModelState


def _make_dummy_model(disk_rows):
    layer = SimpleNamespace(
        engram=SimpleNamespace(
            layer_hash_index=0,
            embed_tokens=SimpleNamespace(disk_rows=disk_rows),
        )
    )
    return SimpleNamespace(
        start_layer=0,
        end_layer=1,
        layers=[layer],
        prepare_disk_engram=lambda *args, **kwargs: None,
        prepare_dummy_engram=lambda *args, **kwargs: None,
    )


def test_prepare_inputs_embeds_suspends_timeout_and_syncs_for_vision(monkeypatch):
    """Vision steps pause/resume all disk Engram readers around
    ``prepare_inputs_embeds`` and synchronize the CUDA stream before returning;
    text-only steps (empty ``scheduled_encoder_inputs``) skip both."""
    events: list[str] = []

    class RecordingReader:
        def pause_timeout(self):
            events.append("pause")

        def resume_timeout(self):
            events.append("resume")

    class FakeStream:
        def synchronize(self):
            events.append("sync")

    state = DeepseekV41ModelState.__new__(DeepseekV41ModelState)
    state.disk_engram_models = (_make_dummy_model(RecordingReader()),)
    state.ced_state = None
    state.model = state.disk_engram_models[0]
    state.device = torch.device("cpu")

    def fake_super_embeds(self, scheduled_encoder_inputs, input_batch, req_states):
        events.append(f"embeds:{bool(scheduled_encoder_inputs)}")
        return "embeds-tensor"

    monkeypatch.setattr(DefaultModelState, "prepare_inputs_embeds", fake_super_embeds)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: FakeStream())

    # Empty scheduled_encoder_inputs: zero overhead, no pause or sync.
    assert state.prepare_inputs_embeds({}, None, None) == "embeds-tensor"
    assert events == ["embeds:False"]

    events.clear()
    # Non-empty scheduled_encoder_inputs: pause -> super -> sync -> resume.
    assert state.prepare_inputs_embeds({"req-0": [0, 1]}, None, None) == "embeds-tensor"
    assert events == ["pause", "embeds:True", "sync", "resume"]

    # Exceptions inside super().prepare_inputs_embeds still resume timeout.
    events.clear()

    def failing_super_embeds(self, scheduled_encoder_inputs, input_batch, req_states):
        events.append("embeds:raise")
        raise ValueError("encoder error")

    monkeypatch.setattr(DefaultModelState, "prepare_inputs_embeds", failing_super_embeds)
    with pytest.raises(ValueError, match="encoder error"):
        state.prepare_inputs_embeds({"req-0": [0]}, None, None)
    assert events == ["pause", "embeds:raise", "resume"]


def test_mm_admit_drains_before_next_step_engram_stage(monkeypatch):
    """Admitting a multimodal request triggers a one-shot stream drain before
    the following step stages Engram rows, while text-only requests do not."""
    events: list[str] = []

    class RecordingReader:
        def pause_timeout(self):
            events.append("pause")

        def resume_timeout(self):
            events.append("resume")

    class FakeStream:
        def synchronize(self):
            events.append("sync")

    model = _make_dummy_model(RecordingReader())
    model.prepare_disk_engram = lambda *args, **kwargs: events.append("stage")

    state = DeepseekV41ModelState.__new__(DeepseekV41ModelState)
    state.disk_engram_models = (model,)
    state.lookback_token_ids = torch.zeros((2, 3), dtype=torch.int32)
    state.ced_state = None
    state.steering = None
    state.steered_requests = None
    state.device = torch.device("cpu")
    state._prefill_tokens = {}
    state._host_engram_hash = None
    state._prefetched_engram_ids = None
    state._mm_admit_in_step = False
    state._mm_admit_drain_before_stage = False
    state._ced_prompt_logprobs = set()
    state._ced_prefix_start = {}
    state._ced_recovery_prompt_end = {}
    state._ced_streaming_prefix_start = None
    state._steered_req_ids = set()

    monkeypatch.setattr(DefaultModelState, "add_request", lambda *args, **kwargs: None)
    monkeypatch.setattr(DefaultModelState, "prepare_inputs", lambda *args, **kwargs: {})
    monkeypatch.setattr(state, "_prefetch_chunk0_engram", lambda *args, **kwargs: None)
    monkeypatch.setattr(state, "_early_engram_ids", lambda *args, **kwargs: None)
    monkeypatch.setattr(state, "_make_engram_prefetch", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: FakeStream())

    from spark_ds41.tilelang import lookback as lookback_mod

    monkeypatch.setattr(lookback_mod, "gather_lookback", lambda *args, **kwargs: None)

    batch = SimpleNamespace(
        input_ids=torch.zeros(4, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        idx_mapping=torch.tensor([0], dtype=torch.int32),
        has_prefill=False,
    )
    req_states = SimpleNamespace(
        num_computed_tokens=SimpleNamespace(gpu=torch.zeros(2, dtype=torch.int32)),
        all_token_ids=SimpleNamespace(gpu=torch.zeros((2, 8), dtype=torch.int32)),
    )

    # Text-only request: no drain on either step 1 or step 2.
    text_req = SimpleNamespace(
        req_id="text-0",
        prefill_token_ids=[1, 2, 3, 4],
        num_computed_tokens=0,
        prompt_len=4,
        sampling_params=None,
        mm_features=[],
    )
    state.add_request(0, text_req)
    state.prepare_inputs(batch, req_states)
    state.prepare_inputs(batch, req_states)
    assert events == ["stage", "stage"]

    # Multimodal request: step 1 stages normally; step 2 drains step 1 first;
    # step 3 returns to zero-overhead staging.
    events.clear()
    mm_req = SimpleNamespace(
        req_id="mm-0",
        prefill_token_ids=[1, 2, 3, 4],
        num_computed_tokens=0,
        prompt_len=4,
        sampling_params=None,
        mm_features=[SimpleNamespace(modality="image")],
    )
    state.add_request(1, mm_req)
    state.prepare_inputs(batch, req_states)
    state.prepare_inputs(batch, req_states)
    state.prepare_inputs(batch, req_states)
    assert events == ["stage", "pause", "sync", "resume", "stage", "stage"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="EngramDiskRows requires CUDA")
def test_engram_reader_suspend_timeout_survives_vision_pause_and_fails_closed_on_hang(
    tmp_path,
):
    """A simulated >ids_timeout_s vision-embedding pause inside
    ``suspend_timeout()`` does not trip the reader's inter-step gather timeout,
    while a genuinely hung GPU gather outside ``suspend_timeout()`` still fails
    closed with ``PHASE_FAILED``."""
    base_dir = os.environ.get("ENGRAM_ROWS_TEST_DIR", "/cache/engram-rows-test")
    try:
        os.makedirs(base_dir, exist_ok=True)
    except OSError:
        base_dir = str(tmp_path)
    w_path = os.path.join(base_dir, f"vision_timeout_w_{os.getpid()}.bin")
    s_path = os.path.join(base_dir, f"vision_timeout_s_{os.getpid()}.bin")
    table_rows = 512
    with open(w_path, "wb") as f:
        f.write(bytes(table_rows * 256))
    with open(s_path, "wb") as f:
        f.write(bytes([127]) * (table_rows * 8))

    rows = EngramDiskRows(
        device=torch.device("cuda", torch.cuda.current_device()),
        table_rows=table_rows,
        shard_start=0,
        shard_end=table_rows,
        max_lookups=24,
        ids_timeout_s=0.15,
        rows_timeout_s=1.0,
    )
    try:
        rows.add_source(w_path, 0, scale=False)
        rows.add_source(s_path, 0, scale=True)
        n = rows.native
        stream = torch.cuda.current_stream()
        ids_gpu = torch.arange(24, dtype=torch.int64, device="cuda")
        early = np.arange(24, dtype=np.int64)

        def wait_published(seq: int, limit_s: float = 2.0) -> None:
            deadline = time.monotonic() + limit_s
            while int(rows._control[n.CTRL_ROWS_SEQ]) < seq:
                assert rows.failure() is None, f"unexpected failure: {rows.failure()}"
                assert time.monotonic() < deadline, f"step {seq} was not published"
                time.sleep(0.005)

        # Step 1: published and consumed by GPU.
        rows.stage(stream, ids_gpu, 24, early=early)
        wait_published(1)
        rows._control[n.CTRL_CONSUMED_SEQ] = 1

        # Step 2: published, NOT yet gathered by GPU (simulates prior step still
        # in flight when step 3 is queued).
        rows.stage(stream, ids_gpu, 24, early=early)
        wait_published(2)

        # Suspend timeout around a simulated vision pause (> 2.5x ids_timeout_s)
        # while step 3 is actively waiting in PHASE_WAITING_CONSUMED for step 2.
        with rows.suspend_timeout():
            rows.stage(stream, ids_gpu, 24, early=early)
            deadline = time.monotonic() + 1.0
            while int(rows._control[n.CTRL_PHASE]) != 4 and time.monotonic() < deadline:
                time.sleep(0.002)
            assert int(rows._control[n.CTRL_PHASE]) == 4
            time.sleep(0.40)
            assert rows.failure() is None
            assert int(rows._control[n.CTRL_PHASE]) == 4

        # Retire step 2's gather on the GPU: step 3 must now publish cleanly.
        rows._control[n.CTRL_CONSUMED_SEQ] = 2
        wait_published(3)
        assert rows.failure() is None
        rows._control[n.CTRL_CONSUMED_SEQ] = 3

        # Step 4 published, GPU genuinely hangs and never gathers step 4.
        rows.stage(stream, ids_gpu, 24, early=early)
        wait_published(4)
        rows.stage(stream, ids_gpu, 24, early=early)

        deadline = time.monotonic() + 2.0
        while rows.failure() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        failure = rows.failure()
        assert failure is not None
        assert "the GPU never gathered the previous step's rows" in failure
        assert int(rows._control[n.CTRL_PHASE]) == 3
        with pytest.raises(RuntimeError, match="the GPU never gathered"):
            rows.raise_if_failed()
    finally:
        rows.close()
        for path in (w_path, s_path):
            if os.path.exists(path):
                os.unlink(path)
