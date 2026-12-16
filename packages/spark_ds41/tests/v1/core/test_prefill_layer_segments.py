# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layer-boundary prefill preemption: scheduler, KVCacheManager, EngineCore,
and runner/late-admission seams."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future
from contextlib import nullcontext
from dataclasses import dataclass
import functools
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from spark_ds41.runner.mixin import SparkModelRunnerMixin
from spark_ds41.worker.late_admission import LayerProgress, StepReachedLayer

pytestmark = pytest.mark.cpu_test


@dataclass(frozen=True, slots=True)
class _FakeSegConfig:
    enabled: bool = True
    min_tokens: int = 512
    boundaries: tuple[int, ...] = (2, 8, 14, 20)
    max_interleave_steps: int = 2


_OPT_CONFIG = {
    "architectures": ["OPTForCausalLM"],
    "model_type": "opt",
    "hidden_size": 768,
    "num_attention_heads": 12,
    "num_hidden_layers": 40,
    "ffn_dim": 3072,
    "max_position_embeddings": 8192,
    "vocab_size": 50272,
    "word_embed_proj_dim": 768,
    "torch_dtype": "float16",
    "do_layer_norm_before": True,
    "pad_token_id": 1,
    "bos_token_id": 2,
    "eos_token_id": 2,
}

BUDGET = 1024
SEQS = 16
THRESHOLD = BUDGET - SEQS


def _make_scheduler(
    monkeypatch,
    tmp_path,
    *,
    seg_cfg: _FakeSegConfig | None = None,
    prefill_yield: str = "short",
    async_scheduling: bool = False,
    num_blocks: int = 256,
    block_size: int = 16,
    enable_prefix_caching: bool = True,
    ced_model: bool = False,
    pp_size: int = 1,
):
    utils = pytest.importorskip("tests.v1.core.utils")
    monkeypatch.setattr(
        utils,
        "SchedulerConfig",
        functools.partial(
            utils.SchedulerConfig,
            align_prefill_chunks=True,
            prefill_yield=prefill_yield,
            prefill_yield_limit_s=10.0,
            async_scheduling=async_scheduling,
        ),
    )
    (tmp_path / "config.json").write_text(json.dumps(_OPT_CONFIG))
    scheduler = utils.create_scheduler(
        model=str(tmp_path),
        max_num_seqs=SEQS,
        max_num_batched_tokens=BUDGET,
        long_prefill_token_threshold=THRESHOLD,
        max_model_len=8192,
        num_blocks=num_blocks,
        block_size=block_size,
        enable_prefix_caching=enable_prefix_caching,
        async_scheduling=async_scheduling,
        skip_tokenizer_init=True,
    )
    scheduler.sink_rejection = False
    if seg_cfg is not None:
        scheduler._prefill_segments_cfg = seg_cfg
    if ced_model:
        hf_cfg = scheduler.vllm_config.model_config.hf_config
        hf_cfg.compress_ratios = [4] * 20 + [1] * 20
        hf_cfg.kv_source_layer_ids = [0, 20]
    if pp_size != 1:
        scheduler.parallel_config.pipeline_parallel_size = pp_size
    return utils, scheduler


def _make_req(utils, req_id: str, num_tokens: int, *, token_offset: int = 10):
    (req,) = utils.create_requests(
        num_requests=1, num_tokens=num_tokens, req_ids=[req_id]
    )
    # Give deterministic distinct token IDs so prefix-cache tests can probe
    # exact token prefixes cleanly.
    tokens = [token_offset + (i % 97) for i in range(num_tokens)]
    req.prompt_token_ids = list(tokens)
    req._all_token_ids = list(tokens)
    req.block_hashes.clear()
    if hasattr(req, "update_block_hashes"):
        req.update_block_hashes()
    return req


def _complete_step(scheduler, output, sampled_token: int = 5):
    from vllm.v1.outputs import ModelRunnerOutput

    if not output.prefill_segment_final:
        return {}
    req_ids = list(output.num_scheduled_tokens)
    sampled = []
    for rid in req_ids:
        req = scheduler.requests.get(rid)
        if req is not None and not req.is_prefill_chunk:
            sampled.append([sampled_token])
        else:
            sampled.append([])
    return scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=sampled,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )


def test_solo_long_prefill_runs_unsegmented_and_concurrent_steps_through_segments(
    monkeypatch, tmp_path
):
    seg_cfg = _FakeSegConfig(
        enabled=True,
        min_tokens=512,
        boundaries=(2, 8, 14, 20),
        max_interleave_steps=2,
    )
    utils, scheduler = _make_scheduler(
        monkeypatch,
        tmp_path,
        seg_cfg=seg_cfg,
        async_scheduling=True,
        ced_model=True,
    )
    # Truly solo request: zero concurrent work -> runs unsegmented (0 cuts).
    solo = _make_req(utils, "solo", 2000, token_offset=10)
    solo.max_tokens = 1
    scheduler.add_request(solo)
    s1 = scheduler.schedule()
    assert dict(s1.num_scheduled_tokens) == {"solo": THRESHOLD}
    assert s1.prefill_layer_segment is None
    assert s1.prefill_segment_final is True
    _complete_step(scheduler, s1)
    s2 = scheduler.schedule()
    assert dict(s2.num_scheduled_tokens) == {"solo": 2000 - THRESHOLD}
    assert s2.prefill_layer_segment is None
    assert s2.prefill_segment_final is True
    _complete_step(scheduler, s2)
    assert solo.is_finished()

    # With another request waiting, long prefill steps through encoder_only
    # and prompt-final full segments with deferred prefix-cache sealing.
    req = _make_req(utils, "long", 2000, token_offset=100)
    req.max_tokens = 16
    waiting_peer = _make_req(utils, "peer", 2000, token_offset=5000)
    waiting_peer.max_tokens = 16
    scheduler.add_request(req)
    scheduler.add_request(waiting_peer)

    # Chunk 1: 1008 tokens (< 2000 - 128) -> encoder_only segments ending at L21
    # (1-layer trailing tail [20, 21) coalesced into [14, 21)).
    chunk1_expected = [(0, 2), (2, 8), (8, 14), (14, 21)]
    for idx, expected_seg in enumerate(chunk1_expected):
        out = scheduler.schedule()
        is_final = idx == len(chunk1_expected) - 1
        assert dict(out.num_scheduled_tokens) == {"long": THRESHOLD}
        assert out.prefill_layer_segment == expected_seg
        assert out.prefill_segment_final is is_final
        if idx == 0:
            assert [r.req_id for r in out.scheduled_new_reqs] == ["long"]
            assert out.scheduled_cached_reqs.req_ids == []
        else:
            assert out.scheduled_new_reqs == []
            assert out.scheduled_cached_reqs.req_ids == ["long"]
            assert out.scheduled_cached_reqs.new_block_ids == [None]
            assert out.scheduled_cached_reqs.num_computed_tokens == [0]
        if not is_final:
            assert out.skip_drafts is True
            assert req.num_computed_tokens == 0
            assert req.num_output_placeholders == 0
            # Prefix cache must NOT contain unsealed blocks from the paused chunk.
            probe = _make_req(utils, f"probe_c1_{idx}", 2000, token_offset=100)
            assert scheduler.kv_cache_manager.get_computed_blocks(probe)[1] == 0
        else:
            assert req.num_computed_tokens == THRESHOLD
            assert req.is_prefill_chunk is True
            assert req.num_output_placeholders == 0
            # Final segment sealed chunk 1's blocks into the prefix cache.
            probe = _make_req(utils, "probe_c1_done", 2000, token_offset=100)
            assert scheduler.kv_cache_manager.get_computed_blocks(probe)[1] == THRESHOLD
            _complete_step(scheduler, out)

    # Chunk 2: remaining 992 tokens (prompt-final) -> full segments ending at L40.
    rem = 2000 - THRESHOLD
    chunk2_expected = [(0, 2), (2, 8), (8, 14), (14, 20), (20, 40)]
    for idx, expected_seg in enumerate(chunk2_expected):
        out = scheduler.schedule()
        is_final = idx == len(chunk2_expected) - 1
        assert dict(out.num_scheduled_tokens) == {"long": rem}
        assert out.prefill_layer_segment == expected_seg
        assert out.prefill_segment_final is is_final
        assert out.scheduled_new_reqs == []
        assert out.scheduled_cached_reqs.req_ids == ["long"]
        assert out.scheduled_cached_reqs.num_computed_tokens == [THRESHOLD]
        if idx > 0:
            assert out.scheduled_cached_reqs.new_block_ids == [None]
        if not is_final:
            assert req.num_computed_tokens == THRESHOLD
            assert req.num_output_placeholders == 0
        else:
            assert req.num_computed_tokens == 2000
            assert req.is_prefill_chunk is False
            assert req.num_output_placeholders >= 1
            _complete_step(scheduler, out)


def test_intervening_decode_steps_and_unhashed_kv_between_segments(
    monkeypatch, tmp_path
):
    seg_cfg = _FakeSegConfig(
        enabled=True,
        min_tokens=512,
        boundaries=(2, 8, 14, 20),
        max_interleave_steps=2,
    )
    utils, scheduler = _make_scheduler(
        monkeypatch, tmp_path, seg_cfg=seg_cfg, prefill_yield="short"
    )
    dec = _make_req(utils, "dec", 32, token_offset=1)
    dec.max_tokens = 100
    scheduler.add_request(dec)
    out = scheduler.schedule()
    assert dict(out.num_scheduled_tokens) == {"dec": 32}
    assert out.prefill_layer_segment is None
    _complete_step(scheduler, out)

    long_req = _make_req(utils, "long", 800, token_offset=200)
    long_req.max_tokens = 16
    scheduler.add_request(long_req)

    # First two steps let the active decode run cleanly without mixing the long
    # prefill into its step (max_interleave_steps = 2).
    for _ in range(2):
        step = scheduler.schedule()
        assert dict(step.num_scheduled_tokens) == {"dec": 1}
        assert step.prefill_layer_segment is None
        assert step.prefill_segment_final is True
        _complete_step(scheduler, step)

    # Next step starts segment 0 of `long` as a pure prefill step.
    seg0 = scheduler.schedule()
    assert dict(seg0.num_scheduled_tokens) == {"long": 800}
    assert seg0.prefill_layer_segment == (0, 2)
    assert seg0.prefill_segment_final is False
    assert scheduler._paused_prefill is not None

    # Probe sees zero prefix cache hit while `long` is paused.
    probe_paused = _make_req(utils, "probe_paused", 800, token_offset=200)
    assert scheduler.kv_cache_manager.get_computed_blocks(probe_paused)[1] == 0

    # Between segments, `dec` gets up to max_interleave_steps=2 pure decode steps,
    # then `long` resumes segment 1 -> no starvation!
    seen_segments = [(0, 2)]
    decode_runs_between = []
    cur_decodes = 0
    for _ in range(30):
        step = scheduler.schedule()
        if step.prefill_layer_segment is not None:
            assert dict(step.num_scheduled_tokens) == {"long": 800}
            decode_runs_between.append(cur_decodes)
            cur_decodes = 0
            seen_segments.append(step.prefill_layer_segment)
            if step.prefill_segment_final:
                _complete_step(scheduler, step)
                break
        else:
            assert "long" not in step.num_scheduled_tokens
            assert step.num_scheduled_tokens == {"dec": 1}
            assert step.prefill_segment_final is True
            cur_decodes += 1
            _complete_step(scheduler, step)

    assert seen_segments == [(0, 2), (2, 8), (8, 14), (14, 20), (20, 40)]
    assert decode_runs_between == [2, 2, 2, 2]

    # After the final segment completes, the probe hits the sealed prefix cache.
    probe_done = _make_req(utils, "probe_done", 800, token_offset=200)
    assert scheduler.kv_cache_manager.get_computed_blocks(probe_done)[1] > 0


def test_newly_arrived_short_prompt_preempts_before_next_segment(
    monkeypatch, tmp_path
):
    seg_cfg = _FakeSegConfig(
        enabled=True,
        min_tokens=512,
        boundaries=(2, 5, 8, 11, 14, 17, 20),
        max_interleave_steps=1,
    )
    utils, scheduler = _make_scheduler(monkeypatch, tmp_path, seg_cfg=seg_cfg)
    dec = _make_req(utils, "dec", 32, token_offset=10)
    dec.max_tokens = 50
    scheduler.add_request(dec)
    _complete_step(scheduler, scheduler.schedule())

    long_req = _make_req(utils, "long", 800, token_offset=300)
    long_req.max_tokens = 8
    scheduler.add_request(long_req)

    # First step defers long to let active decode run (max_interleave_steps=1).
    dec_first = scheduler.schedule()
    assert dict(dec_first.num_scheduled_tokens) == {"dec": 1}
    assert dec_first.prefill_layer_segment is None
    _complete_step(scheduler, dec_first)

    # Next step starts segment 0 of `long`.
    seg0 = scheduler.schedule()
    assert dict(seg0.num_scheduled_tokens) == {"long": 800}
    assert seg0.prefill_layer_segment == (0, 2)
    assert seg0.prefill_segment_final is False

    # Active decode uses the 1 normal interleave slot (interleaved_steps -> 1).
    inter_dec = scheduler.schedule()
    assert dict(inter_dec.num_scheduled_tokens) == {"dec": 1}
    assert inter_dec.prefill_layer_segment is None
    _complete_step(scheduler, inter_dec)
    assert scheduler._paused_prefill is not None
    assert scheduler._paused_prefill.interleaved_steps == 1

    # Now a short prompt (< min_tokens) arrives AFTER the decode slot was used:
    # short-probe priority grants 1 extra interleave step instead of making it
    # wait behind segment [2, 5).
    short_req = _make_req(utils, "short", 64, token_offset=400)
    short_req.max_tokens = 1
    scheduler.add_request(short_req)

    short_step = scheduler.schedule()
    assert short_step.num_scheduled_tokens.get("short") == 64
    assert "long" not in short_step.num_scheduled_tokens
    assert short_step.prefill_layer_segment is None
    assert short_step.prefill_segment_final is True
    _complete_step(scheduler, short_step)
    assert short_req.is_finished()
    assert scheduler._paused_prefill.interleaved_steps == 2

    # Next step MUST resume `long` at segment [2, 5) (bounded, zero starvation),
    # even if another short prompt arrives immediately.
    short_req2 = _make_req(utils, "short2", 64, token_offset=464)
    short_req2.max_tokens = 1
    scheduler.add_request(short_req2)
    seg1 = scheduler.schedule()
    assert dict(seg1.num_scheduled_tokens) == {"long": 800}
    assert seg1.prefill_layer_segment == (2, 5)
    assert seg1.prefill_segment_final is False


def test_abort_of_paused_prefill_clears_state_and_avoids_cache_pollution(
    monkeypatch, tmp_path
):
    from vllm.v1.request import RequestStatus

    seg_cfg = _FakeSegConfig(
        enabled=True,
        min_tokens=512,
        boundaries=(2, 8, 14, 20),
        max_interleave_steps=2,
    )
    utils, scheduler = _make_scheduler(monkeypatch, tmp_path, seg_cfg=seg_cfg)
    long_req = _make_req(utils, "long", 800, token_offset=500)
    peer_req = _make_req(utils, "peer_long", 800, token_offset=1500)
    scheduler.add_request(long_req)
    scheduler.add_request(peer_req)

    seg0 = scheduler.schedule()
    assert seg0.prefill_layer_segment == (0, 2)
    assert seg0.prefill_segment_final is False
    assert scheduler._paused_prefill is not None

    scheduler.finish_requests(["long", "peer_long"], RequestStatus.FINISHED_ABORTED)
    assert scheduler._paused_prefill is None

    cleanup = scheduler.schedule()
    assert "long" in cleanup.finished_req_ids
    assert cleanup.total_num_scheduled_tokens == 0

    # Identical follow-up request must not hit any partially written blocks.
    probe = _make_req(utils, "probe", 800, token_offset=500)
    assert scheduler.kv_cache_manager.get_computed_blocks(probe)[1] == 0


def test_preemption_prefers_non_paused_victim_and_cleans_up_paused_when_forced(
    monkeypatch, tmp_path
):
    from vllm.v1.request import RequestStatus

    seg_cfg = _FakeSegConfig(
        enabled=True,
        min_tokens=64,
        boundaries=(2, 8, 14, 20),
        max_interleave_steps=4,
    )
    # Tight KV pool: 16-token blocks, 8 blocks total (block 0 is null -> 7 usable).
    utils, scheduler = _make_scheduler(
        monkeypatch,
        tmp_path,
        seg_cfg=seg_cfg,
        num_blocks=8,
        block_size=16,
        prefill_yield="off",
    )
    # Admit two small decodes (1 block each = 2 blocks) + one paused prefill
    # (5 blocks = 80 tokens -> uses all 7 usable blocks).
    d1 = _make_req(utils, "d1", 16, token_offset=10)
    d1.max_tokens = 100
    d2 = _make_req(utils, "d2", 16, token_offset=20)
    d2.max_tokens = 100
    scheduler.add_request(d1)
    scheduler.add_request(d2)
    init_step = scheduler.schedule()
    assert set(init_step.num_scheduled_tokens) == {"d1", "d2"}
    _complete_step(scheduler, init_step)

    # Start paused prefill after deferral window expires.
    long_req = _make_req(utils, "long", 80, token_offset=600)
    long_req.max_tokens = 16
    scheduler.add_request(long_req)
    scheduler._prefill_segment_defer_steps = seg_cfg.max_interleave_steps
    seg0 = scheduler.schedule()
    assert dict(seg0.num_scheduled_tokens) == {"long": 80}
    assert seg0.prefill_layer_segment == (0, 2)
    assert scheduler._paused_prefill is not None

    # Running order is [d1, d2, long]: victim selector must pick non-paused d2
    # ahead of paused `long`!
    assert scheduler._spark_select_preemption_victim(d1) is d2

    # Next interleaved step: d1 crosses block boundary (16 -> 17 tokens) and
    # needs a 2nd block; d2 is preempted first so `long` stays paused!
    inter1 = scheduler.schedule()
    assert "d1" in inter1.num_scheduled_tokens
    assert d2.status == RequestStatus.PREEMPTED
    assert scheduler._paused_prefill is not None
    assert scheduler._paused_prefill.req_id == "long"
    _complete_step(scheduler, inter1)

    # Now only [d1 (2 blocks), long (5 blocks)] = all 7 blocks are running.
    # Advance d1 to token 32 (filling its 2nd block) while keeping `long`
    # paused so d1's next token (pos 32 -> 33) requires a 3rd block -> ONLY
    # victim left is `long`, which must be preempted cleanly!
    while d1.num_computed_tokens < 32:
        assert scheduler._paused_prefill is not None
        scheduler._paused_prefill.interleaved_steps = 0
        s = scheduler.schedule()
        assert s.prefill_layer_segment is None
        assert "d1" in s.num_scheduled_tokens
        _complete_step(scheduler, s)

    assert scheduler._paused_prefill is not None
    scheduler._paused_prefill.interleaved_steps = 0
    # Force d1 to need a 3rd block (pos 32 -> 33): `long` must be preempted.
    s_preempt = scheduler.schedule()
    assert scheduler._paused_prefill is None
    assert "long" in s_preempt.finished_req_ids
    assert s_preempt.preempted_req_ids is not None
    assert "long" in s_preempt.preempted_req_ids
    assert long_req.status == RequestStatus.PREEMPTED
    # Zero prefix-cache pollution for `long`'s aborted chunk.
    probe = _make_req(utils, "probe_preempt", 80, token_offset=600)
    assert scheduler.kv_cache_manager.get_computed_blocks(probe)[1] == 0


def test_disabled_or_pp_gt_1_preserves_normal_scheduler_behavior(
    monkeypatch, tmp_path
):
    # Case 1: enabled=False
    off_dir = tmp_path / "off"
    off_dir.mkdir(exist_ok=True)
    utils, sched_off = _make_scheduler(
        monkeypatch,
        off_dir,
        seg_cfg=_FakeSegConfig(enabled=False, min_tokens=512),
    )
    req = _make_req(utils, "long", 800, token_offset=700)
    sched_off.add_request(req)
    out = sched_off.schedule()
    assert dict(out.num_scheduled_tokens) == {"long": 800}
    assert out.prefill_layer_segment is None
    assert out.prefill_segment_final is True
    assert req.num_computed_tokens == 800

    # Case 2: enabled=True but pp_size=2 -> automatically disabled
    pp2_dir = tmp_path / "pp2"
    pp2_dir.mkdir(exist_ok=True)
    utils, sched_pp = _make_scheduler(
        monkeypatch,
        pp2_dir,
        seg_cfg=_FakeSegConfig(enabled=True, min_tokens=512),
        pp_size=2,
    )
    req_pp = _make_req(utils, "long_pp", 800, token_offset=710)
    sched_pp.add_request(req_pp)
    out_pp = sched_pp.schedule()
    assert dict(out_pp.num_scheduled_tokens) == {"long_pp": 800}
    assert out_pp.prefill_layer_segment is None
    assert out_pp.prefill_segment_final is True
    assert req_pp.num_computed_tokens == 800


def test_engine_core_step_with_batch_queue_skips_sampling_for_non_final_segments(
    monkeypatch, tmp_path
):
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.outputs import ModelRunnerOutput

    seg_cfg = _FakeSegConfig(
        enabled=True,
        min_tokens=512,
        boundaries=(2, 8, 14, 20),
        max_interleave_steps=2,
    )
    utils, scheduler = _make_scheduler(
        monkeypatch,
        tmp_path,
        seg_cfg=seg_cfg,
        async_scheduling=True,
    )

    events: list[tuple] = []
    arrivals: list = []

    class _RecordingExecutor:
        def __init__(self) -> None:
            self.last_output = None

        def execute_model(self, scheduler_output, non_block=False):
            events.append(
                (
                    "execute",
                    dict(scheduler_output.num_scheduled_tokens),
                    scheduler_output.prefill_layer_segment,
                    scheduler_output.prefill_segment_final,
                )
            )
            self.last_output = scheduler_output
            fut: Future = Future()
            if scheduler_output.total_num_scheduled_tokens == 0:
                from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT

                fut.set_result(EMPTY_MODEL_RUNNER_OUTPUT)
            else:
                fut.set_result(None)
            return fut

        def sample_tokens(self, grammar_output, non_block=False):
            assert self.last_output is not None
            assert self.last_output.prefill_segment_final is True
            req_ids = list(self.last_output.num_scheduled_tokens)
            events.append(("sample", req_ids))
            fut: Future = Future()
            fut.set_result(
                ModelRunnerOutput(
                    req_ids=req_ids,
                    sampled_token_ids=[[7] for _ in req_ids],
                    logprobs=None,
                    prompt_logprobs_dict={},
                    pooler_output=[],
                )
            )
            return fut

    def _admit() -> None:
        while arrivals:
            scheduler.add_request(arrivals.pop(0))

    engine = object.__new__(EngineCore)
    engine.scheduler = scheduler
    engine.model_executor = _RecordingExecutor()
    engine.batch_queue_size = 2
    engine.batch_queue = deque(maxlen=2)
    engine.late_admission = True
    engine.is_ec_consumer = True
    engine.is_pooling_model = False
    engine.check_for_draft_tokens = False
    engine._should_throttle_prefills = Mock(return_value=False)
    engine.log_error_detail = lambda _: nullcontext()
    engine.deferred_step = None
    engine._pending_segment_exec = None
    engine.collect_stats = False
    engine.is_mm_encoder_only = False
    engine.num_executed_steps = 0
    engine._process_aborts_queue = Mock()
    engine._attach_iteration_details = Mock()
    engine._untimed_iteration_details = lambda *_: None
    engine._attach_weight_version = Mock()
    engine._admit_arrivals = _admit

    long_req = _make_req(utils, "long", 800, token_offset=800)
    long_req.max_tokens = 1
    scheduler.add_request(long_req)
    monkeypatch.setattr(
        scheduler,
        "_spark_has_concurrent_work_for_segments",
        lambda *a, **kw: True,
    )

    # Step 1: launches segment (0, 2), stores _pending_segment_exec, no sample!
    outputs, executed = engine.step_with_batch_queue()
    assert outputs is None and executed is True
    assert engine._pending_segment_exec is not None
    assert len(engine.batch_queue) == 0

    # Short prompt arrives while segment (0, 2) is running on the GPU!
    short_req = _make_req(utils, "short", 32, token_offset=810)
    short_req.max_tokens = 1
    arrivals.append(short_req)

    # Drive until everything finishes.
    finished_ids: set[str] = set()
    for _ in range(30):
        if (
            not scheduler.has_requests()
            and not engine.batch_queue
            and engine._pending_segment_exec is None
        ):
            break
        outs, _ = engine.step_with_batch_queue()
        for eco in (outs or {}).values():
            for o in eco.outputs:
                if o.finish_reason is not None:
                    finished_ids.add(o.request_id)

    assert finished_ids == {"short", "long"}
    # Short prompt must execute right after segment (0, 2), before segment (2, 8)!
    exec_events = [e for e in events if e[0] == "execute" and e[1]]
    assert exec_events[0] == ("execute", {"long": 800}, (0, 2), False)
    assert exec_events[1] == ("execute", {"short": 32}, None, True)
    # Only final steps (short + final segment of long) ever called sample_tokens.
    sample_events = [e for e in events if e[0] == "sample"]
    assert sample_events == [("sample", ["short"]), ("sample", ["long"])]


def test_layer_progress_segment_end_and_runner_mixin_hooks():
    import torch
    from torch import nn

    class _FakeEvent:
        def __init__(self) -> None:
            self.records = 0
            self.synced = 0

        def record(self) -> None:
            self.records += 1

        def synchronize(self) -> None:
            self.synced += 1

    class _TinyLayer(nn.Module):
        def forward(self, x):
            return x

    class _TinyModel(nn.Module):
        def __init__(self, num_layers: int = 10) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_TinyLayer() for _ in range(num_layers)])
            self.segment_calls: list[tuple[str, tuple[int, int], bool]] = []
            self.cleared: list[set[str]] = []

        def set_prefill_layer_segment(self, req_id, segment, *, is_final: bool):
            self.segment_calls.append((req_id, segment, is_final))

        def clear_paused_prefill(self, req_ids):
            self.cleared.append(set(req_ids))

    model = _TinyModel(num_layers=10)
    lp = LayerProgress(model, layer=7, event_factory=_FakeEvent)

    # Non-final segment (0, 2) never reaches layer 7; record_segment_end fires
    # the event cleanly so StepReachedLayer.get_output() synchronizes once.
    lp._suppress_hook = True
    try:
        x = torch.zeros(1)
        for layer in model.layers[0:2]:
            x = layer(x)
    finally:
        lp._suppress_hook = False
    assert lp.event.records == 0
    assert lp._segment_event.records == 0
    lp.record_segment_end()
    assert lp.event.records == 0
    assert lp._segment_event.records == 1
    reply = lp.segment_reply()
    assert isinstance(reply, StepReachedLayer)
    assert reply.get_output() is None
    assert lp._segment_event.synced == 1
    assert lp.event.synced == 0

    # Verify SparkModelRunnerMixin helpers forward cleanly to model methods.
    runner = object.__new__(SparkModelRunnerMixin)
    runner.model = model
    sched_out = SimpleNamespace(
        prefill_layer_segment=(2, 8),
        prefill_segment_final=False,
        num_scheduled_tokens={"req-1": 2048},
    )
    assert runner._spark_begin_prefill_layer_segment(sched_out) is True
    assert model.segment_calls == [("req-1", (2, 8), False)]

    runner._spark_clear_paused_prefill({"req-1", "req-2"})
    assert model.cleared == [{"req-1", "req-2"}]


def test_encoder_only_coalesces_one_layer_trailing_tail(monkeypatch, tmp_path):
    """Any boundary leaving a 1-layer trailing tail (effective_end - b <= 1) is
    dropped: encoder_only coalesces [14, 20) + [20, 21) into [14, 21) while
    prompt-final chunks still split at 20 into [14, 20) + [20, 40)."""
    seg_cfg = _FakeSegConfig(
        enabled=True,
        min_tokens=512,
        boundaries=(2, 8, 14, 20),
        max_interleave_steps=2,
    )
    utils, scheduler = _make_scheduler(
        monkeypatch, tmp_path, seg_cfg=seg_cfg, ced_model=True
    )
    req = _make_req(utils, "long-coal", 2000, token_offset=50)

    # Non-final encoder_only chunk (final_end=21): boundary 20 dropped -> 4 segments.
    is_enc, segs_enc = scheduler._compute_prefill_segments(req, 0, THRESHOLD)
    assert is_enc is True
    assert segs_enc == ((0, 2), (2, 8), (8, 14), (14, 21))

    # Prompt-final full chunk (final_end=40): boundary 20 kept -> 5 segments.
    is_enc_final, segs_final = scheduler._compute_prefill_segments(
        req, THRESHOLD, 2000 - THRESHOLD
    )
    assert is_enc_final is False
    assert segs_final == ((0, 2), (2, 8), (8, 14), (14, 20), (20, 40))

    # Single boundary at 20 on encoder_only -> coalesces away completely (unsegmented).
    scheduler._prefill_segments_cfg = _FakeSegConfig(
        enabled=True, min_tokens=512, boundaries=(20,), max_interleave_steps=2
    )
    is_enc_single, segs_single = scheduler._compute_prefill_segments(
        req, 0, THRESHOLD
    )
    assert is_enc_single is True
    assert segs_single == ()

    # Trailing boundary at 39 on a 40-layer full chunk (40 - 39 <= 1) is also dropped.
    scheduler._prefill_segments_cfg = _FakeSegConfig(
        enabled=True, min_tokens=512, boundaries=(14, 39), max_interleave_steps=2
    )
    is_enc_39, segs_39 = scheduler._compute_prefill_segments(
        req, THRESHOLD, 2000 - THRESHOLD
    )
    assert is_enc_39 is False
    assert segs_39 == ((0, 14), (14, 40))


def test_engine_core_skips_late_admission_wait_when_resuming_paused_prefill(
    monkeypatch, tmp_path
):
    """After an interleaved decode fills max_interleave_steps with no waiting
    short prompt, EngineCore dispatches the resumed prefill segment immediately
    behind the in-flight decode without waiting on the decode's late-admission
    future (eliminating the decode->prefill GPU return bubble)."""
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.outputs import ModelRunnerOutput

    seg_cfg = _FakeSegConfig(
        enabled=True,
        min_tokens=512,
        boundaries=(2, 5, 8, 14, 20),
        max_interleave_steps=1,
    )
    utils, scheduler = _make_scheduler(
        monkeypatch, tmp_path, seg_cfg=seg_cfg, async_scheduling=True
    )

    decode_exec_result_calls = 0

    class _TrackedFuture(Future):
        def result(self, timeout=None):
            nonlocal decode_exec_result_calls
            decode_exec_result_calls += 1
            return super().result(timeout=timeout)

    dispatched: list[tuple] = []

    class _Exec:
        def __init__(self) -> None:
            self.last_output = None

        def execute_model(self, scheduler_output, non_block=False):
            dispatched.append(
                (
                    dict(scheduler_output.num_scheduled_tokens),
                    scheduler_output.prefill_layer_segment,
                    scheduler_output.prefill_segment_final,
                )
            )
            self.last_output = scheduler_output
            fut: Future = (
                _TrackedFuture()
                if scheduler_output.prefill_layer_segment is None
                else Future()
            )
            fut.set_result(None)
            return fut

        def sample_tokens(self, grammar_output, non_block=False):
            assert self.last_output is not None
            req_ids = list(self.last_output.num_scheduled_tokens)
            fut: Future = Future()
            fut.set_result(
                ModelRunnerOutput(
                    req_ids=req_ids,
                    sampled_token_ids=[[7] for _ in req_ids],
                    logprobs=None,
                    prompt_logprobs_dict={},
                    pooler_output=[],
                )
            )
            return fut

    engine = object.__new__(EngineCore)
    engine.scheduler = scheduler
    engine.model_executor = _Exec()
    engine.batch_queue_size = 2
    engine.batch_queue = deque(maxlen=2)
    engine.late_admission = True
    engine.is_ec_consumer = True
    engine.is_pooling_model = False
    engine.check_for_draft_tokens = False
    engine._should_throttle_prefills = Mock(return_value=False)
    engine.log_error_detail = lambda _: nullcontext()
    engine.deferred_step = None
    engine._pending_segment_exec = None
    engine.collect_stats = False
    engine.is_mm_encoder_only = False
    engine.num_executed_steps = 0
    engine._process_aborts_queue = Mock()
    engine._attach_iteration_details = Mock()
    engine._untimed_iteration_details = lambda *_: None
    engine._attach_weight_version = Mock()
    engine._admit_arrivals = Mock()

    # Prime an active decode request.
    dec = _make_req(utils, "dec", 32, token_offset=10)
    dec.max_tokens = 20
    scheduler.add_request(dec)
    _complete_step(scheduler, scheduler.schedule())

    # Add a long prefill and advance past the initial deferral step.
    long_req = _make_req(utils, "long", 800, token_offset=300)
    long_req.max_tokens = 4
    scheduler.add_request(long_req)
    scheduler._prefill_segment_defer_steps = 1

    # Call 1: launch segment (0, 2).
    engine.step_with_batch_queue()
    assert dispatched[-1] == ({"long": 800}, (0, 2), False)
    assert scheduler._spark_ready_to_resume_paused_prefill() is False

    # Call 2: wait for segment (0, 2) wakeup and launch interleaved decode.
    engine.step_with_batch_queue()
    assert dispatched[-1] == ({"dec": 1}, None, True)
    assert len(engine.batch_queue) == 1
    assert scheduler._spark_ready_to_resume_paused_prefill() is True

    # Call 3: must dispatch resumed segment (2, 5) WITHOUT calling
    # decode_exec_future.result() (no late_admission wait on the decode)!
    decode_exec_result_calls = 0
    engine.step_with_batch_queue()
    assert dispatched[-1] == ({"long": 800}, (2, 5), False)
    assert decode_exec_result_calls == 0
