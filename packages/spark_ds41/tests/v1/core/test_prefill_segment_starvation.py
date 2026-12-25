# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for prefill layer-segment starvation prevention (S1-S6).

Runs against the real vLLM ``Scheduler`` (via ``tests.v1.core.utils``) when
``vllm`` is installed.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import json
import time

import pytest

pytestmark = pytest.mark.cpu_test


@dataclass(frozen=True, slots=True)
class _FakeSegConfig:
    enabled: bool = True
    min_tokens: int = 512
    boundaries: tuple[int, ...] = (2, 8, 14, 20)
    max_interleave_steps: int = 4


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


def _make_scheduler(
    monkeypatch,
    tmp_path,
    *,
    seg_cfg: _FakeSegConfig | None = None,
    max_num_seqs: int = 16,
    budget: int = 2048,
    long_prefill_token_threshold: int | None = None,
    num_blocks: int = 512,
    block_size: int = 16,
):
    utils = pytest.importorskip("tests.v1.core.utils")
    monkeypatch.setattr(
        utils,
        "SchedulerConfig",
        functools.partial(
            utils.SchedulerConfig,
            align_prefill_chunks=False,
            prefill_yield="off",
            async_scheduling=False,
        ),
    )
    (tmp_path / "config.json").write_text(json.dumps(_OPT_CONFIG))
    scheduler = utils.create_scheduler(
        model=str(tmp_path),
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=budget,
        long_prefill_token_threshold=(
            budget
            if long_prefill_token_threshold is None
            else long_prefill_token_threshold
        ),
        max_model_len=8192,
        num_blocks=num_blocks,
        block_size=block_size,
        enable_prefix_caching=True,
        async_scheduling=False,
        skip_tokenizer_init=True,
    )
    scheduler.sink_rejection = False
    if seg_cfg is not None:
        scheduler._prefill_segments_cfg = seg_cfg
    return utils, scheduler


def _make_req(utils, req_id: str, num_tokens: int, *, token_offset: int = 10):
    (req,) = utils.create_requests(
        num_requests=1, num_tokens=num_tokens, req_ids=[req_id]
    )
    tokens = [token_offset + (i % 97) for i in range(num_tokens)]
    req.prompt_token_ids = list(tokens)
    req._all_token_ids = list(tokens)
    req.block_hashes.clear()
    if hasattr(req, "update_block_hashes"):
        req.update_block_hashes()
    req.max_tokens = 2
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


def test_s1_bounded_force_start_under_continuous_short_arrivals(monkeypatch, tmp_path):
    """Long prefill starts at bounded cap (8 steps) even with continuous short arrivals."""
    seg_cfg = _FakeSegConfig(min_tokens=512, max_interleave_steps=4)
    utils, scheduler = _make_scheduler(monkeypatch, tmp_path, seg_cfg=seg_cfg)
    decode_req = _make_req(utils, "decode-0", 64, token_offset=1)
    decode_req.max_tokens = 64
    scheduler.add_request(decode_req)
    out0 = scheduler.schedule()
    _complete_step(scheduler, out0)

    long_req = _make_req(utils, "long-0", 1024, token_offset=100)
    long_req.max_tokens = 4
    scheduler.add_request(long_req)

    started_step = -1
    short_counter = 0
    for step in range(20):
        while len(scheduler.waiting) < 4:
            short_counter += 1
            sreq = _make_req(
                utils,
                f"short-{short_counter}",
                64,
                token_offset=1000 + short_counter * 100,
            )
            sreq.max_tokens = 1
            scheduler.add_request(sreq)
        out = scheduler.schedule()
        if "long-0" in out.num_scheduled_tokens and started_step < 0:
            started_step = step
            assert out.prefill_layer_segment is not None
            break
        _complete_step(scheduler, out)

    assert started_step == 8


def test_s2_short_ahead_of_long_deferred_during_force_start(monkeypatch, tmp_path):
    """Short request ahead of long request does not block force_start admission."""
    seg_cfg = _FakeSegConfig(min_tokens=512, max_interleave_steps=4)
    utils, scheduler = _make_scheduler(monkeypatch, tmp_path, seg_cfg=seg_cfg)
    decode_req = _make_req(utils, "decode-0", 64, token_offset=1)
    decode_req.max_tokens = 64
    scheduler.add_request(decode_req)
    _complete_step(scheduler, scheduler.schedule())

    short_req = _make_req(utils, "short-first", 64, token_offset=200)
    long_req = _make_req(utils, "long-second", 1024, token_offset=500)
    scheduler.add_request(short_req)
    scheduler.add_request(long_req)
    scheduler._prefill_segment_defer_steps = 8

    out = scheduler.schedule()
    assert "long-second" in out.num_scheduled_tokens
    assert "short-first" not in out.num_scheduled_tokens
    assert list(scheduler.waiting)[0].request_id == "short-first"


def test_s3_slot_saturation_preserves_defer_steps(monkeypatch, tmp_path):
    """max_num_active_reqs saturation must not wipe defer_steps back to zero."""
    seg_cfg = _FakeSegConfig(min_tokens=512, max_interleave_steps=4)
    utils, scheduler = _make_scheduler(
        monkeypatch, tmp_path, seg_cfg=seg_cfg, max_num_seqs=2
    )
    d0 = _make_req(utils, "d-0", 64, token_offset=1)
    d1 = _make_req(utils, "d-1", 64, token_offset=200)
    d0.max_tokens = 16
    d1.max_tokens = 16
    scheduler.add_request(d0)
    scheduler.add_request(d1)
    _complete_step(scheduler, scheduler.schedule())

    long_req = _make_req(utils, "long-wait", 1024, token_offset=500)
    scheduler.add_request(long_req)
    scheduler._prefill_segment_defer_steps = 8

    scheduler.schedule()
    assert scheduler._prefill_segment_defer_steps == 8


def test_s4_long_candidate_detected_past_16_waiting_shorts(monkeypatch, tmp_path):
    """Long candidate behind 20 waiting short requests must still be detected."""
    seg_cfg = _FakeSegConfig(min_tokens=512, max_interleave_steps=4)
    utils, scheduler = _make_scheduler(monkeypatch, tmp_path, seg_cfg=seg_cfg)
    for i in range(20):
        scheduler.add_request(
            _make_req(utils, f"short-{i}", 64, token_offset=100 + i * 100)
        )
    scheduler.add_request(_make_req(utils, "long-20", 1024, token_offset=5000))
    assert scheduler._spark_has_long_prefill_candidate() is True


def test_s5_paused_interleave_resumes_after_grace_step(monkeypatch, tmp_path):
    """Paused prefill gets one grace interleave step at max_interleave then resumes."""
    seg_cfg = _FakeSegConfig(min_tokens=512, max_interleave_steps=4)
    utils, scheduler = _make_scheduler(monkeypatch, tmp_path, seg_cfg=seg_cfg)
    decode_req = _make_req(utils, "decode-0", 64, token_offset=1)
    decode_req.max_tokens = 64
    scheduler.add_request(decode_req)
    _complete_step(scheduler, scheduler.schedule())

    long_req = _make_req(utils, "long-0", 1024, token_offset=500)
    scheduler.add_request(long_req)
    scheduler._prefill_segment_defer_steps = 8
    scheduler.schedule()
    assert scheduler._paused_prefill is not None

    scheduler.add_request(_make_req(utils, "short-0", 64, token_offset=1000))
    scheduler._paused_prefill.interleaved_steps = 4
    assert scheduler._spark_begin_prefill_segment_step(2048) == "interleave"
    scheduler._paused_prefill.interleaved_steps = 5
    assert scheduler._spark_begin_prefill_segment_step(2048) == "resume"


def test_s6_decode_only_and_disabled_boundaries(monkeypatch, tmp_path):
    """Decode-only + long still force-starts at max_interleave; disabled skips segmentation."""
    seg_cfg = _FakeSegConfig(min_tokens=512, max_interleave_steps=4)
    utils, scheduler = _make_scheduler(monkeypatch, tmp_path, seg_cfg=seg_cfg)
    decode_req = _make_req(utils, "decode-0", 64, token_offset=1)
    decode_req.max_tokens = 64
    scheduler.add_request(decode_req)
    _complete_step(scheduler, scheduler.schedule())

    long_req = _make_req(utils, "long-0", 1024, token_offset=500)
    scheduler.add_request(long_req)
    started_at = -1
    for step in range(10):
        out = scheduler.schedule()
        if "long-0" in out.num_scheduled_tokens:
            started_at = step
            break
        _complete_step(scheduler, out)
    assert started_at == 4

    # Disabled config: no segmentation and long prefill runs immediately.
    disabled_cfg = _FakeSegConfig(enabled=False, min_tokens=512, max_interleave_steps=4)
    utils_d, sched_d = _make_scheduler(
        monkeypatch, tmp_path, seg_cfg=disabled_cfg
    )
    decode_d = _make_req(utils_d, "decode-d", 64, token_offset=2)
    decode_d.max_tokens = 64
    sched_d.add_request(decode_d)
    _complete_step(sched_d, sched_d.schedule())
    sched_d.add_request(_make_req(utils_d, "long-d", 1024, token_offset=700))
    out_d = sched_d.schedule()
    assert out_d.prefill_layer_segment is None
    assert "long-d" in out_d.num_scheduled_tokens


def test_solo_multichunk_unsegmented_long_prefill_keeps_defer_steps_zero(
    monkeypatch, tmp_path
):
    """A solo multi-chunk long prefill running unsegmented must not increment defer_steps."""
    seg_cfg = _FakeSegConfig(min_tokens=512, max_interleave_steps=4)
    utils, scheduler = _make_scheduler(
        monkeypatch, tmp_path, seg_cfg=seg_cfg, budget=1024
    )
    solo = _make_req(utils, "solo-long", 3072, token_offset=100)
    solo.max_tokens = 4
    scheduler.add_request(solo)
    for _ in range(3):
        out = scheduler.schedule()
        assert out.prefill_layer_segment is None
        assert "solo-long" in out.num_scheduled_tokens
        assert scheduler._prefill_segment_defer_steps == 0
        _complete_step(scheduler, out)


def test_min_tokens_one_decode_steps_do_not_reset_defer_steps(
    monkeypatch, tmp_path
):
    """With min_tokens=1, 1-token decode steps must not reset defer credit."""
    seg_cfg = _FakeSegConfig(
        min_tokens=1, boundaries=(2, 8), max_interleave_steps=4
    )
    utils, scheduler = _make_scheduler(monkeypatch, tmp_path, seg_cfg=seg_cfg)
    decode_req = _make_req(utils, "decode-0", 64, token_offset=1)
    decode_req.max_tokens = 64
    scheduler.add_request(decode_req)
    _complete_step(scheduler, scheduler.schedule())

    long_req = _make_req(utils, "long-0", 512, token_offset=200)
    long_req.max_tokens = 4
    scheduler.add_request(long_req)

    defer_history: list[int] = []
    started_at = -1
    for step in range(10):
        out = scheduler.schedule()
        defer_history.append(scheduler._prefill_segment_defer_steps)
        if "long-0" in out.num_scheduled_tokens:
            started_at = step
            assert out.prefill_layer_segment is not None
            break
        _complete_step(scheduler, out)

    assert started_at == 4
    assert defer_history == [1, 2, 3, 4, 0]


def test_chunk_limited_long_waiting_request_not_skipped_on_force_start(
    monkeypatch, tmp_path
):
    """A chunk-limited long waiting request (1024 -> 256, min_tokens=512) runs on force_start."""
    seg_cfg = _FakeSegConfig(
        min_tokens=512, boundaries=(2, 8), max_interleave_steps=4
    )
    utils, scheduler = _make_scheduler(
        monkeypatch,
        tmp_path,
        seg_cfg=seg_cfg,
        budget=2048,
        long_prefill_token_threshold=256,
    )
    decode_req = _make_req(utils, "decode-0", 64, token_offset=1)
    decode_req.max_tokens = 64
    scheduler.add_request(decode_req)
    _complete_step(scheduler, scheduler.schedule())

    long_req = _make_req(utils, "long-chunked", 1024, token_offset=500)
    long_req.max_tokens = 4
    scheduler.add_request(long_req)
    scheduler._prefill_segment_defer_steps = 8

    out = scheduler.schedule()
    assert out.num_scheduled_tokens.get("long-chunked") == 256
    assert out.prefill_layer_segment is None
    assert "decode-0" not in out.num_scheduled_tokens


def test_a_short_prompt_behind_many_long_ones_goes_first(monkeypatch, tmp_path):
    """A short prompt is found, ordered first and admitted from as far back as 64
    waiting requests; the queue was searched 16 deep, half the seats of a cluster."""
    seg_cfg = _FakeSegConfig(min_tokens=512, max_interleave_steps=4)
    utils, scheduler = _make_scheduler(
        monkeypatch, tmp_path, seg_cfg=seg_cfg, max_num_seqs=32
    )
    decode_req = _make_req(utils, "decode-0", 64, token_offset=1)
    decode_req.max_tokens = 64
    scheduler.add_request(decode_req)
    _complete_step(scheduler, scheduler.schedule())

    for i in range(40):
        scheduler.add_request(
            _make_req(utils, f"long-{i}", 5000, token_offset=500 + 100 * i)
        )
    assert not scheduler._spark_has_waiting_short_for_segments()
    assert not scheduler._short_prefill_waiting(time.monotonic())
    scheduler.add_request(_make_req(utils, "short", 64, token_offset=9000))
    assert scheduler._spark_has_waiting_short_for_segments()
    assert scheduler._short_prefill_waiting(time.monotonic())

    out = scheduler.schedule()
    assert "short" in out.num_scheduled_tokens
    assert not any(rid.startswith("long") for rid in out.num_scheduled_tokens)
