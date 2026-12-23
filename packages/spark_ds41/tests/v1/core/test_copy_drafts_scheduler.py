# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Copy drafts in the configuration and the scheduler: on wherever DSpark
verifies greedy drafts adaptively (not an option), the verification lookahead
apart from the drafter's block, the token budget and CUDA-graph range widened to
the decode-row envelope, and a copying request's rows laid out from its reported
copy state, within that envelope.

The worker is scripted: every draft is accepted, and each output reports the
copy allocation the test gives a request. The scheduler is the real async one,
driven as the engine core drives it (a batch queue two deep: step t + 1 is
scheduled before step t's output is processed).
"""

import json
from collections import deque

import pytest

from vllm.config.speculative import CopyDraftsConfig, SpeculativeConfig
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import ModelRunnerOutput

pytestmark = pytest.mark.cpu_test

BLOCK = 5  # DSpark's block (num_speculative_tokens)
LOOKAHEAD = 16  # copy_drafts.max_drafts
LADDER = [1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 28, 32, 40, 48]  # the recipe's, to 48

# A minimal OPT-125m configuration, so the scheduler builds without the hub
# (test_aligned_prefill_chunks.py's).
_OPT_CONFIG = {
    "architectures": ["OPTForCausalLM"],
    "model_type": "opt",
    "hidden_size": 768,
    "num_attention_heads": 12,
    "num_hidden_layers": 12,
    "ffn_dim": 3072,
    "max_position_embeddings": 2048,
    "vocab_size": 50272,
    "word_embed_proj_dim": 768,
    "torch_dtype": "float16",
    "do_layer_norm_before": True,
    "pad_token_id": 1,
    "bos_token_id": 2,
    "eos_token_id": 2,
}


def test_levels_double_from_the_minimum_match():
    assert CopyDraftsConfig().levels() == (16, 32, 64, 128, 256)
    assert CopyDraftsConfig(min_match=24).levels() == (24, 48, 96, 192)
    assert CopyDraftsConfig(min_match=256).levels() == (256,)


def test_the_lookahead_is_the_block_without_copy_drafts():
    spec = SpeculativeConfig(model="ngram", num_speculative_tokens=BLOCK)
    assert spec.copy_drafts is None
    assert spec.num_verification_tokens == BLOCK
    hashed = spec.compute_hash()
    spec.copy_drafts = CopyDraftsConfig(max_drafts=LOOKAHEAD)
    assert spec.num_verification_tokens == LOOKAHEAD
    # Copy drafts change the decode graphs' width, so the compile hash.
    assert spec.compute_hash() != hashed
    spec.copy_drafts = CopyDraftsConfig(max_drafts=64)
    assert spec.num_verification_tokens == 64


def test_copy_drafts_are_not_an_option():
    with pytest.raises((TypeError, ValueError), match="copy_drafts"):
        SpeculativeConfig(
            model="ngram", num_speculative_tokens=BLOCK, copy_drafts=CopyDraftsConfig()
        )


def _dspark(tmp_path, *, adaptive=True, sample="greedy", max_len=32768):
    from vllm.config import ModelConfig, ParallelConfig

    (tmp_path / "config.json").write_text(
        json.dumps(
            {**_OPT_CONFIG, "max_position_embeddings": max_len, "n_predict": BLOCK}
        )
    )
    target = ModelConfig(
        model=str(tmp_path), tokenizer_mode="skip", max_model_len=max_len
    )
    spec = SpeculativeConfig(
        model=str(tmp_path),
        method="dspark",
        num_speculative_tokens=BLOCK,
        enable_adaptive_verification=adaptive,
        draft_sample_method=sample,
        target_model_config=target,
        target_parallel_config=ParallelConfig(),
    )
    return target, spec


def test_dspark_greedy_adaptive_verification_copies(tmp_path):
    _, spec = _dspark(tmp_path)
    assert spec.copy_drafts == CopyDraftsConfig(
        min_match=16, max_drafts=LOOKAHEAD, initial_drafts=8
    )
    assert spec.num_verification_tokens == LOOKAHEAD
    assert _dspark(tmp_path, adaptive=False)[1].copy_drafts is None
    assert _dspark(tmp_path, sample="probabilistic")[1].copy_drafts is None


def _vllm_config(tmp_path, *, max_num_seqs, budget, ladder, async_scheduling=True):
    from vllm.config import CompilationConfig, SchedulerConfig, VllmConfig

    target, spec = _dspark(tmp_path)
    rows = max_num_seqs * (1 + BLOCK)
    return VllmConfig(
        model_config=target,
        speculative_config=spec,
        scheduler_config=SchedulerConfig(
            max_model_len=32768,
            is_encoder_decoder=False,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=budget,
            long_prefill_token_threshold=budget - rows,
            align_prefill_chunks=True,
            async_scheduling=async_scheduling,
        ),
        compilation_config=CompilationConfig(
            cudagraph_mode="FULL_AND_PIECEWISE",
            max_cudagraph_capture_size=rows,
            cudagraph_capture_sizes=list(ladder),
        ),
    )


@pytest.mark.parametrize(
    "max_num_seqs, budget, ladder, rows, widened",
    [
        # tp3-triangle: 8 streams, 6,144 tokens (6,096 + 48).
        (8, 6144, LADDER, 59, [56, 59]),
        # tp4-ring: 16 streams, 16,384 tokens (16,288 + 96).
        (16, 16384, [*LADDER, 56, 64, 72, 80, 88, 96], 107, [104, 107]),
    ],
)
def test_copy_drafts_widen_the_budget_and_graphs_to_the_envelope(
    monkeypatch, tmp_path, max_num_seqs, budget, ladder, rows, widened
):
    """A recipe sized for DSpark's uniform decode rows: the budget grows by the
    copy rows past them (the chunk threshold, so the chunk boundaries, unchanged)
    and the capture range extends to the envelope."""
    from vllm.platforms import current_platform

    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    config = _vllm_config(
        tmp_path, max_num_seqs=max_num_seqs, budget=budget, ladder=ladder
    )
    scheduler = config.scheduler_config
    uniform = max_num_seqs * (1 + BLOCK)
    assert config.max_decode_rows == rows == uniform + LOOKAHEAD - BLOCK
    assert scheduler.long_prefill_token_threshold == budget - uniform
    assert scheduler.max_num_batched_tokens == budget - uniform + rows
    assert scheduler.max_num_scheduled_tokens == budget - uniform + rows
    assert scheduler.max_num_encoder_input_tokens == budget - uniform + rows
    if current_platform.support_static_graph_mode():
        compilation = config.compilation_config
        assert compilation.max_cudagraph_capture_size == rows
        assert compilation.prefill_cudagraph_capture_token_sizes == [*ladder, *widened]


def test_copy_drafts_off_without_async_scheduling(monkeypatch, tmp_path):
    """Without async scheduling DSpark drafts alone: the lookahead, budget and
    capture range stay the recipe's."""
    from vllm.platforms import current_platform

    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    config = _vllm_config(
        tmp_path, max_num_seqs=8, budget=6144, ladder=LADDER, async_scheduling=False
    )
    assert config.speculative_config.copy_drafts is None
    assert config.num_verification_tokens == BLOCK
    assert config.max_decode_rows == 48
    assert config.scheduler_config.max_num_batched_tokens == 6144
    if current_platform.support_static_graph_mode():
        assert config.compilation_config.prefill_cudagraph_capture_token_sizes == LADDER


def _scheduler(monkeypatch, tmp_path, *, copy_drafts: bool, max_num_seqs: int):
    utils = pytest.importorskip("tests.v1.core.utils")
    # The configuration validates the n-gram fixture for the V1 runner; the
    # scheduler then runs as the V2 runner's (use_v2_model_runner below).
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    async_scheduler = utils.AsyncScheduler

    def scheduler_cls(*args, vllm_config, **kwargs):
        # The scheduler tests' GPU n-gram fixture (async scheduling takes it), with
        # copy drafts set after the configuration's validation, which asks for a
        # DSpark drafter on the V2 runner this test does not load.
        if copy_drafts:
            vllm_config.speculative_config.copy_drafts = CopyDraftsConfig(
                max_drafts=LOOKAHEAD
            )
        return async_scheduler(*args, vllm_config=vllm_config, **kwargs)

    monkeypatch.setattr(utils, "AsyncScheduler", scheduler_cls)
    (tmp_path / "config.json").write_text(json.dumps(_OPT_CONFIG))
    scheduler = utils.create_scheduler(
        model=str(tmp_path),
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=1024,
        num_speculative_tokens=BLOCK,
        speculative_method="ngram_gpu",
        async_scheduling=True,
        skip_tokenizer_init=True,
    )
    return utils, scheduler


def _output(scheduler_output: SchedulerOutput, alloc: dict[str, int] | None):
    """Every scheduled draft accepted, and with ``alloc`` each request's copy
    allocation reported."""
    req_ids = list(scheduler_output.num_scheduled_tokens)
    sampled = []
    for req_id in req_ids:
        drafts = len(scheduler_output.scheduled_spec_decode_tokens.get(req_id, ()))
        sampled.append([7] * (drafts + 1))
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=sampled,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
        copy_draft_alloc=(
            None if alloc is None else [alloc.get(req_id, BLOCK) for req_id in req_ids]
        ),
    )


def _run(scheduler, requests, steps: int, alloc: dict[str, int] | None):
    """The engine core's batch queue: schedule step t + 1, then process step t's
    output. Returns each step's scheduled drafts per request."""
    for request in requests:
        scheduler.add_request(request)
    queue: deque[SchedulerOutput] = deque()
    drafts: list[dict[str, int]] = []
    for _ in range(steps):
        scheduled = scheduler.schedule()
        drafts.append(
            {
                req_id: len(tokens)
                for req_id, tokens in scheduled.scheduled_spec_decode_tokens.items()
            }
        )
        rows = sum(
            scheduled.num_scheduled_tokens[req_id]
            for req_id in scheduled.scheduled_spec_decode_tokens
        )
        assert rows <= scheduler.max_decode_rows, (rows, scheduler.max_decode_rows)
        queue.append(scheduled)
        if len(queue) == 2:
            done = queue.popleft()
            scheduler.update_from_output(done, _output(done, alloc))
    return drafts


def test_without_copy_drafts_every_request_keeps_the_block(monkeypatch, tmp_path):
    utils, scheduler = _scheduler(
        monkeypatch, tmp_path, copy_drafts=False, max_num_seqs=4
    )
    assert scheduler.max_decode_rows == 4 * (1 + BLOCK)
    requests = utils.create_requests(num_requests=2, num_tokens=20, max_tokens=500)
    drafts = _run(scheduler, requests, 12, alloc=None)
    assert {n for step in drafts for n in step.values()} == {BLOCK}


def test_a_copying_request_widens_a_step_after_its_report(monkeypatch, tmp_path):
    utils, scheduler = _scheduler(
        monkeypatch, tmp_path, copy_drafts=True, max_num_seqs=4
    )
    assert scheduler.max_decode_rows == 4 * (1 + BLOCK) + LOOKAHEAD - BLOCK
    requests = utils.create_requests(num_requests=2, num_tokens=20, max_tokens=500)
    copying = requests[0].request_id
    drafts = _run(scheduler, requests, 12, alloc={copying: LOOKAHEAD})
    # The prefill step, the first decode step (laid out before any output came
    # back), then the output of the prefill reports the allocation: the step
    # after the next one is the first wide one.
    widths = [step.get(copying) for step in drafts]
    first = widths.index(LOOKAHEAD)
    assert all(w in (None, BLOCK) for w in widths[:first])
    assert all(w == LOOKAHEAD for w in widths[first:])
    other = requests[1].request_id
    assert {step[other] for step in drafts if other in step} == {BLOCK}


def test_wide_requests_share_the_envelope(monkeypatch, tmp_path):
    utils, scheduler = _scheduler(
        monkeypatch, tmp_path, copy_drafts=True, max_num_seqs=4
    )
    requests = utils.create_requests(num_requests=4, num_tokens=20, max_tokens=500)
    alloc = {request.request_id: LOOKAHEAD for request in requests}
    drafts = _run(scheduler, requests, 12, alloc=alloc)
    # Four running requests leave one wide block: 3 x 6 + 17 = 35 rows.
    last = drafts[-1]
    assert sorted(last.values()) == [BLOCK, BLOCK, BLOCK, LOOKAHEAD]


def test_two_running_requests_both_widen(monkeypatch, tmp_path):
    utils, scheduler = _scheduler(
        monkeypatch, tmp_path, copy_drafts=True, max_num_seqs=4
    )
    requests = utils.create_requests(num_requests=2, num_tokens=20, max_tokens=500)
    alloc = {request.request_id: LOOKAHEAD for request in requests}
    drafts = _run(scheduler, requests, 12, alloc=alloc)
    # Two empty slots' rows (12) and the one wide block's (11) cover both.
    assert sorted(drafts[-1].values()) == [LOOKAHEAD, LOOKAHEAD]


def test_preemption_forgets_the_allocation(monkeypatch, tmp_path):
    utils, scheduler = _scheduler(
        monkeypatch, tmp_path, copy_drafts=True, max_num_seqs=4
    )
    requests = utils.create_requests(num_requests=1, num_tokens=20, max_tokens=500)
    request = requests[0]
    _run(scheduler, requests, 6, alloc={request.request_id: LOOKAHEAD})
    assert request.copy_draft_alloc == LOOKAHEAD
    scheduler.running.remove(request)
    scheduler._preempt_request(request, 0.0)
    assert request.copy_draft_alloc == 0


def test_widen_only_uniform_placeholders(monkeypatch, tmp_path):
    _, scheduler = _scheduler(monkeypatch, tmp_path, copy_drafts=True, max_num_seqs=4)

    class Request:
        is_prefill_chunk = False
        copy_draft_alloc = LOOKAHEAD
        spec_token_ids = [-1] * BLOCK

    request = Request()
    assert scheduler._widen_copy_placeholders(request, 4) == 4
    assert request.spec_token_ids == [-1] * (BLOCK + 4)
    # Widened by an attempt that was not scheduled: laid out again for the room
    # of the step at hand, down to the block.
    assert scheduler._widen_copy_placeholders(request, 2) == 2
    assert request.spec_token_ids == [-1] * (BLOCK + 2)
    assert scheduler._widen_copy_placeholders(request, 0) == 0
    assert request.spec_token_ids == [-1] * BLOCK
    # Real drafts (synchronous scheduling) and prefill chunks: left alone.
    request.spec_token_ids = [3] * BLOCK
    assert scheduler._widen_copy_placeholders(request, 4) == 0
    request.spec_token_ids = [-1] * BLOCK
    request.is_prefill_chunk = True
    assert scheduler._widen_copy_placeholders(request, 4) == 0


def test_waiting_requests_keep_their_slots_rows(monkeypatch, tmp_path):
    """A free slot a waiting request may fill this step is not lent to a copy:
    two copying requests that both widen alone keep one wide block between them
    once two more requests wait."""
    utils, scheduler = _scheduler(
        monkeypatch, tmp_path, copy_drafts=True, max_num_seqs=4
    )
    requests = utils.create_requests(num_requests=4, num_tokens=20, max_tokens=500)
    alloc = {request.request_id: LOOKAHEAD for request in requests}
    drafts = _run(scheduler, requests[:2], 12, alloc=alloc)
    assert sorted(drafts[-1].values()) == [LOOKAHEAD, LOOKAHEAD]
    for request in requests[2:]:
        scheduler.add_request(request)
    scheduled = scheduler.schedule()
    widths = sorted(
        len(scheduled.scheduled_spec_decode_tokens[r.request_id]) for r in requests[:2]
    )
    assert widths == [BLOCK, LOOKAHEAD]


def test_active_prefill_chunk_keeps_decode_requests_at_the_block(monkeypatch, tmp_path):
    """While a multi-chunk prefill is in progress, decode requests stay at the
    drafter's block so copy lookahead does not inflate prefill-chunk steps."""
    utils, scheduler = _scheduler(
        monkeypatch, tmp_path, copy_drafts=True, max_num_seqs=4
    )
    decode_req = utils.create_requests(num_requests=1, num_tokens=20, max_tokens=500)[0]
    long_req = utils.create_requests(num_requests=2, num_tokens=1500, max_tokens=500)[1]
    alloc = {decode_req.request_id: LOOKAHEAD}
    scheduler.add_request(decode_req)
    queue: deque[SchedulerOutput] = deque()
    for step in range(8):
        if step == 5:
            scheduler.add_request(long_req)
        scheduled = scheduler.schedule()
        if step == 4:
            assert (
                len(scheduled.scheduled_spec_decode_tokens[decode_req.request_id])
                == LOOKAHEAD
            )
        if step == 5:
            assert long_req.is_prefill_chunk
        if step == 6:
            # Step 6 runs while long_req is an active prefill chunk in running:
            # decode_req must stay at BLOCK instead of widening to LOOKAHEAD.
            assert (
                len(scheduled.scheduled_spec_decode_tokens[decode_req.request_id])
                == BLOCK
            )
        if step == 7:
            # Once long_req finishes its prefill in step 6, decode_req widens again.
            assert not long_req.is_prefill_chunk
            assert (
                len(scheduled.scheduled_spec_decode_tokens[decode_req.request_id])
                == LOOKAHEAD
            )
        queue.append(scheduled)
        if len(queue) == 2:
            done = queue.popleft()
            scheduler.update_from_output(done, _output(done, alloc))


def test_remaining_max_tokens_clamps_decode_rows_and_copy_widening(
    monkeypatch, tmp_path
):
    """A decode request near ``max_tokens`` caps its scheduled draft rows and
    copy-placeholder widening to the tokens that can still be committed, leaving
    unused copy rows in the envelope for other copying requests."""
    utils, scheduler = _scheduler(
        monkeypatch, tmp_path, copy_drafts=True, max_num_seqs=4
    )
    requests = utils.create_requests(num_requests=4, num_tokens=20, max_tokens=500)
    # Give the first request a tight max_tokens cap so its final decode step
    # needs fewer than BLOCK drafts while a step is in flight.
    finishing = requests[0]
    finishing.max_tokens = 10
    alloc = {request.request_id: LOOKAHEAD for request in requests}
    for request in requests:
        scheduler.add_request(request)

    queue: deque[SchedulerOutput] = deque()
    seen_finishing_widths: list[int] = []
    seen_other_max_widths: list[int] = []
    for _ in range(6):
        scheduled = scheduler.schedule()
        if finishing.request_id in scheduled.scheduled_spec_decode_tokens:
            fin_drafts = len(
                scheduled.scheduled_spec_decode_tokens[finishing.request_id]
            )
            seen_finishing_widths.append(fin_drafts)
            assert (
                scheduled.num_scheduled_tokens[finishing.request_id] == 1 + fin_drafts
            )
            other_widths = [
                len(scheduled.scheduled_spec_decode_tokens[r.request_id])
                for r in requests[1:]
                if r.request_id in scheduled.scheduled_spec_decode_tokens
            ]
            if other_widths:
                seen_other_max_widths.append(max(other_widths))
        queue.append(scheduled)
        if len(queue) == 2:
            done = queue.popleft()
            # Reject all drafts on finishing's steps so it approaches max_tokens
            # one token at a time and exercises partial-draft clamping.
            req_ids = list(done.num_scheduled_tokens)
            sampled = []
            for req_id in req_ids:
                if req_id == finishing.request_id:
                    sampled.append([7])
                else:
                    drafts = len(done.scheduled_spec_decode_tokens.get(req_id, ()))
                    sampled.append([7] * (drafts + 1))
            scheduler.update_from_output(
                done,
                ModelRunnerOutput(
                    req_ids=req_ids,
                    sampled_token_ids=sampled,
                    logprobs=None,
                    prompt_logprobs_dict={},
                    pooler_output=[],
                    copy_draft_alloc=[alloc[req_id] for req_id in req_ids],
                ),
            )

    # Once finishing is within LOOKAHEAD tokens of max_tokens, it no longer
    # consumes the full 11 extra copy rows, allowing the next copying request
    # in the 4-request batch to widen to LOOKAHEAD.
    assert any(w < BLOCK for w in seen_finishing_widths)
    assert LOOKAHEAD in seen_other_max_widths


def test_remaining_max_tokens_with_sink_rejection_preserves_last_token_row(
    monkeypatch, tmp_path
):
    """With sink rejection on, the ``max_tokens``-th output token is kept as a
    draft row so the sink detector inspects its residual column, while drafts
    strictly past ``max_tokens`` are trimmed."""
    from spark_ds41.sampling.sink import SinkConfig

    config = SinkConfig(column=2455, threshold=85000.0)
    monkeypatch.setattr(
        SinkConfig, "for_model", classmethod(lambda cls, vllm_config: config)
    )
    utils, scheduler = _scheduler(
        monkeypatch, tmp_path, copy_drafts=True, max_num_seqs=4
    )
    assert scheduler.sink_rejection
    request = utils.create_requests(num_requests=1, num_tokens=20, max_tokens=4)[0]
    scheduler.add_request(request)

    # Step 1: prefill (20 prompt tokens), samples token #1 as provisional.
    s1 = scheduler.schedule()
    assert s1.num_scheduled_tokens[request.request_id] == 20
    # Step 2 (in flight after prefill): 4 output tokens total -> draft zero (#1)
    # plus 3 drafter tokens (#2, #3, #4) = 4 rows total (clamped from 6).
    s2 = scheduler.schedule()
    assert s2.num_scheduled_tokens[request.request_id] == 4
    assert len(s2.scheduled_spec_decode_tokens[request.request_id]) == 4
