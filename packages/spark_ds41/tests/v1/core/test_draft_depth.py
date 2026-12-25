# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark's depth, which the scheduler picks each step: the rule, the rows it lays out
through the async scheduler, and the sizing that follows from it."""

import json
from collections import deque

import pytest

from spark_ds41.scheduler.draft_depth import (
    FULL_STEPS,
    MAX_LONG_REQUESTS,
    TRAINED_BLOCK,
    DraftDepth,
    decode_rows,
)
from vllm.config.speculative import CopyDraftsConfig, SpeculativeConfig
from vllm.v1.outputs import ModelRunnerOutput

pytestmark = pytest.mark.cpu_test

LONG = 7
LOOKAHEAD = 16


def _earn(depth: DraftDepth, request_id: str) -> None:
    for _ in range(FULL_STEPS):
        depth.observe(request_id, TRAINED_BLOCK)


def test_a_request_earns_the_long_block_and_loses_it_on_a_miss():
    depth = DraftDepth(LONG)
    assert depth.choose(["a"]) == depth.offered("a") == TRAINED_BLOCK
    for step in range(FULL_STEPS):
        assert depth.choose(["a"]) == TRAINED_BLOCK, step
        depth.observe("a", TRAINED_BLOCK)
    assert depth.choose(["a"]) == depth.offered("a") == LONG
    depth.observe("a", TRAINED_BLOCK + 1)  # the trained block, and part of the rest
    assert depth.choose(["a"]) == LONG
    depth.observe("a", TRAINED_BLOCK - 1)
    assert depth.choose(["a"]) == TRAINED_BLOCK


def test_one_block_serves_a_small_batch_and_a_large_one_keeps_the_trained_block():
    depth = DraftDepth(LONG)
    _earn(depth, "a")
    small = ["a", *(f"r{i}" for i in range(MAX_LONG_REQUESTS - 1))]
    assert depth.choose(small) == LONG
    assert {depth.offered(request_id) for request_id in small} == {LONG}
    assert depth.choose([*small, "last"]) == TRAINED_BLOCK
    assert depth.choose(["b"]) == TRAINED_BLOCK


def test_a_forgotten_request_starts_again():
    depth = DraftDepth(LONG)
    _earn(depth, "a")
    assert depth.choose(["a"]) == LONG
    depth.forget("a")
    assert depth.offered("a") == TRAINED_BLOCK
    assert depth.choose(["a"]) == TRAINED_BLOCK


@pytest.mark.parametrize("seats, rows", [(1, 8), (2, 16), (3, 18), (4, 24), (8, 48), (64, 384)])
def test_the_rows_are_the_wider_of_both_kinds_of_batch(seats, rows):
    assert decode_rows(seats, LONG) == rows
    assert decode_rows(seats, TRAINED_BLOCK) == seats * (1 + TRAINED_BLOCK)


_OPT_CONFIG = {
    "architectures": ["OPTForCausalLM"],
    "model_type": "opt",
    "hidden_size": 768,
    "num_attention_heads": 12,
    "num_hidden_layers": 12,
    "ffn_dim": 3072,
    "max_position_embeddings": 32768,
    "vocab_size": 50272,
    "word_embed_proj_dim": 768,
    "torch_dtype": "float16",
    "do_layer_norm_before": True,
    "pad_token_id": 1,
    "bos_token_id": 2,
    "eos_token_id": 2,
}


def _scheduler(monkeypatch, tmp_path, *, copy_drafts: bool, max_num_seqs: int):
    """test_copy_drafts_scheduler.py's scheduler, with seven drafts and a depth that
    varies, which the configuration gives a DSpark drafter only."""
    from vllm.config import VllmConfig

    utils = pytest.importorskip("tests.v1.core.utils")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    async_scheduler = utils.AsyncScheduler

    def scheduler_cls(*args, vllm_config, **kwargs):
        if copy_drafts:
            vllm_config.speculative_config.copy_drafts = CopyDraftsConfig(
                max_drafts=LOOKAHEAD
            )
        monkeypatch.setattr(
            VllmConfig, "varies_draft_depth", property(lambda self: True)
        )
        return async_scheduler(*args, vllm_config=vllm_config, **kwargs)

    monkeypatch.setattr(utils, "AsyncScheduler", scheduler_cls)
    (tmp_path / "config.json").write_text(json.dumps(_OPT_CONFIG))
    scheduler = utils.create_scheduler(
        model=str(tmp_path),
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=1024,
        num_speculative_tokens=LONG,
        speculative_method="ngram_gpu",
        async_scheduling=True,
        skip_tokenizer_init=True,
    )
    return utils, scheduler


def _run(scheduler, steps, accept, alloc=None):
    """The engine core's queue of two: step t + 1 is scheduled before step t's output is
    in. ``accept(request_id, step, drafts)`` drafts are accepted. Returns each step's
    scheduled drafts per request, and the depth it asks of the drafter."""
    queue: deque = deque()
    drafts, depths = [], []
    for step in range(steps):
        scheduled = scheduler.schedule()
        widths = {
            req_id: len(tokens)
            for req_id, tokens in scheduled.scheduled_spec_decode_tokens.items()
        }
        drafts.append(widths)
        depths.append(scheduled.num_spec_tokens_to_schedule)
        rows = sum(scheduled.num_scheduled_tokens[req_id] for req_id in widths)
        assert rows <= scheduler.max_decode_rows, (rows, scheduler.max_decode_rows)
        queue.append((step, scheduled))
        if len(queue) == 2:
            at, done = queue.popleft()
            req_ids = list(done.num_scheduled_tokens)
            sampled = [
                [7]
                * (
                    1
                    + min(
                        accept(req_id, at, drafts[at].get(req_id, 0)),
                        drafts[at].get(req_id, 0),
                    )
                )
                for req_id in req_ids
            ]
            output = ModelRunnerOutput(
                req_ids=req_ids,
                sampled_token_ids=sampled,
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
                copy_draft_alloc=(
                    None
                    if alloc is None
                    else [alloc.get(req_id, LONG) for req_id in req_ids]
                ),
            )
            scheduler.update_from_output(done, output)
    return drafts, depths


def test_partly_accepted_text_is_laid_out_as_with_five_drafts(monkeypatch, tmp_path):
    utils, scheduler = _scheduler(
        monkeypatch, tmp_path, copy_drafts=True, max_num_seqs=8
    )
    for request in utils.create_requests(num_requests=1, num_tokens=20, max_tokens=500):
        scheduler.add_request(request)
    drafts, depths = _run(scheduler, 12, lambda *_: TRAINED_BLOCK - 1, alloc={})
    assert set(depths) == {TRAINED_BLOCK}
    assert {n for step in drafts for n in step.values()} == {TRAINED_BLOCK}


def test_fully_accepted_text_gets_the_long_block_the_step_after(monkeypatch, tmp_path):
    utils, scheduler = _scheduler(
        monkeypatch, tmp_path, copy_drafts=True, max_num_seqs=8
    )
    [request] = utils.create_requests(num_requests=1, num_tokens=20, max_tokens=500)
    scheduler.add_request(request)
    name = request.request_id
    drafts, depths = _run(scheduler, 16, lambda _r, _s, n: n, alloc={})
    first = depths.index(LONG)
    assert set(depths[first:]) == {LONG}
    # The block a step proposes is the one the next step verifies.
    assert [step.get(name) for step in drafts[1:]] == depths[:-1]


def test_a_miss_returns_the_request_to_the_trained_block(monkeypatch, tmp_path):
    utils, scheduler = _scheduler(
        monkeypatch, tmp_path, copy_drafts=False, max_num_seqs=8
    )
    for request in utils.create_requests(num_requests=1, num_tokens=20, max_tokens=500):
        scheduler.add_request(request)
    _, depths = _run(scheduler, 24, lambda _r, step, n: 1 if step == 12 else n)
    first = depths.index(LONG)
    assert first < 12
    # Step 12's output is in when step 14 is scheduled.
    assert depths[first:14] == [LONG] * (14 - first)
    assert depths[14] == TRAINED_BLOCK
    assert depths[-1] == LONG


def test_a_batch_that_outgrows_the_long_block_drops_its_end(monkeypatch, tmp_path):
    utils, scheduler = _scheduler(
        monkeypatch, tmp_path, copy_drafts=False, max_num_seqs=8
    )
    assert scheduler.max_decode_rows == 8 * (1 + TRAINED_BLOCK)
    requests = utils.create_requests(num_requests=8, num_tokens=20, max_tokens=500)
    for request in requests[:MAX_LONG_REQUESTS]:
        scheduler.add_request(request)
    drafts, _ = _run(scheduler, 10, lambda _r, _s, n: n)
    assert set(drafts[-1].values()) == {LONG}
    for request in requests[MAX_LONG_REQUESTS:]:
        scheduler.add_request(request)
    scheduled = scheduler.schedule()
    assert scheduled.num_spec_tokens_to_schedule == TRAINED_BLOCK
    widths = {
        len(scheduled.scheduled_spec_decode_tokens[r.request_id])
        for r in requests[:MAX_LONG_REQUESTS]
    }
    assert widths == {TRAINED_BLOCK}


def test_a_copying_request_widens_from_the_block_it_was_given(monkeypatch, tmp_path):
    utils, scheduler = _scheduler(
        monkeypatch, tmp_path, copy_drafts=True, max_num_seqs=8
    )
    requests = utils.create_requests(num_requests=2, num_tokens=20, max_tokens=500)
    for request in requests:
        scheduler.add_request(request)
    copying, other = (request.request_id for request in requests)
    drafts, depths = _run(
        scheduler, 12, lambda *_: 2, alloc={copying: LOOKAHEAD}
    )
    assert drafts[-1] == {copying: LOOKAHEAD, other: TRAINED_BLOCK}
    # A copy accepted in full says nothing of the drafter.
    assert set(depths) == {TRAINED_BLOCK}


def _config(tmp_path, *, max_num_seqs, budget, drafts):
    from vllm.config import (
        CompilationConfig,
        ModelConfig,
        ParallelConfig,
        SchedulerConfig,
        VllmConfig,
    )

    (tmp_path / "config.json").write_text(
        json.dumps({**_OPT_CONFIG, "n_predict": TRAINED_BLOCK})
    )
    target = ModelConfig(
        model=str(tmp_path), tokenizer_mode="skip", max_model_len=32768
    )
    rows = decode_rows(max_num_seqs, drafts)
    return VllmConfig(
        model_config=target,
        speculative_config=SpeculativeConfig(
            model=str(tmp_path),
            method="dspark",
            num_speculative_tokens=drafts,
            enable_adaptive_verification=True,
            draft_sample_method="greedy",
            target_model_config=target,
            target_parallel_config=ParallelConfig(),
        ),
        scheduler_config=SchedulerConfig(
            max_model_len=32768,
            is_encoder_decoder=False,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=budget + rows,
            long_prefill_token_threshold=budget,
            align_prefill_chunks=True,
            async_scheduling=True,
        ),
        compilation_config=CompilationConfig(
            cudagraph_mode="FULL_AND_PIECEWISE",
            max_cudagraph_capture_size=rows,
            cudagraph_capture_sizes=[1, 2, 3, 4, 6, *range(8, rows, 8), rows],
        ),
    )


@pytest.mark.parametrize("max_num_seqs", [16, 64])
def test_seven_drafts_are_sized_like_five(monkeypatch, tmp_path, max_num_seqs):
    """The step budget, the envelope and the captured graphs of the trained block."""
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    five, seven = (
        _config(tmp_path, max_num_seqs=max_num_seqs, budget=16384, drafts=drafts)
        for drafts in (TRAINED_BLOCK, LONG)
    )
    assert not five.varies_draft_depth
    assert seven.varies_draft_depth
    for name in ("uniform_decode_query_len", "uniform_decode_rows", "max_decode_rows"):
        assert getattr(five, name) == getattr(seven, name), name
    assert (
        five.scheduler_config.max_num_batched_tokens
        == seven.scheduler_config.max_num_batched_tokens
    )
    assert (
        five.compilation_config.cudagraph_capture_sizes
        == seven.compilation_config.cudagraph_capture_sizes
    )
    # Without adaptive verification a decode graph holds one query length.
    assert seven.get_decode_cudagraph_query_lens(1 + LONG) == {
        1 + TRAINED_BLOCK: max_num_seqs,
        1 + LONG: MAX_LONG_REQUESTS,
    }
    assert five.get_decode_cudagraph_query_lens(1 + TRAINED_BLOCK) == {
        1 + TRAINED_BLOCK: max_num_seqs
    }
