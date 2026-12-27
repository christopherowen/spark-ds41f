# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import pytest
import torch

from spark_ds41.sampling.tilelang_inputs import STOP_COLUMNS
from vllm.v1.worker.gpu.input_batch import (
    DeadRows,
    combine_sampled_and_draft_tokens,
    get_num_sampled_and_rejected,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _combine(dead_rows):
    dev = "cuda"
    # Two decode requests (slots 3 and 1) with 5 drafts each, one prefill.
    idx_mapping = torch.tensor([3, 1, 0], dtype=torch.int32, device=dev)
    query_start_loc = torch.tensor([0, 6, 12, 20], dtype=torch.int32, device=dev)
    seq_lens = torch.tensor([106, 206, 8], dtype=torch.int32, device=dev)
    prefill_len = torch.tensor([50, 100, 0, 100], dtype=torch.int32, device=dev)
    last_sampled = torch.tensor([10, 11, 12, 13], dtype=torch.int32, device=dev)
    draft_tokens = torch.arange(20, dtype=torch.int32, device=dev).view(4, 5) + 100
    cu_num_logits = torch.tensor([0, 6, 12, 13], dtype=torch.int32, device=dev)
    input_ids = torch.zeros(24, dtype=torch.int32, device=dev)
    combine_sampled_and_draft_tokens(
        input_ids, idx_mapping, last_sampled, query_start_loc, seq_lens,
        prefill_len, draft_tokens, cu_num_logits, 13, 1, dead_rows=dead_rows,
    )
    return input_ids


def test_dead_rows_mark_rows_past_the_survival_cut():
    dev = "cuda"
    confidence = torch.ones(4, 5, dtype=torch.float32, device=dev)
    # Slot 3: survival 0.9, 0.72, 0.36, ... -> cut 2 at tau 0.5.
    confidence[3] = torch.tensor([0.9, 0.8, 0.5, 0.9, 0.9])
    # Slot 1: first draft already below tau -> cut 0.
    confidence[1] = torch.tensor([0.4, 0.9, 0.9, 0.9, 0.9])
    is_padding = torch.zeros(24, dtype=torch.bool, device=dev)
    cut = torch.empty(3, dtype=torch.int32, device=dev)
    ids_dead = _combine(DeadRows(confidence, is_padding, cut, math.log(0.5)))
    ids_plain = _combine(None)
    assert torch.equal(ids_dead, ids_plain)
    assert cut.tolist() == [2, 0, 9]  # the prefill request is never clamped
    expected = torch.zeros(24, dtype=torch.bool)
    expected[3:6] = True    # request 0: rows of drafts 3-5
    expected[7:12] = True   # request 1: rows of drafts 1-5
    assert torch.equal(is_padding.cpu(), expected)


STOP, OTHER = 7, 9
ALL_LIVE = -float("inf")


def _stops(**by_slot):
    stops = torch.full((4, STOP_COLUMNS), -1, dtype=torch.int32, device="cuda")
    for slot, ids in by_slot.items():
        stops[int(slot[1:]), : len(ids)] = torch.tensor(ids, dtype=torch.int32)
    return stops


def _cut(drafts, last, stops, log_tau=ALL_LIVE, confidence=None, padded_rows=0):
    """Two decoding requests in slots 3 and 1 with 5 drafts each and a prompt chunk in
    slot 0: the ids, the dead rows and the cut."""
    dev = "cuda"
    if confidence is None:
        confidence = torch.full((4, 5), 0.5, device=dev)
    padding = torch.zeros(24, dtype=torch.bool, device=dev)
    cut = torch.empty(3, dtype=torch.int32, device=dev)
    ids = torch.zeros(24, dtype=torch.int32, device=dev)
    combine_sampled_and_draft_tokens(
        ids,
        torch.tensor([3, 1, 0], dtype=torch.int32, device=dev),
        torch.tensor(last, dtype=torch.int32, device=dev),
        torch.tensor([0, 6, 12, 20], dtype=torch.int32, device=dev),
        torch.tensor([106, 206, 8], dtype=torch.int32, device=dev),
        torch.tensor([50, 100, 0, 100], dtype=torch.int32, device=dev),
        torch.tensor(drafts, dtype=torch.int32, device=dev),
        torch.tensor([0, 6, 12, 13], dtype=torch.int32, device=dev),
        13, 1,
        dead_rows=DeadRows(
            confidence, padding, cut, log_tau, padded_rows=padded_rows, stops=stops
        ),
    )  # fmt: skip
    return ids.tolist(), [i for i, dead in enumerate(padding.tolist()) if dead], cut.tolist()


PLAIN = [[STOP] * 5, [21, 22, 23, 24, 25], [STOP] * 5, [31, 32, 33, 34, 35]]


def test_drafts_are_cut_at_a_stop_token():
    drafts = [row[:] for row in PLAIN]
    drafts[3] = [31, 32, STOP, 34, STOP]
    last = [STOP, 11, STOP, 13]
    whole, none, _ = _cut(drafts, last, None)
    assert none == []
    # Slot 3 stops at its third draft: that row and the two after it are dead. The
    # other request, whose slot has no stop token, and the prompt's are untouched.
    ids, dead, cut = _cut(drafts, last, _stops(s3=[STOP], s0=[STOP]))
    assert (ids, dead, cut) == (whole, [3, 4, 5], [2, 5, 9])
    # Any of several stop tokens cuts, the earliest one first.
    ids, dead, cut = _cut(drafts, last, _stops(s3=[OTHER, STOP, 32], s1=[25, 21]))
    assert (ids, dead, cut) == (whole, [2, 3, 4, 5, 7, 8, 9, 10, 11], [1, 0, 9])
    # Without its stop token (ignore_eos, min_tokens) nothing is cut, and an empty
    # column matches no draft, not even one that was never made.
    drafts[3][3] = -1
    assert _cut(drafts, last, _stops())[1:] == ([], [5, 5, 9])


def test_the_lower_of_the_two_cuts_holds():
    drafts = [row[:] for row in PLAIN]
    drafts[3] = [31, 32, 33, STOP, 35]
    stops = _stops(s3=[STOP])
    last = [10, 11, 12, 13]
    # Survival 0.5, 0.25, 0.125, ...
    assert _cut(drafts, last, stops, math.log(0.2))[1:] == (
        [3, 4, 5, 9, 10, 11], [2, 2, 9],
    )  # fmt: skip
    assert _cut(drafts, last, stops, math.log(0.01))[1:] == ([4, 5], [3, 5, 9])


def test_a_step_under_way_when_the_answer_ended_has_no_live_row():
    stops = _stops(s3=[OTHER, STOP], s0=[STOP])
    # Slot 3's last token ended its answer; the prompt chunk's slot (0) holds what the
    # slot's previous request sampled last, which says nothing about this one.
    ids, dead, cut = _cut(PLAIN, [STOP, 11, 12, STOP], stops)
    assert ids == _cut(PLAIN, [STOP, 11, 12, STOP], None)[0]
    assert (dead, cut) == ([0, 1, 2, 3, 4, 5], [0, 5, 9])
    # The same when the kernel lays the padding out itself.
    _, dead, cut = _cut(PLAIN, [STOP, 11, 12, STOP], stops, padded_rows=24)
    assert (dead, cut) == ([0, 1, 2, 3, 4, 5, 20, 21, 22, 23], [0, 5, 9])
    # Another request's stop token, or none, ends nothing.
    assert _cut(PLAIN, [STOP, STOP, 12, 13], stops)[1:] == ([], [5, 5, 9])
    assert _cut(PLAIN, [STOP, 11, 12, STOP], _stops())[1:] == ([], [5, 5, 9])


def test_a_cut_commits_the_tokens_the_whole_step_would_have():
    """Whatever the verification says, up to the end token both steps commit the same
    tokens, and the cut one commits none past it."""
    dev = "cuda"
    drafts = [row[:] for row in PLAIN]
    drafts[3] = [31, 32, STOP, 34, 35]
    cut = torch.tensor(_cut(drafts, [10, 11, 12, 13], _stops(s3=[STOP]))[2][:2])
    for accepted in range(6):
        # The verifier's tokens: the accepted drafts, then its own choice.
        said = [*drafts[3][:accepted], 40 + accepted]
        num = torch.tensor([accepted + 1, 6], dtype=torch.int32, device=dev)
        args = (
            num,
            torch.tensor([106, 206], dtype=torch.int32, device=dev),
            torch.tensor([0, 6, 12], dtype=torch.int32, device=dev),
            torch.tensor([0, 1], dtype=torch.int32, device=dev),
            torch.tensor([10, 10], dtype=torch.int32, device=dev),
        )
        whole, _ = get_num_sampled_and_rejected(*args)
        part, rejected = get_num_sampled_and_rejected(
            *args, dead_row_cut=cut.to(torch.int32).to(dev)
        )
        whole, part = whole.tolist(), part.tolist()
        end = said.index(STOP) + 1 if STOP in said else len(said)
        assert said[: whole[0]][:end] == said[: part[0]]
        assert part[1] == whole[1] == 6
        assert rejected.tolist() == [6 - part[0], 0]


def test_dead_row_cut_clamps_committed_tokens():
    dev = "cuda"
    num_sampled = torch.tensor([6, 1, 4], dtype=torch.int32, device=dev)
    seq_lens = torch.tensor([106, 206, 306], dtype=torch.int32, device=dev)
    cu_num_logits = torch.tensor([0, 6, 12, 18], dtype=torch.int32, device=dev)
    idx_mapping = torch.tensor([0, 1, 2], dtype=torch.int32, device=dev)
    prefill_len = torch.tensor([10, 10, 10], dtype=torch.int32, device=dev)
    cut = torch.tensor([2, 0, 6], dtype=torch.int32, device=dev)
    sampled, rejected = get_num_sampled_and_rejected(
        num_sampled, seq_lens, cu_num_logits, idx_mapping, prefill_len,
        dead_row_cut=cut,
    )
    assert sampled.tolist() == [3, 1, 4]
    assert rejected.tolist() == [3, 5, 2]


def test_input_buffers_reuse_and_contiguous_logits_rows(monkeypatch):
    from dataclasses import replace

    from spark_ds41.sampling import tilelang_inputs
    from vllm.v1.worker.gpu.input_batch import (
        InputBatch,
        InputBuffers,
        expand_idx_mapping,
    )

    dev = torch.device("cuda")
    buffers = InputBuffers(max_num_reqs=8, max_num_tokens=32, device=dev)
    idx_mapping = torch.tensor([3, 1], dtype=torch.int64, device=dev)
    query_start_loc = torch.tensor([0, 4, 8], dtype=torch.int32, device=dev)
    seq_lens = torch.tensor([20, 30], dtype=torch.int32, device=dev)
    prefill_len = torch.tensor([5, 5, 5, 5], dtype=torch.int32, device=dev)
    last_sampled = torch.tensor([10, 11, 12, 13], dtype=torch.int64, device=dev)
    draft_tokens = torch.arange(12, dtype=torch.int64, device=dev).view(4, 3) + 100

    logits_indices = combine_sampled_and_draft_tokens(
        buffers.input_ids,
        idx_mapping,
        last_sampled,
        query_start_loc,
        seq_lens,
        prefill_len,
        draft_tokens,
        query_start_loc,
        8,
        1,
        out=buffers.logits_indices,
    )
    assert logits_indices.data_ptr() == buffers.logits_indices.data_ptr()
    assert logits_indices.tolist() == list(range(8))

    exp_idx, exp_pos = expand_idx_mapping(
        idx_mapping,
        8,
        query_start_loc,
        4,
        out=(buffers.expanded_idx_mapping, buffers.expanded_local_pos),
    )
    assert exp_idx.data_ptr() == buffers.expanded_idx_mapping.data_ptr()
    assert exp_pos.data_ptr() == buffers.expanded_local_pos.data_ptr()
    assert exp_idx.tolist() == [3, 3, 3, 3, 1, 1, 1, 1]
    assert exp_pos.tolist() == [0, 1, 2, 3, 0, 1, 2, 3]

    batch = InputBatch.make_dummy(2, 8, buffers)
    batch.logits_indices = logits_indices
    batch.cu_num_logits = query_start_loc
    batch._logits_rows_contiguous = True
    batch._deferred_expand_max_len = 4

    def _forbid_logits_rows(*args, **kwargs):
        raise AssertionError("tilelang_inputs.logits_rows should not be called")

    monkeypatch.setattr(tilelang_inputs, "logits_rows", _forbid_logits_rows)
    ids_view, pos_view = batch.logits_rows()
    assert ids_view.data_ptr() == batch.input_ids.data_ptr()
    assert pos_view.data_ptr() == batch.positions.data_ptr()
    assert ids_view.shape == (8,)
    assert pos_view.shape == (8,)

    # dataclasses.replace must not inherit _logits_rows_contiguous or _logits_rows.
    replaced = replace(batch, num_reqs=1)
    assert not replaced._logits_rows_contiguous
    assert replaced._logits_rows is None

    # Lazy expansion populates expanded_idx_mapping/expanded_local_pos into buffers.
    buffers.expanded_idx_mapping.zero_()
    buffers.expanded_local_pos.zero_()
    batch.idx_mapping = idx_mapping
    batch.ensure_expanded_idx_mapping(buffers)
    assert batch._deferred_expand_max_len is None
    assert batch.expanded_idx_mapping.data_ptr() == buffers.expanded_idx_mapping.data_ptr()
    assert batch.expanded_idx_mapping.tolist() == [3, 3, 3, 3, 1, 1, 1, 1]
    assert batch.expanded_local_pos.tolist() == [0, 1, 2, 3, 0, 1, 2, 3]


def test_sample_contiguous_fastpath_skips_gather_and_lazy_expands_on_fallback(
    monkeypatch,
):
    from types import SimpleNamespace

    from spark_ds41.sampling import tilelang_inputs
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    dev = torch.device("cuda")
    buffers = InputBuffers(max_num_reqs=4, max_num_tokens=16, device=dev)
    batch = InputBatch.make_dummy(2, 6, buffers)
    batch.idx_mapping = torch.tensor([2, 0], dtype=torch.int64, device=dev)
    batch.cu_num_logits = torch.tensor([0, 3, 6], dtype=torch.int32, device=dev)
    batch.logits_indices = torch.arange(6, dtype=torch.int64, device=dev)
    batch.num_draft_tokens = 4
    batch._logits_rows_contiguous = True
    batch._deferred_expand_max_len = 3

    hidden_states = torch.randn(8, 32, dtype=torch.bfloat16, device=dev)

    def _forbid_gather(*args, **kwargs):
        raise AssertionError("gather_hidden_rows should not be called")

    monkeypatch.setattr(tilelang_inputs, "gather_hidden_rows", _forbid_gather)

    captured_hidden = {}

    def _fake_verify_greedily(sample_hidden, input_batch, sink_flags):
        captured_hidden["tensor"] = sample_hidden
        return SamplerOutput(
            sampled_token_ids=torch.zeros((2, 3), dtype=torch.int64, device=dev),
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=torch.ones(2, dtype=torch.int32, device=dev),
            num_rejected=torch.zeros(2, dtype=torch.int32, device=dev),
        )

    runner = SimpleNamespace(
        sink=None,
        batch_sharder=None,
        input_buffers=buffers,
        _verifies_greedily=lambda ib, go: go is None,
        _verify_greedily=_fake_verify_greedily,
        model=SimpleNamespace(
            compute_logits=lambda hs: torch.zeros((hs.shape[0], 16), device=dev)
        ),
        sampler=lambda logits, ib: SamplerOutput(
            sampled_token_ids=torch.zeros((2, 1), dtype=torch.int64, device=dev),
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=torch.ones(2, dtype=torch.int32, device=dev),
            num_rejected=torch.zeros(2, dtype=torch.int32, device=dev),
        ),
        rejection_sampler=None,
    )

    # 1. Greedy verification path: slices hidden_states[:6] without gather or expand.
    GPUModelRunner.sample(runner, hidden_states, batch, grammar_output=None)
    assert captured_hidden["tensor"].data_ptr() == hidden_states.data_ptr()
    assert captured_hidden["tensor"].shape == (6, 32)
    assert batch._deferred_expand_max_len == 3

    # 2. Non-greedy fallback path: lazily runs ensure_expanded_idx_mapping before sampling.
    runner._verifies_greedily = lambda ib, go: False
    GPUModelRunner.sample(runner, hidden_states, batch, grammar_output=None)
    assert batch._deferred_expand_max_len is None
    assert batch.expanded_idx_mapping.tolist() == [2, 2, 2, 0, 0, 0]
    assert batch.expanded_local_pos.tolist() == [0, 1, 2, 0, 1, 2]
