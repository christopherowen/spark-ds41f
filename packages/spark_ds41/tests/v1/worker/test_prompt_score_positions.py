# SPDX-License-Identifier: Apache-2.0
"""A mixed batch must preserve the offset of every requested prompt score."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spark_ds41.sampling import prompt_logprob as prompt


@pytest.mark.parametrize("start", [0, 1, 2, 3, 5, 6, 9])
@pytest.mark.parametrize("last_chunk", [4, 1])
def test_prompt_start_spans_chunks_and_reordered_slots(monkeypatch, start, last_chunk):
    worker = prompt.PromptLogprobsWorker(4, torch.device("cpu"))
    for name, slot, skip in [("target", 3, start), ("other", 1, 0)]:
        worker.add_request(name, slot, SimpleNamespace(
            prompt_logprobs=1, prompt_logprob_start=skip, prompt_logprob_token_ids=None
        ))

    def gather(n, loc, mapping, computed, tokens):
        return torch.cat([
            tokens[slot, computed[slot] + 1 : computed[slot] + 1 + length]
            for slot, length in zip(mapping, loc.diff())
        ]).long()

    def score(ids, hidden, fn, k, mode):
        scores = torch.stack([ids, ids + 100], 1)
        return scores, -scores.float(), torch.ones_like(ids)

    monkeypatch.setattr(prompt, "get_prompt_logprobs_token_ids", gather)
    monkeypatch.setattr(prompt, "compute_prompt_logprobs_with_chunking", score)
    # In a mixed decode the last prompt token may share its request's
    # query interval with three speculative positions.
    lens = np.array([3, 7, 0, 3 + last_chunk])
    tokens = torch.arange(64).view(4, 16)

    def chunk(slots, done, width):
        # The first request is already decoding, with a variable draft width.
        lengths = np.array([width] + [3 if not done else 4] * 2)
        offsets = np.r_[0, lengths.cumsum()]
        batch = SimpleNamespace(
            num_tokens=int(offsets[-1]), idx_mapping_np=np.array(slots),
            idx_mapping=torch.tensor(slots), query_start_loc_np=offsets,
            query_start_loc=torch.tensor(offsets), num_scheduled_tokens=lengths,
            prefill_len_np=lens[slots], num_computed_prefill_tokens_np=np.array([3, done, done]),
            req_ids=[{0: "decode", 3: "target", 1: "other"}[i] for i in slots],
        )
        return worker.compute_prompt_logprobs(
            None, torch.empty(batch.num_tokens, 1), batch, tokens,
            torch.tensor([4, done, 0, done]), lens,
        )

    assert not chunk([0, 1, 3], 0, 5)
    result = chunk([0, 3, 1], 3, 2)
    assert "decode" not in result
    for name, slot, skip in [("target", 3, start), ("other", 1, 0)]:
        expected = tokens[slot, skip + 1 : lens[slot]].tolist()
        if not expected:
            assert name not in result
            continue
        rows = result[name]
        assert rows.logprob_token_ids[:, 0].tolist() == expected
        assert rows.logprobs[:, 0].tolist() == [-x for x in expected]
        assert rows.selected_token_ranks.tolist() == [1] * len(expected)


@pytest.mark.parametrize("drafts", [0, 1, 3, 4])
def test_one_token_echo_has_no_prompt_score_rows(monkeypatch, drafts):
    worker = prompt.PromptLogprobsWorker(4, torch.device("cpu"))
    worker.add_request("hello", 3, SimpleNamespace(
        prompt_logprobs=1, prompt_logprob_start=0, prompt_logprob_token_ids=None
    ))
    # Two live decodes, then a one-token prefill. The API supplies the
    # leading None. Every row produced here would shift the sampled scores.
    starts = np.array([0, 4, 7, 8 + drafts])
    lens = np.array([5, 8, 0, 1])
    slots = np.array([1, 0, 3])
    n = int(starts[-1])
    batch = SimpleNamespace(
        num_tokens=n, idx_mapping_np=slots, idx_mapping=torch.tensor(slots),
        query_start_loc_np=starts, query_start_loc=torch.tensor(starts),
        num_scheduled_tokens=np.diff(starts), prefill_len_np=lens[slots],
        num_computed_prefill_tokens_np=np.array([8, 5, 0]),
        req_ids=["peer1", "peer2", "hello"],
    )
    ids = torch.arange(n * 2).reshape(n, 2)
    monkeypatch.setattr(prompt, "get_prompt_logprobs_token_ids", lambda *args: ids[:, 0])
    monkeypatch.setattr(prompt, "compute_prompt_logprobs_with_chunking",
                        lambda *args: (ids, -ids.float(), torch.ones(n)))
    assert worker.compute_prompt_logprobs(
        None, torch.empty(n, 1), batch, torch.empty(4, 32),
        torch.tensor([6, 10, 0, 0]), lens,
    ) == {}
