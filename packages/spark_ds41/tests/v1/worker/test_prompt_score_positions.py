# SPDX-License-Identifier: Apache-2.0
"""A mixed batch must preserve the offset of every requested prompt score."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spark_ds41.sampling import prompt_logprob as prompt


@pytest.mark.parametrize("start", [0, 1, 2, 3, 5, 6, 9])
def test_prompt_start_spans_chunks_and_reordered_slots(monkeypatch, start):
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
    lens = np.array([3, 7, 0, 7])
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
        expected = tokens[slot, skip + 1 : 7].tolist()
        if not expected:
            assert name not in result
            continue
        rows = result[name]
        assert rows.logprob_token_ids[:, 0].tolist() == expected
        assert rows.logprobs[:, 0].tolist() == [-x for x in expected]
        assert rows.selected_token_ranks.tolist() == [1] * len(expected)
