# SPDX-License-Identifier: Apache-2.0
"""The scores of a prompt (``prompt_logprobs``) are made in pieces of 256 rows."""
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from spark_ds41.sampling import prompt_logprob as prompt
from vllm.v1.worker.gpu.sample import prompt_logprob as base

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

VOCAB = 129280


def test_vllm_scores_given_tokens_in_the_same_pieces():
    assert prompt.CHUNK_SIZE == base.CHUNK_SIZE == 256


@pytest.mark.parametrize("mode", ["raw_logprobs", "raw_logits"])
@pytest.mark.parametrize("rows", [255, 256, 257, 330, 560, 800, 1100, 2048])
def test_pieces_of_256_and_of_1024_rows_give_the_same_bits(rows, mode, monkeypatch):
    from spark_ds41.tilelang.vocab import prepare_bf16_head, project_head

    vocab, width = VOCAB // 4, 256
    generator = torch.Generator(device="cuda").manual_seed(rows)
    draw = lambda *shape: torch.randn(*shape, generator=generator, device="cuda")
    layer = SimpleNamespace(weight=(draw(vocab, width) * 0.05).bfloat16())
    prepare_bf16_head(layer, torch.float32)
    hidden = draw(rows, width).bfloat16()
    ids = torch.randint(0, vocab, (rows,), generator=generator, device="cuda")
    pieces: list[int] = []

    def logits(x):
        pieces.append(len(x))
        return project_head(layer, x)

    def scores(size):
        monkeypatch.setattr(prompt, "CHUNK_SIZE", size)
        pieces.clear()
        got = prompt.compute_prompt_logprobs_with_chunking(ids, hidden, logits, 5, mode)
        assert max(pieces) == min(rows, size) and sum(pieces) == rows
        return got

    for new, old in zip(scores(256), scores(1024)):
        assert torch.equal(new, old)


def _kept_and_peak(piece: int) -> tuple[int, int]:
    """MiB that PyTorch keeps after 14 prompts of 100 to 789 tokens with scores, and the most in use at once."""
    code = f"""
import torch
from spark_ds41.sampling import prompt_logprob as prompt
prompt.CHUNK_SIZE = {piece}
torch.zeros(1, device="cuda")
start = torch.cuda.memory_reserved()
for rows in range(100, 800, 53):
    ids = torch.arange(rows, device="cuda")
    hidden = torch.zeros((rows, 8), dtype=torch.bfloat16, device="cuda")
    prompt.compute_prompt_logprobs_with_chunking(
        ids, hidden, lambda x: torch.zeros((len(x), {VOCAB}), device="cuda"), 1)
print(rows, torch.cuda.memory_reserved() - start >> 20, torch.cuda.max_memory_allocated() >> 20)
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    rows, kept, peak = map(int, done.stdout.split()[-3:])
    assert rows == 789
    return kept, peak


def test_longer_and_longer_prompts_find_the_same_memory():
    kept, peak = _kept_and_peak(256)
    kept_before, peak_before = _kept_and_peak(1024)
    print(f"MiB kept {kept}, at once {peak}; in pieces of 1,024 rows {kept_before} and {peak_before}")
    logits = 256 * VOCAB * 4 >> 20
    assert logits <= peak < 1.2 * logits
    assert peak_before >= 789 * VOCAB * 4 >> 20
    # Two sizes of block at most: what the shorter prompts took, and a full piece.
    assert kept < 3 * logits
    assert kept_before > 3 * kept
