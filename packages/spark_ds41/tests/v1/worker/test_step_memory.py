# SPDX-License-Identifier: Apache-2.0
"""Prompts of any length take their memory from one block, taken once at the start."""
import os
import random
import subprocess
import sys

import pytest
import torch

from spark_ds41.worker import step_memory

HIDDEN = 40960  # bytes a row of the four streams' hidden states
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    for name, value in dict(_needs={}, _anchor=None, _rows=0, _reserved=0, _beside=0, _last_rows=0).items():
        monkeypatch.setattr(step_memory, name, value)


def test_the_need_of_the_largest_step_comes_from_the_measured_ones():
    assert step_memory.need(4095) == 0
    step_memory._needs[1536] = 1000 + 10 * 1536
    assert step_memory.need(3072) == 2 * step_memory._needs[1536]  # one size: at most in proportion
    step_memory._needs[3072] = 1000 + 10 * 3072
    step_memory._needs[6144] = 1  # took its memory from the slots
    assert step_memory.need(4095) == 1000 + 10 * 4095
    assert step_memory.need(3072) == step_memory._needs[3072]


def test_nothing_happens_without_a_measured_step(monkeypatch):
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: pytest.fail("nothing to take"))
    assert step_memory.take(4095, "cuda") == 0
    assert not step_memory.beside(100)


def _step(rows: int) -> None:
    """Buffers like those of a prompt step: some go by the rows, some do not, some outlive others."""
    block = lambda nbytes: torch.empty(max(1, nbytes), dtype=torch.uint8, device="cuda")
    streams = block(HIDDEN * rows)
    for _ in range(4):
        product, rows_of_table = block(32768 * rows), block(HIDDEN * rows)
        part = block(5120 * rows)
        fixed = block(5 << 20)
        del product
        out = block(10240 * rows)
        del rows_of_table, part, fixed
        streams = block(HIDDEN * rows)
        del out
    scores = block(min(rows, 256) * 129280 * 4)
    del scores, streams


def _lengths(order: str) -> list[int]:
    rising = [*range(50, 4096, 60), 4095]
    random.seed(3)
    return {"rising": rising, "falling": rising[::-1], "mixed": random.sample(rising, len(rising))}[order] * 2


@needs_cuda
@pytest.mark.parametrize("order", ["rising", "falling", "mixed"])
def test_no_order_of_lengths_takes_a_second_block(order):
    code = f"""
import sys; sys.path[:0] = {[os.path.dirname(__file__)]!r}
import torch
import test_step_memory as t
from spark_ds41.worker import step_memory as m
torch.zeros(1, device="cuda")
def kept(): return m._from_driver() >> 20
if sys.argv[1] == "block":
    for rows in (1536, 3072):
        with m.measured(rows): t._step(rows)
        torch.cuda.empty_cache()
    size = m.take(4095, "cuda") >> 20
    first = kept()
    torch.cuda.empty_cache()
    assert kept() == first >= size  # emptying the cache leaves it
for rows in t._lengths({order!r}):
    assert not m.beside(rows)
    t._step(rows)
print("kept", kept())
"""
    def kept(arm):
        done = subprocess.run([sys.executable, "-c", code, arm], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-2000:]
        return int(done.stdout.split()[-1])

    with_block, without = kept("block"), kept("without")
    assert with_block < 900
    if order == "rising":
        assert without > 3 * with_block  # what this is for


@needs_cuda
def test_a_step_that_does_not_fit_is_logged_and_flushed(monkeypatch):
    with step_memory.measured(100):
        torch.empty(100 * HIDDEN * 10, dtype=torch.uint8, device="cuda")
    assert step_memory.take(100, "cuda") > 0
    warned = []
    monkeypatch.setattr(step_memory.logger, "warning", lambda text, *args: warned.append(text % args))
    assert not step_memory.beside(90)
    large = torch.empty(300 << 20, dtype=torch.uint8, device="cuda")  # the step of 90 rows took more than it should
    del large
    assert step_memory.beside(20) and "after a step of 90 rows" in warned[0]
    assert step_memory.beside(20) and len(warned) == 1  # said once
    torch.cuda.empty_cache()
    assert not step_memory.beside(20)


@needs_cuda
def test_prompt_scores_in_pieces_have_the_same_bits():
    """The scores of a prompt do not depend on how many rows of logits are made at a time."""
    from types import SimpleNamespace

    from spark_ds41.sampling import prompt_logprob as prompt
    from spark_ds41.tilelang.vocab import prepare_bf16_head, project_head

    vocab, width, rows = 32320, 256, 1100
    generator = torch.Generator(device="cuda").manual_seed(7)
    layer = SimpleNamespace(weight=(torch.randn(vocab, width, generator=generator, device="cuda") * 0.05).bfloat16())
    prepare_bf16_head(layer, torch.float32)
    hidden = torch.randn(rows, width, generator=generator, device="cuda").bfloat16()
    ids = torch.randint(0, vocab, (rows,), generator=generator, device="cuda")
    most = 0

    def logits(x):
        nonlocal most
        most = max(most, len(x))
        return project_head(layer, x)

    got = prompt.compute_prompt_logprobs_with_chunking(ids, hidden, logits, 5)
    assert most == prompt.CHUNK_SIZE == 256
    whole = prompt.CHUNK_SIZE
    try:
        prompt.CHUNK_SIZE = 1024
        expected = prompt.compute_prompt_logprobs_with_chunking(ids, hidden, logits, 5)
    finally:
        prompt.CHUNK_SIZE = whole
    assert most == 1024
    for a, b in zip(got, expected):
        assert torch.equal(a, b)
