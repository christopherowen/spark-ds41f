# SPDX-License-Identifier: Apache-2.0
"""The workers' side of a prompt that is cached to its last token."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spark_ds41.runner.mixin import SparkModelRunnerMixin
from spark_ds41.runner.prompt_rows import MAX_ENDS, PromptRow, PromptRows
from spark_ds41.spec_decode.dflash import DFlashSpeculator
from spark_ds41.tilelang.compress import STATE

PAGE = 8
HIDDEN = 16


def make_ring(blocks=6):
    return SimpleNamespace(block_size=PAGE, kv_cache=torch.randn(blocks, PAGE * STATE))


class Runner(SparkModelRunnerMixin):
    """The mixin over an ``execute_model`` that only leaves a step's state behind."""

    def __init__(self, rings):
        names = [[f"ring{g}.{i}" for i in range(len(r))] for g, r in enumerate(rings)]
        context = {n: c for ns, r in zip(names, rings) for n, c in zip(ns, r)}
        self.vllm_config = SimpleNamespace(
            compilation_config=SimpleNamespace(static_forward_context=context)
        )
        self.kv_cache_config = SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(layer_names=["dense"])]
            + [SimpleNamespace(layer_names=n) for n in names]
        )
        self.rings = rings
        self.columns = torch.randn(32, 4)
        self.restored = []
        self.model = SimpleNamespace(
            lm_head=object(),
            get_sink_residual_columns=lambda: self.columns,
            restore_prompt_row=lambda *args: self.restored.append(args),
        )
        self.speculator = object.__new__(DFlashSpeculator)
        self.flags = []

    def _ring_kv_groups(self):
        return [False] + [True] * len(self.rings)

    def execute_model(self, scheduler_output):
        self.flags.append(self.speculator.context_rows_restored)
        self._spark_begin_prefill_layer_segment(scheduler_output)
        self.execute_model_state = scheduler_output.state


def step(hidden, counts, **rows):
    starts = np.concatenate(([0], np.cumsum(list(counts.values()))))
    batch = SimpleNamespace(req_ids=list(counts), query_start_loc_np=starts)
    return SimpleNamespace(
        num_scheduled_tokens=counts,
        state=SimpleNamespace(hidden_states=hidden, input_batch=batch),
        **rows,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_a_kept_row_comes_back_bit_for_bit(dtype):
    rings = [[make_ring(), make_ring()], [make_ring()]]
    runner = Runner(rings)
    hidden = torch.randn(9, HIDDEN).to(dtype)
    sent = hidden.clone()
    # The second request of the step ends an odd prompt of 1003 tokens, the third an
    # even one, which no next step pairs with.
    odd = PromptRow("b", 5, 1002, (2, 4))
    even = PromptRow("c", MAX_ENDS - 1, 511, ())
    runner.execute_model(step(hidden, {"a": 4, "b": 3, "c": 2}, kept_prompt_rows=[odd, even]))
    columns = runner.columns.clone()
    first = 1002 % PAGE * STATE
    pairs = [
        ring.kv_cache[block, first : first + STATE].clone()
        for block, group in zip((2, 4), rings)
        for ring in group
    ]
    assert not runner.restored

    # The donor and other requests go on writing.
    hidden.zero_()
    runner.columns.zero_()
    for group in rings:
        for ring in group:
            ring.kv_cache.normal_()
    before = [[ring.kv_cache.clone() for ring in group] for group in rings]

    repeat = PromptRow("d", 5, 1002, (1, 3))
    runner.execute_model(step(hidden, {"d": 3}, restored_prompt_row=repeat))
    ((request_id, row, sink),) = runner.restored
    assert request_id == "d"
    assert row.dtype == dtype and torch.equal(row, sent[6])
    assert torch.equal(sink, columns[6])
    expected = iter(pairs)
    for block, group, old in zip((1, 3), rings, before):
        for ring, was in zip(group, old):
            assert torch.equal(ring.kv_cache[block, first : first + STATE], next(expected))
            was[block, first : first + STATE] = ring.kv_cache[block, first : first + STATE]
            assert torch.equal(ring.kv_cache, was)  # and nothing else changed

    repeat = PromptRow("e", MAX_ENDS - 1, 511, ())
    runner.execute_model(step(hidden, {"e": 2}, restored_prompt_row=repeat))
    assert torch.equal(runner.restored[-1][1], sent[8])
    assert torch.equal(runner.restored[-1][2], columns[8])


def test_only_a_restored_step_leaves_the_drafters_context_alone():
    runner = Runner([[make_ring()]])
    hidden = torch.randn(4, HIDDEN)
    row = PromptRow("a", 0, 7, ())
    runner.execute_model(step(hidden, {"a": 4}, kept_prompt_rows=[row]))
    runner.execute_model(step(hidden, {"b": 2}, restored_prompt_row=row))
    runner.execute_model(step(hidden, {"b": 1}))
    assert runner.flags == [False, True, False]


def test_a_model_without_the_sink_detector_keeps_no_columns():
    rows = PromptRows(torch.zeros(1, HIDDEN), None, [])
    row = PromptRow("a", 3, 9, ())
    rows.keep(row, torch.ones(2, HIDDEN), None, 1)
    hidden, columns = rows.restore(row)
    assert columns is None and torch.equal(hidden, torch.ones(HIDDEN))
