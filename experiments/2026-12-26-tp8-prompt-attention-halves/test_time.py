# SPDX-License-Identifier: Apache-2.0
"""What the second launch of three kernels costs: prompt attention, WO-A and WO-B of a
rank's rows in one piece and in two, on one GPU."""

import statistics

import pytest
import torch
from tests.kernels.attention.test_prompt_attention_split import (
    DEVICE,
    _paths,
    projection,  # noqa: F401  # a fixture
)

REPEATS, FLUSH_BYTES, NOISE = 30, 128 << 20, 1.5


@pytest.mark.parametrize("idx_width", [0, 512])
@pytest.mark.parametrize("rows", [3672, 4096])
def test_time(monkeypatch, projection, rows, idx_width):
    whole, split, head = _paths(monkeypatch, projection, rows, idx_width)
    flush = torch.zeros(FLUSH_BYTES, dtype=torch.uint8, device=DEVICE)
    marks = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    cases = {"whole": whole, "halves": split, "whole again": whole}
    times = {n: [] for n in cases}
    names = list(cases)
    for turn in range(REPEATS + 2):
        for n in names[turn % 3 :] + names[: turn % 3]:
            flush.add_(1)
            torch.cuda.synchronize()
            marks[0].record()
            cases[n]()
            marks[1].record()
            torch.cuda.synchronize()
            if turn >= 2:
                times[n].append(marks[0].elapsed_time(marks[1]))
    ms = {n: statistics.median(t) for n, t in times.items()}
    noise = 100 * abs(ms["whole again"] / ms["whole"] - 1)
    print(
        f"\nTIME {rows} rows, index {idx_width}: whole {ms['whole']:.3f} ms, halves ({head}+{rows - head}) {ms['halves']:.3f} ms, "
        f"cost {ms['halves'] - ms['whole']:+.3f} ms, noise {noise:.1f}%",
        flush=True,
    )
    assert noise <= NOISE, "the clock is unusable"
