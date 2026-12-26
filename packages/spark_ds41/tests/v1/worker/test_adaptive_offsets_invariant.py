# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression test: adaptive_offsets must never lay out more logits rows than a
request's query range holds (qsl_range >= cu_range per request).

Fault fixed: cu_range = capacities + bonus while qsl_range = capacities +
non_draft, so a request scheduled with non_draft < bonus (e.g. non_draft=0,
bonus=1) got one more logits row than its query range holds; combine then
placed the first logits row in the previous request's territory and the fused
greedy commit read the wrong row (temp-0 text divergence).

The fix counts the bonus row only when non_draft >= bonus. This test fails on
the unfixed kernel for the non_draft < bonus cases and passes with the fix.
"""
import pytest
import torch

from spark_ds41.sampling import tilelang_inputs

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

DEV = "cuda"


def _offsets(capacities, non_draft, bonus):
    n = len(capacities)
    cap = torch.tensor(capacities, dtype=torch.int32, device=DEV)
    nd = torch.tensor(non_draft, dtype=torch.int32, device=DEV)
    idx = torch.arange(n, dtype=torch.int32, device=DEV)
    cu = torch.zeros(n + 1, dtype=torch.int32, device=DEV)
    qsl = torch.zeros(n + 2, dtype=torch.int32, device=DEV)
    num_logits = int(sum(capacities)) + n * bonus
    width = max(capacities) + bonus if capacities else 1
    num_tokens = int(sum(capacities)) + int(sum(non_draft))
    tilelang_inputs.adaptive_offsets(cap, nd, cu, qsl, idx, num_logits, width, bonus, num_tokens, True)
    return cu.cpu().tolist(), qsl.cpu().tolist()[: n + 1]


CASES = [
    # (capacities, non_draft, bonus)
    ([3, 5], [0, 0], 1),    # fault condition: non_draft < bonus
    ([0, 4], [0, 0], 1),
    ([7, 0, 2], [0, 0, 0], 1),
    ([23, 1], [0, 0], 1),   # copy-draft width
    ([3, 5], [1, 1], 1),    # normal decode: unchanged behavior
    ([0, 4], [1, 1], 1),
    ([7, 0, 2], [1, 1, 1], 1),
    ([23, 1], [1, 1], 1),
    ([3, 5], [2, 2], 1),    # non_draft > bonus: qsl wider than cu
    ([23, 1], [2, 2], 1),
]


def test_qsl_range_never_smaller_than_cu_range():
    for capacities, non_draft, bonus in CASES:
        cu, qsl = _offsets(capacities, non_draft, bonus)
        for r in range(len(capacities)):
            cu_range = cu[r + 1] - cu[r]
            qsl_range = qsl[r + 1] - qsl[r]
            assert qsl_range >= cu_range, (
                f"caps={capacities} non_draft={non_draft} bonus={bonus} req={r}: "
                f"cu_range={cu_range} > qsl_range={qsl_range} (cu={cu} qsl={qsl})"
            )


def test_normal_case_unchanged():
    # non_draft >= bonus: cu must equal cumsum(capacities + bonus) exactly.
    capacities, non_draft, bonus = [3, 5], [1, 1], 1
    cu, qsl = _offsets(capacities, non_draft, bonus)
    assert cu == [0, 4, 10], cu
    assert qsl == [0, 4, 10], qsl
    capacities, non_draft, bonus = [23, 1], [2, 2], 1
    cu, qsl = _offsets(capacities, non_draft, bonus)
    assert cu == [0, 24, 26], cu
    assert qsl == [0, 25, 28], qsl


def _run_all():
    test_qsl_range_never_smaller_than_cu_range()
    test_normal_case_unchanged()
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    _run_all()
