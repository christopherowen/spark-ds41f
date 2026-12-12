# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression for source-layer block selection during short prefills."""

import pytest
import torch

from vllm.platforms import current_platform

if not (
    current_platform.is_cuda() and current_platform.is_device_capability_family(120)
):
    pytest.skip("TileLang V4.1 kernels target SM120/SM121", allow_module_level=True)

pytest.importorskip("tilelang")

from spark_ds41.tilelang.indexer import (  # noqa: E402
    CANDIDATE_BLOCK,
    CANDIDATE_BLOCKS,
    indexer_topk_gather32_v41,
)


def test_short_prefill_preserves_all_candidate_blocks():
    # Keep the 1M score stride and 256-row chunk of the source layer. Every
    # positive block fits, including partial tails, and the last warp has no
    # selected entries. It must not reuse the scan while slower warps read it.
    width, rows, repeats = 1048576, 256, 4096
    topk, group = CANDIDATE_BLOCKS, CANDIDATE_BLOCK
    gather = indexer_topk_gather32_v41(width, topk, group)
    i32 = dict(device="cuda", dtype=torch.int32)
    starts = torch.tensor([1345, 2113, 1921, 2305], **i32)
    lengths = (starts[:, None] + torch.arange(rows // 4, **i32)).flatten()
    active = torch.tensor([width], **i32)
    scores = torch.empty((rows, width), device="cuda", dtype=torch.bfloat16)
    scores[:, :2560] = 1
    slots = torch.arange(topk, **i32)[None, :]
    superblocks = torch.where(slots * 32 < lengths[:, None], slots, -1)
    expected = torch.where(slots * group < lengths[:, None], slots, -1)
    indices = torch.empty_like(expected)
    values = torch.empty_like(indices, dtype=scores.dtype)
    counts = torch.empty_like(lengths)
    faults = torch.zeros_like(lengths)
    for _ in range(repeats):
        gather(scores, superblocks, lengths, active, indices, values, counts)
        faults.add_((counts != lengths) | (indices != expected).any(dim=1))

    failures = faults.sum().item()
    assert failures == 0, (
        f"{failures} of {rows * repeats} source rows lost candidates or had "
        f"incorrect position counts. Affected lengths {lengths[faults > 0].tolist()}"
    )
