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
    INDEX_TOPK,
    IndexerTopK,
    indexer_topk_gather32_v41,
)


WIDTH = 1048576


def test_candidate_count_read_precedes_scan_reuse():
    # The race is rare even over millions of rows. Check the generated CUDA
    # as well, since automatic thread storage synchronization is disabled.
    gather = indexer_topk_gather32_v41(WIDTH, CANDIDATE_BLOCKS, CANDIDATE_BLOCK)
    source = gather.get_kernel_source()
    read = source.index("int total =")
    reuse = source.index("= pos_cnt;", read)
    assert "__syncthreads()" in source[read:reuse], (
        "The last warp can overwrite the shared block count before other warps read it"
    )


def test_short_prefill_preserves_all_candidate_blocks():
    # Keep the 1M score stride and 256-row chunk of the source layer. Every
    # positive block fits, including partial tails, and the last warp has no
    # selected entries. Exercise both surrounding selectors in launch order.
    rows, repeats = 256, 4096
    topk, group = CANDIDATE_BLOCKS, CANDIDATE_BLOCK
    select_super = IndexerTopK(WIDTH // 32, topk, extent_div=32)
    gather = indexer_topk_gather32_v41(WIDTH, topk, group)
    select_tokens = IndexerTopK(WIDTH, gather_scores=True)
    i32 = dict(device="cuda", dtype=torch.int32)
    bf16 = dict(device="cuda", dtype=torch.bfloat16)
    lengths = torch.arange(1921, 1921 + rows, **i32)
    active = torch.tensor([2560], **i32)
    scores = torch.empty((rows, WIDTH), **bf16)
    gen = torch.Generator(device="cuda").manual_seed(1122)
    scores[:, :2560] = torch.randint(0, 512, (rows, 2560), generator=gen, **i32)
    maxima = torch.empty((rows, WIDTH // 32), **bf16)
    maxima[:, :80] = scores[:, :2560].view(rows, 80, 32).amax(2)
    slots = torch.arange(topk, **i32)[None, :]
    expected_super = torch.where(slots * 32 < lengths[:, None], slots, -1)
    expected_blocks = torch.where(slots * group < lengths[:, None], slots, -1)
    visible = torch.arange(2560, **i32) < lengths[:, None]
    live = torch.where(visible, scores[:, :2560], -1.0)
    # Equal scores prefer earlier tokens. Winners are emitted in index order.
    winners = live.argsort(dim=1, descending=True, stable=True)[:, :INDEX_TOPK]
    expected_tokens = winners.sort(dim=1).values.int()
    superblocks = torch.empty_like(expected_super)
    blocks = torch.empty_like(expected_blocks)
    tokens = torch.empty_like(expected_tokens)
    super_values = torch.empty((rows, topk), **bf16)
    block_values = torch.empty_like(super_values)
    values = torch.empty((rows, INDEX_TOPK), **bf16)
    counts = torch.empty_like(lengths)
    scratch = [
        torch.empty(shape, dtype=dtype, device="cuda")
        for shape, dtype in select_super.scratch_specs(rows)
    ]
    faults = torch.zeros((4, rows), **i32)
    for _ in range(repeats):
        select_super.run(
            maxima, lengths, active, superblocks, super_values, scratch=scratch
        )
        gather(scores, superblocks, lengths, active, blocks, block_values, counts)
        select_tokens.run(scores, counts, None, tokens, values, gather=blocks)
        faults[0].add_((superblocks != expected_super).any(dim=1))
        faults[1].add_((blocks != expected_blocks).any(dim=1))
        faults[2].add_(counts != lengths)
        faults[3].add_((tokens != expected_tokens).any(dim=1))

    for stage, errors in zip(("superblock", "block", "count", "token"), faults):
        failures = errors.sum().item()
        assert failures == 0, (
            f"{stage} mismatches on {failures} of {rows * repeats} source rows. "
            f"Affected lengths {lengths[errors > 0].tolist()}"
        )
