# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact per-tile top-2 tests for drafter_mxfp8_markov_partials_kernel."""

from __future__ import annotations

import pytest
import torch

from vllm.platforms import current_platform

if not (
    current_platform.is_cuda() and current_platform.is_device_capability_family(120)
):
    pytest.skip(
        "TileLang block-scaled MMA kernels target SM120/SM121",
        allow_module_level=True,
    )

pytest.importorskip("tilelang")


@pytest.mark.parametrize("block_M", [16, 32])
@pytest.mark.parametrize("reverse", [0, 1])
@pytest.mark.parametrize("vocab", [129, 165, 256, 1200])
def test_drafter_mxfp8_partials_top2_per_tile_exact(block_M, reverse, vocab):
    """Verify drafter_mxfp8_markov_partials_kernel(top2_per_tile=True) + select_top16
    finds exact top-2 across same-tile adjacent cols, cross-warp cols, ties, and partial tail."""
    from spark_ds41.tilelang import vocab as tl_vocab

    device = torch.device("cuda")
    k_mw = 256
    n_pad = ((vocab + 63) // 64) * 64
    num_tiles = n_pad // 64
    rows = block_M

    a_bf16 = torch.zeros((rows, k_mw), dtype=torch.bfloat16, device=device)
    w_q = torch.zeros((n_pad, k_mw), dtype=torch.float8_e4m3fn, device=device)
    w_sf = torch.full(
        (num_tiles, k_mw // 128, 64), 0x7F7F7F7F, dtype=torch.uint32, device=device
    )
    base = (
        torch.linspace(-1.0, 1.0, rows * vocab, device=device)
        .view(rows, vocab)
        .to(torch.bfloat16)
    )

    # Plant deterministic test patterns covering same-tile top-2, cross-warp, and ties.
    base[0, 0] = 10.0
    base[0, 1] = 9.5  # adjacent in same tile & same lane pair
    if vocab > 20:
        base[1, 2] = 12.0
        base[1, 18] = 11.5  # same tile, different warp
    if vocab > 128:
        base[2, 5] = 8.0
        base[2, 128] = 7.5  # different tiles
    if vocab > 35:
        base[3, 10] = 15.0
        base[3, 11] = 15.0  # exact tie in same tile (lower index wins top-1)
    if vocab > 129:
        base[4, 128] = 20.0
        base[4, vocab - 1] = 19.0  # partial last tile
    if num_tiles >= 2:
        penult_t = num_tiles - 2
        base[rows - 1, penult_t * 64 + 3] = 18.0
        base[rows - 1, penult_t * 64 + 4] = 17.5  # same-tile top-2 in final row group
    if vocab > 1024:
        # High tile (tile 17) exercises warp-partitioned select_top16 (S > 32).
        base[rows - 2, 1100] = 14.0
        base[rows - 2, 1101] = 13.5

    base_f32 = base.float()
    partial_vals = torch.empty((rows, 2 * num_tiles), dtype=torch.float32, device=device)
    partial_idxs = torch.empty((rows, 2 * num_tiles), dtype=torch.int32, device=device)
    idx_map = torch.full((rows,), -1, dtype=torch.int32, device=device)
    sample_pos = torch.zeros((rows,), dtype=torch.int64, device=device)
    temperature = torch.zeros((1,), dtype=torch.float32, device=device)
    seeds = torch.zeros((1,), dtype=torch.int64, device=device)

    k_mw_fn = tl_vocab.drafter_mxfp8_markov_partials_kernel(
        n_pad,
        k_mw,
        block_M=block_M,
        block_N=64,
        block_K=128,
        threads=128,
        tiles_per_cta=4,
        top2_per_tile=True,
    )
    k_mw_fn(
        a_bf16,
        w_q,
        w_sf,
        base,
        partial_vals,
        partial_idxs,
        idx_map,
        sample_pos,
        temperature,
        seeds,
        int(vocab),
        0,
        int(reverse),
    )

    cand_idx = torch.empty((rows, 16), dtype=torch.int32, device=device)
    k_sel = tl_vocab.drafter_dual_exact_select_top16_kernel(2 * num_tiles, topk=16)
    k_sel(partial_vals, partial_idxs, cand_idx)

    pv_cpu = partial_vals.cpu()
    pi_cpu = partial_idxs.cpu()
    cand_cpu = cand_idx.cpu()
    for r in range(rows):
        _, top_idxs = torch.topk(base_f32[r], k=2)
        cands = set(cand_cpu[r].tolist())
        assert int(top_idxs[0]) in cands, (
            f"row={r} top1 {int(top_idxs[0])} missing from {cands}"
        )
        assert int(top_idxs[1]) in cands, (
            f"row={r} top2 {int(top_idxs[1])} missing from {cands}"
        )
        if r in (0, 1):
            t0_v, t0_i = torch.topk(base_f32[r, : min(64, vocab)], k=2)
            assert pi_cpu[r, 0].item() == int(t0_i[0]), f"r={r} t0 top1 idx"
            assert pi_cpu[r, 1].item() == int(t0_i[1]), f"r={r} t0 top2 idx"
            assert pv_cpu[r, 0].item() == float(t0_v[0])
            assert pv_cpu[r, 1].item() == float(t0_v[1])
        elif r == 3 and vocab > 35:
            # Exact tie at 15.0 between cols 10 and 11: lower index must win top-1.
            assert pi_cpu[r, 0].item() == 10
            assert pi_cpu[r, 1].item() == 11
            assert pv_cpu[r, 0].item() == 15.0
            assert pv_cpu[r, 1].item() == 15.0
        elif r == rows - 1 and num_tiles >= 2:
            penult_t = num_tiles - 2
            assert pi_cpu[r, 2 * penult_t].item() == penult_t * 64 + 3
            assert pi_cpu[r, 2 * penult_t + 1].item() == penult_t * 64 + 4
            assert pv_cpu[r, 2 * penult_t].item() == 18.0
            assert pv_cpu[r, 2 * penult_t + 1].item() == 17.5
        last_t = num_tiles - 1
        if vocab - last_t * 64 == 1:
            assert pi_cpu[r, 2 * last_t].item() == last_t * 64
            assert pi_cpu[r, 2 * last_t + 1].item() == 2147483647
