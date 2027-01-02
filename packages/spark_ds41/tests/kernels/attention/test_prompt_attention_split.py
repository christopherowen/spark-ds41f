# SPDX-License-Identifier: Apache-2.0
"""Prompt attention in two halves on one GPU: the same bits as in one piece. Sizes are a
rank's rows of a 32k chunk on eight ranks."""

from types import SimpleNamespace

import pytest
import torch
from spark_ds41.model import kernels
from spark_ds41.tilelang import wo as tl_wo
from spark_ds41.tilelang.sparse_mla import SparseMlaV41Plan
from tests.kernels.attention import test_deepseek_v41_tilelang as helpers

DEVICE, WORLD, HEADS, DIM, HIDDEN, RANK_WIDTH = "cuda", 8, 64, 512, 5120, 1024


@pytest.fixture(scope="module")
def projection():
    gen = torch.Generator(device=DEVICE).manual_seed(4317)

    def weight(rows, cols):
        return torch.nn.Parameter(
            torch.randint(
                0, 120, (rows, cols), generator=gen, device=DEVICE, dtype=torch.uint8
            ).view(torch.float8_e4m3fn),
            requires_grad=False,
        )

    def scale(rows, cols):
        return torch.nn.Parameter(
            torch.randint(
                118,
                124,
                (rows // 32, cols // 32),
                generator=gen,
                device=DEVICE,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )

    parts = []
    for _ in range(WORLD):
        a, b = torch.nn.Module(), torch.nn.Module()
        a.weight, a.weight_scale_inv = (
            weight(RANK_WIDTH, 8 * DIM),
            scale(RANK_WIDTH, 8 * DIM),
        )
        b.weight, b.weight_scale_inv = (
            weight(HIDDEN, RANK_WIDTH),
            scale(HIDDEN, RANK_WIDTH),
        )
        p = tl_wo.TileLangWOProjection(a, b, groups=1)
        p.enable_sp((1,) * WORLD, full_heads=True)
        parts.append(p)
    from spark_ds41.tilelang.gemm import (
        TILE_WEIGHT_N,
        pack_weight_tiles,
        unpack_weight_tiles,
    )

    def plain(half):
        return (
            unpack_weight_tiles(half.tilelang_weight, *half.weight.shape)
            if getattr(half, "tilelang_weight_packed", False)
            else half.weight
        )

    p = parts[0]
    assert p.sp_full_heads and HIDDEN % TILE_WEIGHT_N == 0
    p.sp_full_a_weight = torch.cat([plain(q.a) for q in parts], dim=0).contiguous()
    p.sp_full_a_sf = torch.cat(
        [q.a.tilelang_weight_sf for q in parts], dim=0
    ).contiguous()
    p.sp_full_b_weight = pack_weight_tiles(
        torch.cat([plain(q.b) for q in parts], dim=1).contiguous()
    )
    p.sp_full_b_sf = torch.cat(
        [q.b.tilelang_weight_sf for q in parts], dim=1
    ).contiguous()
    calls = p._sp_full_head_calls()
    p.sp_full_a_kernel, p.sp_full_a_kernel_small, p.sp_full_b_kernel = (
        c[0](*c[1], **c[2]) for c in calls
    )
    return p


def _paths(monkeypatch, projection, rows, idx_width):
    """The attention output and its projection, computed in one piece and in two."""
    head = kernels.attention_head_rows(rows, WORLD)
    assert 0 < head < rows
    # The helper's own plan would compile decode kernels that this test never runs.
    monkeypatch.setattr(helpers, "SparseMlaV41Plan", lambda *args, **kwargs: None)
    case = helpers._mla_case(idx_width, HEADS, rows)
    plan = SparseMlaV41Plan(
        HEADS, 128, idx_width, case["idx_page"], swa_page_size=case["swa_page"], max_rows=rows,
        decode_max_rows=0, split_max_rows=0, emit_mxfp8=True, apply_q_rope=True,
    )  # fmt: skip
    assert set(plan.kernels) == {"extend"}
    swa = helpers._paged(case["swa"], case["swa_page"])
    idx = helpers._paged(case["idx"], case["idx_page"]) if idx_width else None
    sp = SimpleNamespace(local_rows=rows, real_rows=rows, world_size=WORLD, rank=0)

    def attend(out, lo, hi):
        indexed = (
            dict(
                idx_cache=idx,
                idx_indices=case["idx_logical"][lo:hi],
                idx_lengths=case["idx_len"][lo:hi],
                idx_page_table=case["table"][lo:hi],
            )
            if idx_width
            else {}
        )
        plan.run(
            case["q"][lo:hi], swa, case["swa_idx"][lo:hi], case["swa_len"][lo:hi], case["sinks"], case["positions"][lo:hi],
            case["rope"], tuple(t[lo:hi] for t in out), **indexed,
        )  # fmt: skip

    def empty():
        return (
            torch.empty((rows, HEADS, DIM), dtype=torch.float8_e4m3fn, device=DEVICE),
            torch.empty((rows, HEADS, DIM // 32), dtype=torch.uint8, device=DEVICE),
        )

    def whole():  # as candidate-90 on a full chunk: attention, WO-A, WO-B in one piece
        out = empty()
        attend(out, 0, rows)
        return out, projection.project_sp_full_heads(out, sp)

    def split():
        out = empty()
        with tl_wo.defer_sp_full_wob_half() as slot:
            attend(out, 0, head)
            y = projection.project_sp_full_heads(
                out, sp, attend_tail=lambda: attend(out, head, rows), head_rows=head
            )
        slot[0]()
        return out, y

    return whole, split, head


@pytest.mark.parametrize("idx_width", [0, 512])
@pytest.mark.parametrize("rows", [2048, 3672, 4096])
def test_bits(monkeypatch, projection, rows, idx_width):
    whole, split, _ = _paths(monkeypatch, projection, rows, idx_width)
    want, got = whole(), split()
    for a, b in zip((*want[0], want[1]), (*got[0], got[1]), strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    assert want[1].isfinite().all() and want[1].abs().sum() > 0
