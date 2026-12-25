# SPDX-License-Identifier: Apache-2.0
"""A long call reads each expert's W1/W3 weights once and runs W2 on half the rows
at a time. Reference kernels on the CPU check the tiles, rows and sums it hands them."""

from types import SimpleNamespace

import pytest
import torch

from spark_ds41.tilelang import moe
from spark_ds41.tilelang.linear import MXFP8Rows

EXPERTS, TOPK, HIDDEN, INTER, TILE = 32, 6, 5120, 576, moe.TALL_BLOCK_M


def _dispatch(topk_ids, topk_weights, workspace, **_):
    """``moe_dispatch_v41``'s layout with ``sort_descending=False``, ranks by expert."""
    layout = dict(zip(moe.MoeDispatchV41Plan._LAYOUT, workspace))
    # The kernels leave the rows of unused tiles as they were.
    layout["order"].fill_(7)
    layout["tile_expert"].fill_(-1)
    routes = {}
    for token, ids in enumerate(topk_ids.tolist()):
        for rank, (expert, slot) in enumerate(
            sorted((expert, slot) for slot, expert in enumerate(ids))
        ):
            routes.setdefault(expert, []).append(
                (token * TOPK + rank, topk_weights[token, slot])
            )
            layout["route_pos"][token, rank] = token * TOPK + rank
    tile = 0
    for expert in sorted(routes):
        for first in range(0, len(routes[expert]), TILE):
            layout["order"][tile * TILE : (tile + 1) * TILE] = -1
            for row, (route, weight) in enumerate(routes[expert][first : first + TILE]):
                layout["order"][tile * TILE + row] = route
                layout["layout_weights"][tile * TILE + row] = weight
            layout["tile_expert"][tile] = expert
            tile += 1
    layout["num_tiles"][0] = tile
    return layout


def _plan(monkeypatch, band_rows):
    monkeypatch.setattr(moe, "W2_BAND_ROWS", band_rows)
    plan = moe.MoeExpertsV41Plan(
        EXPERTS,
        TOPK,
        HIDDEN,
        INTER,
        idx_dtypes=(torch.int64,),
        max_rows=2048,
        world_size=4,
        num_slots=EXPERTS,
    )
    plan.tall_dispatch[torch.int64].dispatch = _dispatch
    monkeypatch.setattr(plan, "_present_weight", lambda weight, device: ())
    plan.calls = SimpleNamespace(launched=[], w2=[], windows=[], routes=[])

    def w1_w3(tile_of, x, scales, order, tiles, weights, hq, h_sf):
        experts, used = [], []
        for launch, entry in enumerate(tiles.tolist()):
            if entry < 0:
                continue
            tile, expert = tile_of(launch, entry)
            experts.append(expert)
            used.append(tile)
            rows = slice(tile * TILE, (tile + 1) * TILE)
            # What W2 must find in the tile: its expert, routes and weights.
            hq.view(torch.uint8)[rows, 0] = expert
            h_sf[rows, 0:4].view(torch.float32)[:, 0] = weights[rows]
            h_sf[rows, 4:8].view(torch.int32)[:, 0] = order[rows]
        plan.calls.launched.append((experts, used))

    plan.tall_gate_up = lambda *args: w1_w3(lambda at, entry: (at, entry), *args)
    plan.tall_gate_up_launches = lambda *args: w1_w3(
        lambda at, entry: (entry >> 12, entry & 0xFFF), *args
    )

    def w2(hq, h_words, order, tile_expert, num_tiles, *rest):
        (_, _, _, counters, _, sums, band, *_) = rest
        # A pass claims tiles from its own counters, which no pass has used.
        sub_bands = counters.shape[0] // plan._default_bands
        claimed = counters[band * sub_bands : (band + 1) * sub_bands]
        assert claimed.tolist() == [0] * sub_bands
        claimed.fill_(int(num_tiles))
        seen = []
        for tile in range(int(num_tiles)):
            rows = slice(tile * TILE, (tile + 1) * TILE)
            routes = order[rows]
            live = routes >= 0
            expert = int(tile_expert[tile])
            assert (hq.view(torch.uint8)[rows, 0] == expert).all()
            assert torch.equal(h_words[rows, 1].view(torch.int32), routes)
            tokens = routes[live].long() // TOPK
            weights = h_words[rows, 0].view(torch.float32)[live]
            sums[:, band].index_add_(0, tokens, (expert + 1) * weights)
            seen.append(tokens)
        plan.calls.w2.append((band, torch.cat(seen).unique()))

    plan.tall_down_l2_ticket = plan.tall_down_l2_ticket_l2 = w2
    plan.tall_down = plan.banded_combine_shared = None
    plan.tall_down_banded = lambda *args: None
    plan.banded_combine = lambda y, route_pos, *rest: plan.calls.routes.append(route_pos)
    monkeypatch.setattr(
        moe,
        "_set_l2_persist_window",
        lambda device, stream, base, nbytes, streaming: plan.calls.windows.append(
            ((base - plan._l2_band_fp32.data_ptr()) // 1024, nbytes // 1024)
        ),
    )
    monkeypatch.setattr(moe, "_reset_l2_persist_window", lambda *_: None)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda *_: SimpleNamespace(cuda_stream=0)
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    # Keep the band out of L2 as long calls do, so every pass sets its window.
    monkeypatch.setattr(plan, "_l2_ticket_kernel_for", lambda rows: w2)
    return plan


@pytest.mark.parametrize("rows, halves", ((1200, 2), (1201, 2), (700, 1)))
def test_long_calls_read_expert_weights_once(monkeypatch, rows, halves):
    plan = _plan(monkeypatch, band_rows=700)
    generator = torch.Generator().manual_seed(3)
    ids = torch.rand(rows, EXPERTS, generator=generator).argsort(1)[:, :TOPK]
    # An expert only one half routes to, and one only the other half does.
    ids[: (rows + 1) // 2][ids[: (rows + 1) // 2] == 5] = 0
    ids[(rows + 1) // 2 :][ids[(rows + 1) // 2 :] == 9] = 1
    weights = torch.rand(rows, TOPK, generator=generator)
    x = MXFP8Rows(
        torch.zeros(rows, 1),
        torch.zeros(rows, 1, dtype=torch.uint8),
        torch.zeros(rows, 4, dtype=torch.uint8),
    )
    bands = plan._default_bands
    run_band = plan.run_banded(x, ids, weights, (None, None), shared=None)
    sums = torch.zeros(rows, bands)
    for band in range(bands):
        run_band._sp_banded_direct(band, None, sums, 0, 1, rows, 0)

    expected = ((ids + 1) * weights).sum(1)
    torch.testing.assert_close(sums, expected[:, None].expand_as(sums))
    # One pass over the weights: an expert's tiles of both halves launch in a row.
    ((experts, tiles),) = plan.calls.launched
    assert experts == sorted(experts)
    assert len(tiles) == len(set(tiles))
    # Each band's W2 runs over the first half's tokens, then the second's.
    middle = (rows + 1) // 2 if halves == 2 else rows
    ranges = [(0, middle), (middle, rows)][:halves]
    assert [band for band, _ in plan.calls.w2] == [
        band for band in range(bands) for _ in ranges
    ]
    for index, (_, tokens) in enumerate(plan.calls.w2):
        assert tokens.tolist() == list(range(*ranges[index % halves]))
    windows = [(first, stop - first) for first, stop in ranges]
    assert plan.calls.windows == (windows * bands if halves == 2 else windows)
    # The unfused fallback finds every route where the joined layout puts it.
    run_band(0)(0, rows, None)
    (route_pos,) = plan.calls.routes
    assert torch.equal(route_pos, torch.arange(rows * TOPK).view(rows, TOPK))


def test_workspace_covers_whole_and_halved_calls(monkeypatch):
    plan = _plan(monkeypatch, band_rows=700)
    whole = moe.workspace_bytes(plan.workspace_specs(700))
    assert plan.call_workspace_bytes(700) == whole
    # A half's tiles are padded apart, so two halves lay out more rows than one call.
    whole, halved = (
        moe.workspace_bytes(specs(1200))
        for specs in (plan.workspace_specs, plan.paired_workspace_specs)
    )
    assert plan.call_workspace_bytes(1200) == halved > whole


def test_launch_list_merges_two_tile_maps():
    first = torch.tensor([0, 0, 2, 5, -1, -1], dtype=torch.int32)
    second = torch.tensor([0, 1, 2, 2, -1], dtype=torch.int32)
    launches = moe.merged_tile_launches(first, second)
    assert [(entry >> 12, entry & 0xFFF) for entry in launches.tolist()[:8]] == [
        (0, 0),
        (1, 0),
        (6, 0),
        (7, 1),
        (2, 2),
        (8, 2),
        (9, 2),
        (3, 5),
    ]
    assert launches.tolist()[8:] == [-1, -1, -1]


def test_short_plans_declare_no_launch_list_kernel():
    def plan(max_rows):
        return moe.MoeExpertsV41Plan(
            384, TOPK, HIDDEN, INTER, max_rows=max_rows, world_size=4
        )

    assert not plan(18_624)._pairs_w1_w3
    assert plan(37_056)._pairs_w1_w3
    assert plan(37_056).w2_halves(36_864) == (
        slice(0, 18_432),
        slice(18_432, 36_864),
    )
    assert plan(37_056).w2_halves(18_432) == (slice(0, 18_432),)
