"""Audit actual joint plan selection, capacity and every possible TP4 prefill length."""
from collections import Counter
import json
from unittest.mock import patch

from test_tall import plan, moe, torch, check
from test_wave import check as band_check

MAX_BATCH = 16384
CHUNK = 16192
CONTEXT = 1 << 20
GB10_SMS = 48


def original_tiles(rows, topk, height, experts):
    routes = rows * topk
    return min(routes, (routes + height - 1) // height + experts)


def capacity():
    # Exhaustively maximize over integer compositions with an extra bin
    # for dropped routes. This oracle uses no capacity formula.
    from itertools import combinations_with_replacement
    cases = 0
    for height in (1, 2, 3, 4, 8, 16, 32, 64, 128):
        for experts in (1, 2, 3, 4):
            for routes in range(13):
                upper = moe.layout_tiles(routes, 1, height, experts)
                maximum = 0
                for route in combinations_with_replacement(range(experts + 1), routes):
                    used = sum((route.count(e) + height - 1) // height for e in range(experts))
                    assert used <= upper
                    maximum = max(maximum, used)
                    cases += 1
                assert upper == maximum
    print("exhaustive small masked layouts", cases)
    # Construct an extremal assignment analytically at all deployment sizes.
    # This permits repeated expert IDs, a superset of top-k selections.
    for height in (16, 32, 64, 128):
        for rows in range(MAX_BATCH + 1):
            routes = rows * 6
            upper = moe.layout_tiles(rows, 6, height, 384)
            first = min(384, routes)
            largest = max(routes - first + 1, 0) if first else 0
            used = max(first - 1, 0) + (largest + height - 1) // height
            assert upper == used <= original_tiles(rows, 6, height, 384)
            assert upper * height >= routes
    print("all deployment widths bounded, including zero and masked cases")


def sweep():
    check()
    capacity()
    # The CPU-only image defaults to 20 SMs. Use the actual GB10
    # occupancy rule when classifying the smallest routed calls.
    trigger = moe.late_trigger_rows(6, 576, 128, num_sms=GB10_SMS)
    p = plan(MAX_BATCH, late_rows=trigger)
    assert p._joint and p._native and p._wave
    # Compare to the same prefill kernels without the short/long combination.
    with patch.object(moe, "_COLD", [flag for flag in moe._COLD if flag != "joint"]):
        old = plan(MAX_BATCH, late_rows=trigger)
    calls = p.kernels()
    removed = sorted(set(old.kernels()) - set(calls))
    assert removed == ["prefill_down", "prefill_gate_up"]
    assert not set(calls) - set(old.kernels())
    assert len(p._dispatches()) + 2 == len(old._dispatches())
    # Mark functions with their registered names. No device is needed.
    for key in calls:
        setattr(p, key, key)
    fast = [False] * (MAX_BATCH + 1)
    groups = Counter()
    for dtype in (torch.int32, torch.int64):
        limit = moe.workspace_bytes(p.workspace_specs(MAX_BATCH, dtype))
        assert limit == moe.workspace_bytes(old.workspace_specs(MAX_BATCH, dtype))
        with patch.object(moe, "layout_tiles", original_tiles):
            old_limit = moe.workspace_bytes(old.workspace_specs(MAX_BATCH, dtype))
        assert old_limit > limit
        previous = 0
        largest_extra = 0
        reductions = {}
        for n in range(1, MAX_BATCH + 1):
            height = 16 if n < 1024 else 32 if n < 1536 else 128
            dispatch = p._dispatch_for(n, dtype)
            assert dispatch in p._dispatches() and dispatch.block_M == p.tile_height(n) == height
            assert dispatch.min_routes <= n * p.topk <= dispatch.max_routes
            gate, silu, down = p._kernels_for(n)
            fused = calls[gate][2].get("fuse_swiglu", False)
            assert fused == (silu is None) == p._is_fused_rows(n)
            assert calls[gate][1][-1] == calls[down][1][-1] == height
            assert fused == (n >= p.late_trigger_rows)
            fast[n] = fused
            width = p._exchange_width(n)
            assert width == (128 if 1536 <= n <= 3072 else 0)
            exchange = 0
            if width:
                exchange = 512 if n <= moe._WAVE_ROWS else 1280
                launch = calls["submit_wave" if exchange == 512 else "submit_band"]
                assert launch[1][-1] == height and launch[2]["stripe_width"] == width
                assert launch[2]["submit_columns"] == exchange
                padded = (n+3)//4*4
                assert (padded * exchange * 2 <= 2**21) == (exchange == 512)
            amount = moe.workspace_bytes(p.workspace_specs(n, dtype))
            assert previous <= amount <= limit, (n, previous, amount, limit)
            previous = amount
            if 3073 <= n < 8192:
                with patch.object(moe, "layout_tiles", original_tiles):
                    baseline = moe.workspace_bytes(old.workspace_specs(n, dtype))
                largest_extra = max(largest_extra, amount - baseline)
            if n in (1, 64, 128, 512, 1024, 1536, 2000, 2001, 2048, 2560, 3987, 8192, 16192, 16384):
                reductions[n] = original_tiles(n, 6, height, 384) - dispatch.tiles(n)
            if dtype == torch.int32:
                groups[height, exchange, fused] += 1
        print("workspace", dtype, "capacity", limit, "saved", old_limit-limit,
              "max extra bytes at 3073..8191", largest_extra)
        if dtype == torch.int32:
            print("excess tiles removed", reductions)
    for i, n in enumerate((1536, 1999, 2000, 2001, 2047, 2048, 2049, 2560, 3072)):
        band_check(n, i % 4, True)
    # A cold, single-request prompt can include full encoder chunks and
    # one partial final chunk. Every smaller scheduler split was checked above.
    tails = Counter(1 + (n - 1) % CHUNK for n in range(1, CONTEXT))
    assert set(tails) == set(range(1, CHUNK+1)) and sum(tails.values()) == CONTEXT-1
    assert fast[CHUNK] and p.tile_height(CHUNK) == 128
    print("first fused shape", p.late_trigger_rows)
    print("rows by (height, columns, fused)", sorted(groups.items()))
    print("encoder tails", sum(tails.values()), "fused", sum(v for n,v in tails.items() if fast[n]),
          "tall", sum(v for n,v in tails.items() if n >= 1536),
          "new tall", sum(v for n,v in tails.items() if 3073 <= n < 8192))
    print("selected", json.dumps({
        n: [1 + (n-1) % CHUNK, p.tile_height(1 + (n-1) % CHUNK)]
        for n in (1, 128, 512, 2000, 3987, 8192, 16192, 31798, 32768, 65536,
                  131072, 262144, 524288, CONTEXT-1)
    }))
    print("passed all widths and both index dtypes")


if __name__ == "__main__":
    sweep()
