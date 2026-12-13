"""Audit actual joint plan selection, capacity and every possible TP4 prefill length."""
from collections import Counter
import json
from unittest.mock import patch

from test_tall import plan, moe, torch, check
from test_wave import check as band_check

MAX_BATCH = 16384
CHUNK = 16192
CONTEXT = 1 << 20


def sweep():
    check()
    p = plan(MAX_BATCH)
    assert p._joint and p._native and p._wave
    # Compare to the same prefill kernels without the short/long combination.
    with patch.object(moe, "_COLD", [flag for flag in moe._COLD if flag != "joint"]):
        old = plan(MAX_BATCH)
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
        previous = 0
        largest_extra = 0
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
                baseline = moe.workspace_bytes(old.workspace_specs(n, dtype))
                largest_extra = max(largest_extra, amount - baseline)
            if dtype == torch.int32:
                groups[height, exchange, fused] += 1
        print("workspace", dtype, "capacity", limit, "max extra bytes at 3073..8191", largest_extra)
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
