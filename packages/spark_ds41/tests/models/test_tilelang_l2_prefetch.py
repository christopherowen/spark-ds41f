# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The TileLang L2 prefetch kernel runs on a segment table, eagerly and inside a
CUDA graph, without touching the data it prefetches."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device required"
)


def _plan(*tensors):
    from spark_ds41.tilelang import l2_prefetch_base as l2pf

    segments = [l2pf.tensor_segment(f"t{i}", t) for i, t in enumerate(tensors)]
    return l2pf.L2PrefetchPlan(
        [s for s in segments if s is not None], tensors[0].device
    )


def test_tilelang_prefetch_leaves_data_unchanged():
    from spark_ds41.tilelang.l2_prefetch_kernel import compile_launcher

    launch = compile_launcher(grid=2, block=128, chunk=4096)
    # Sizes that end mid-chunk and below the 16-byte granule.
    a = torch.randn(3 * 1024 * 1024 + 7, device="cuda")
    b = torch.randint(0, 255, (4096 * 5 + 12,), dtype=torch.uint8, device="cuda")
    c = torch.ones(3, dtype=torch.uint8, device="cuda")
    before = [t.clone() for t in (a, b, c)]
    plan = _plan(a, b, c)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    launch(plan.segs, side.cuda_stream)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    for t, ref in zip((a, b, c), before):
        assert torch.equal(t, ref)


def test_tilelang_prefetch_captures_in_a_graph():
    from spark_ds41.tilelang.l2_prefetch_kernel import compile_launcher

    launch = compile_launcher(grid=2, block=128, chunk=4096)
    w = torch.randn(8 * 1024 * 1024, device="cuda")
    plan = _plan(w)
    side = torch.cuda.Stream()
    launch(plan.segs, side.cuda_stream)  # compile and warm up outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        main = torch.cuda.current_stream()
        side.wait_stream(main)
        launch(plan.segs, side.cuda_stream)
        main.wait_stream(side)
    graph.replay()
    torch.cuda.synchronize()


def test_tilelang_prefetch_64k_paced_default():
    from spark_ds41.tilelang import l2_prefetch_base as l2_prefetch
    from spark_ds41.tilelang.l2_prefetch_kernel import compile_launcher

    assert l2_prefetch._CHUNK_BYTES == 65536
    launch = compile_launcher(
        grid=l2_prefetch._GRID,
        block=l2_prefetch._BLOCK,
        chunk=l2_prefetch._CHUNK_BYTES,
    )
    a = torch.randn(2 * 1024 * 1024 + 19, device="cuda")
    b = torch.randint(0, 255, (65536 * 3 + 48,), dtype=torch.uint8, device="cuda")
    before = [t.clone() for t in (a, b)]
    plan = _plan(a, b)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    launch(plan.segs, side.cuda_stream)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    for t, ref in zip((a, b), before):
        assert torch.equal(t, ref)


def test_tilelang_prefetch_captures_and_replays_in_breakable_cudagraph():
    """BreakableCUDAGraphCapture captures in-piece prefetches (joining before
    each eager break) and eager-break prefetches without unjoined/isolation
    stream errors, preserving exact 0-ULP outputs across replays."""
    from vllm.compilation.breakable_cudagraph import (
        BreakableCUDAGraphCapture,
        eager_break_during_capture,
    )
    from spark_ds41.tilelang import l2_prefetch_base as l2pf

    prev_enabled = l2pf.ENABLED
    l2pf.ENABLED = True
    try:
        w1 = torch.randn(4 * 1024 * 1024, device="cuda")
        w2 = torch.randn(4 * 1024 * 1024, device="cuda")
        w3 = torch.randn(4 * 1024 * 1024, device="cuda")
        p1, p2, p3 = _plan(w1), _plan(w2), _plan(w3)
        x = torch.randn(6, 512, device="cuda", dtype=torch.bfloat16)
        proj = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
        tmp = torch.empty_like(x)
        tmp2 = torch.empty_like(x)
        out = torch.empty_like(x)

        # Warm up kernel outside capture.
        l2pf.issue(p1, 6)
        l2pf.join_all()
        torch.cuda.synchronize()

        @eager_break_during_capture
        def eager_mqa(buf, dst):
            l2pf.issue(p1, 6)
            torch.matmul(buf, proj, out=dst)

        @eager_break_during_capture
        def eager_moe(buf, dst):
            torch.matmul(buf, proj, out=dst)

        def forward_step():
            torch.matmul(x, proj, out=tmp)
            eager_mqa(tmp, out)
            torch.matmul(out, proj, out=tmp2)
            l2pf.issue(p2, 6)
            eager_moe(tmp2, out)
            l2pf.issue(p3, 6)
            out.add_(tmp2)
            l2pf.join_all()

        # Reference without prefetch
        l2pf.ENABLED = False
        forward_step()
        torch.cuda.synchronize()
        ref = out.clone()

        # Capture inside BreakableCUDAGraphCapture with prefetch enabled
        l2pf.ENABLED = True
        out.zero_()
        torch.cuda.synchronize()
        cap_stream = torch.cuda.Stream()
        cap = BreakableCUDAGraphCapture()
        with torch.cuda.stream(cap_stream), cap:
            forward_step()
        assert cap.num_graphs == 3
        assert cap.num_eager_breaks == 2
        torch.cuda.synchronize()

        # Replay 10x and verify strict 0-ULP parity on every replay
        for _ in range(10):
            out.zero_()
            cap.replay()
            torch.cuda.synchronize()
            assert torch.equal(out, ref)

        l2pf.join_all()
        torch.cuda.synchronize()
        if hasattr(cap, "reset"):
            cap.reset()
    finally:
        l2pf.join_all()
        l2pf.ENABLED = prev_enabled


def test_tilelang_prefetch_breakable_no_isolation_error_when_piece_has_no_prefetch():
    """When an eager break launches a prefetch (e.g. TP1 WO-only) and the next
    captured piece launches NO prefetch (ffn_mb=0), ending that piece or calling
    join_all() inside it must not trigger cudaErrorStreamCaptureIsolation."""
    from vllm.compilation.breakable_cudagraph import (
        BreakableCUDAGraphCapture,
        eager_break_during_capture,
    )
    from spark_ds41.tilelang import l2_prefetch_base as l2pf

    prev_enabled = l2pf.ENABLED
    l2pf.ENABLED = True
    try:
        w = torch.randn(4 * 1024 * 1024, device="cuda")
        p = _plan(w)
        x = torch.randn(6, 512, device="cuda", dtype=torch.bfloat16)
        proj = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
        tmp = torch.empty_like(x)
        out = torch.empty_like(x)
        l2pf.issue(p, 6)
        l2pf.join_all()
        torch.cuda.synchronize()

        @eager_break_during_capture
        def eager_mqa(buf, dst):
            l2pf.issue(p, 6)
            torch.matmul(buf, proj, out=dst)

        cap_stream = torch.cuda.Stream()
        cap = BreakableCUDAGraphCapture()
        with torch.cuda.stream(cap_stream), cap:
            torch.matmul(x, proj, out=tmp)
            eager_mqa(tmp, out)
            torch.matmul(out, proj, out=tmp)
            out.copy_(tmp)
            l2pf.join_all()
        for _ in range(5):
            cap.replay()
        torch.cuda.synchronize()
        if hasattr(cap, "reset"):
            cap.reset()
    finally:
        l2pf.join_all()
        l2pf.ENABLED = prev_enabled
