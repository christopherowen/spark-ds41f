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
