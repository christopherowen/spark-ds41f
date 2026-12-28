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


_LINE_CYCLES = r"""
#include <stdint.h>

__device__ __forceinline__ uint32_t line_load(const uint8_t* at, unsigned long long policy) {
    uint32_t x;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(x) : "l"(at), "l"(policy));
    return x;
}

// Fills the L2 with ordinary lines of a range. Lines left by a write would go back to memory while
// a window comes in, and take the room its requests need.
__device__ void read_range(const uint8_t* base, int64_t bytes, int32_t* sink) {
    unsigned long long policy;
    asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(policy));
    uint32_t x = 0;
    for (int64_t at = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 128; at < bytes; at += (int64_t)gridDim.x * blockDim.x * 128)
        x ^= line_load(base + at, policy);
    if (x == 0x9E3779B9u) sink[0] = x;
}

// The cycles of one load from each line, one load at a time on an SM. The line 2 KiB away is
// loaded first, for the page's translation. evict_unchanged leaves the L2 as it was found.
__device__ void line_cycles(const uint8_t* base, const int64_t* lines, int32_t* cycles, int count) {
    if (threadIdx.x != 0) return;
    __shared__ volatile uint32_t keep;
    unsigned long long policy;
    asm("createpolicy.fractional.L2::evict_unchanged.b64 %0, 1.0;" : "=l"(policy));
    for (int i = blockIdx.x; i < count; i += gridDim.x) {
        const uint8_t* at = base + lines[i] * 128;
        keep = line_load(base + ((lines[i] * 128) ^ 2048), policy);
        unsigned long long start = clock64();
        keep = line_load(at + (keep & 0), policy);
        cycles[i] = (int32_t)(clock64() - start);
    }
}
"""


def _l2_probe():
    """``read(tensor)`` loads a tensor into the L2 as ordinary lines, and ``cycles(tensor)``
    says how long a load takes from lines spread at random over a tensor."""
    import tilelang
    import tilelang.language as T

    count = 1920

    @tilelang.jit(target="cuda")
    def line_cycles_kernel():
        nbytes = T.dynamic("nbytes")

        @T.prim_func
        def sample(
            data: T.Tensor((nbytes,), T.uint8),
            lines: T.Tensor((count,), T.int64),
            cycles: T.Tensor((count,), T.int32),
        ):
            with T.Kernel(48, threads=32) as _bx:
                T.import_source(_LINE_CYCLES)
                T.call_extern("line_cycles", data, lines, cycles, count, dtype="handle")

        return sample

    @tilelang.jit(target="cuda")
    def read_range_kernel():
        nbytes = T.dynamic("nbytes")

        @T.prim_func
        def read(data: T.Tensor((nbytes,), T.uint8), sink: T.Tensor((count,), T.int32)):
            with T.Kernel(192, threads=256) as _bx:
                T.import_source(_LINE_CYCLES)
                T.call_extern("read_range", data, nbytes, sink, dtype="handle")

        return read

    kernel, reader = line_cycles_kernel(), read_range_kernel()
    out = torch.empty(count, dtype=torch.int32, device="cuda")

    def cycles(tensor):
        # Whole 4 KiB pages, so that the line 2 KiB away is in the tensor too.
        pages = tensor.numel() // 4096
        lines = torch.randint(0, pages * 32, (count,), device="cuda")
        kernel(tensor[: pages * 4096], lines, out)
        return out.cpu().float()

    return (lambda tensor: reader(tensor, out)), cycles


def test_a_decode_window_arrives_in_the_l2():
    """The L2 holds what a window prefetched. A prefetch is dropped without a sign when the
    memory has no room for it: with requests at twice its rate, half of a window's lines were
    missing while every other test passed."""
    from spark_ds41.model.l2_prefetch import reset_persisting_l2
    from spark_ds41.tilelang import l2_prefetch_base as l2pf

    if not l2pf.ENABLED:
        pytest.skip("decode windows are sized for GB10's L2")
    read, cycles = _l2_probe()
    other = torch.ones(96_000_000, dtype=torch.uint8, device="cuda")
    near = torch.ones(4_096_000, dtype=torch.uint8, device="cuda")
    # A window as large as WO's, over two weights.
    weights = [
        torch.randint(0, 255, (size,), dtype=torch.uint8, device="cuda")
        for size in (8_388_608, 6_291_456)
    ]
    plan = _plan(*weights)
    launch = l2pf._get_launcher()
    side = torch.cuda.Stream()

    def empty_l2():
        torch.cuda.synchronize()
        assert reset_persisting_l2()
        read(other)

    cycles(near)  # the first call allocates
    empty_l2()
    read(near)
    hit = cycles(near).median()
    empty_l2()
    miss = cycles(near).median()
    assert miss > 1.5 * hit, (hit, miss)
    limit = (hit + miss) / 2

    def held():
        return [float((cycles(w) < limit).float().mean()) for w in weights]

    empty_l2()
    assert max(held()) < 0.05
    shares = []
    for _ in range(5):
        empty_l2()
        torch.cuda.synchronize()
        launch(plan.segs, side.cuda_stream)
        torch.cuda.synchronize()
        shares.append(held())
    assert min(min(s) for s in shares[1:]) > 0.95, shares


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
