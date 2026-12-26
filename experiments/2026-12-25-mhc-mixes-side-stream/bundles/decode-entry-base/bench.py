#!/usr/bin/env python3
"""A chain of 80 decode entries on one GPU, each beside the work it has in a step.

    prefetch stream   [ fn and the next weight ]
    main stream       [ 40 us of all-reduce ][ mHC entry ][ first GEMM ][ cold GEMMs ]
    Sinkhorn stream                                      [ projection ][ Sinkhorn ]

The projection is there in the candidate; in the base it is inside the entry. The entry is
the package's own and reads rows that are already reduced, as every entry below 48 rows
does at TP4 ring (DIRECT_ROCE_RING4_MIN_ROWS). A timed spin stands for the all-reduce. The
first GEMM has the shape of Q-A/KV or of the shared expert and reads prefetched weights;
the cold GEMMs have Q-B's shape and read theirs from memory. Every entry has its own
weights (1.97 GB in all) and takes the mixes and streams the one before it wrote.

The bench has no arms: run it in the base image and in the candidate image. One JSON line
a row count: the median and the best time of a half-layer, and a digest of the last streams
and of every entry's mixes, normed rows and their cast. The digests of the two images must
be equal; the GEMMs' outputs are not in them.

MAIN_PRIORITY is the main stream's priority: 0, as in the engine, unless it is set.
"""

import ctypes
import hashlib
import json
import os
import statistics
import time
from types import SimpleNamespace

import tilelang
import tilelang.language as T
import torch

from spark_ds41.tilelang import gemm, pdl
from spark_ds41.tilelang import mhc as mhc_module
from spark_ds41.tilelang.l2_prefetch_kernel import compile_launcher
from vllm.v1.worker.workspace import init_workspace_manager

HIDDEN, ENTRIES, REPLAYS = 5120, 80, 120
ROWS = (1, 2, 4, 6, 8, 16)
CONFIG = SimpleNamespace(
    hidden_size=HIDDEN, hc_mult=4, rms_norm_eps=1e-6, hc_eps=1e-6, hc_sinkhorn_iters=20
)
SPIN = r"""
__device__ __forceinline__ void bench_spin(int ns) {
  if (threadIdx.x != 0) return;
  unsigned long long t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); }
  while (t - t0 < (unsigned long long)ns);
}
"""


@tilelang.jit(target="cuda")
def spin_kernel():
    n = T.dynamic("n")

    @T.prim_func
    def bench_spin_kernel(anchor: T.Tensor((n,), T.int32), ns: T.int32):
        with T.Kernel(1, threads=32) as _:
            pdl.chain()
            T.import_source(SPIN)
            T.call_extern("bench_spin", ns, dtype="handle")

    return bench_spin_kernel


def dense(n, k):
    # Without the evict-first hint: the entries' own loads are what is compared.
    return gemm.mxfp8_gemm_decode(
        n, k, **gemm.fp8_decode_config(n, k, 16), padded_rows=True, tile_contiguous=True,
        evict_first=False,
    )


class Bench:
    def __init__(self):
        self.gen = torch.Generator("cuda").manual_seed(90)
        self.main = torch.cuda.Stream(priority=int(os.environ.get("MAIN_PRIORITY", "0")))
        self.side = torch.cuda.Stream()
        self.prefetch, self.spin = compile_launcher(4, 32, 65536), spin_kernel()
        self.anchor = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.first = dense(1152, HIDDEN), dense(1536, HIDDEN)
        self.cold = dense(8192, 1280)
        self.fn = [self.randn(24, 4 * HIDDEN) * 0.02 for _ in range(ENTRIES)]
        self.warm = [self.weight((1152, 1536)[i % 2], HIDDEN) for i in range(ENTRIES)]
        self.far = [
            [self.weight(8192, 1280) for _ in range(1 + i % 2)] for i in range(ENTRIES)
        ]
        self.segments = [
            torch.tensor([fn.data_ptr(), fn.nbytes, w.data_ptr(), w.nbytes], device="cuda")
            for fn, (w, _) in zip(self.fn, self.warm)
        ]
        self.scale, self.base = self.randn(3) * 0.1 + 1, self.randn(24) * 0.1
        self.norm = (self.randn(HIDDEN) * 0.1 + 1).bfloat16()
        self.mhc = mhc_module.TileLangMHC(CONFIG)

    def randn(self, *shape):
        return torch.randn(*shape, generator=self.gen, device="cuda")

    def weight(self, n, k):
        """E4M3 codes below infinity, and equal block scales."""
        codes = torch.randint(
            0, 100, (n * k // 128, 128), generator=self.gen, device="cuda", dtype=torch.uint8
        )
        scales = torch.full((n // 32, k // 128), 0x7A7A7A7A, dtype=torch.uint32, device="cuda")
        return codes.view(torch.float8_e4m3fn), scales

    def chain(self, inputs):
        streams, post, comb, pre, reduced, x, x_scales, outs, cold_out = inputs
        written = []
        for i in range(ENTRIES):
            self.side.wait_stream(torch.cuda.current_stream())
            self.prefetch(self.segments[i], self.side.cuda_stream)
            self.spin(self.anchor, 40_000)
            streams, post, comb, y, pre, cast = self.mhc.pre(
                streams, self.fn[i], self.scale, self.base, self.norm, pre,
                previous_output=reduced, previous_post=post, previous_comb=comb,
            )
            weight, scales = self.warm[i]
            words = cast.scales.view(torch.uint32)
            self.first[i % 2](cast.values, weight, words, scales, outs[i % 2])
            for weight, scales in self.far[i]:
                self.cold(x, weight, x_scales, scales, cold_out)
            rows = y.shape[0]
            written.append((post, comb, pre, y, cast.values[:rows], cast.scales[:rows]))
        torch.cuda.current_stream().wait_stream(self.side)
        return streams, written

    def run(self, rows):
        with torch.cuda.stream(self.main):
            inputs = (
                self.randn(rows, 4, HIDDEN).bfloat16(),
                torch.full((rows, 4), 0.5, device="cuda"),
                torch.full((rows, 4, 4), 0.25, device="cuda"),
                torch.full((rows, 4), 0.25, device="cuda"),
                self.randn(rows, HIDDEN).bfloat16(),
                torch.full((16, 1280), 0x3A, dtype=torch.uint8, device="cuda").view(
                    torch.float8_e4m3fn
                ),
                torch.full((16, 10), 0x7A7A7A7A, dtype=torch.uint32, device="cuda"),
                [torch.empty((rows, n), dtype=torch.bfloat16, device="cuda") for n in (1152, 1536)],
                torch.empty((rows, 8192), dtype=torch.bfloat16, device="cuda"),
            )
            with mhc_module.async_sinkhorn():
                self.chain(inputs)  # sizes every buffer before the capture
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(graph, stream=self.main), mhc_module.async_sinkhorn():
                streams, written = self.chain(inputs)
        # The engine's graphs keep each stream's priority on its nodes.
        cudart, executable = ctypes.CDLL("libcudart.so.13"), ctypes.c_void_p()
        raw = ctypes.c_void_p(graph.raw_cuda_graph())
        assert cudart.cudaGraphInstantiateWithFlags(ctypes.byref(executable), raw, 0x08) == 0
        stream, times = ctypes.c_void_p(self.main.cuda_stream), []
        torch.cuda.synchronize()
        try:
            for _ in range(REPLAYS):
                start = time.perf_counter()
                assert cudart.cudaGraphLaunch(executable, stream) == 0
                torch.cuda.synchronize()
                times.append((time.perf_counter() - start) * 1e6 / ENTRIES)
        finally:
            assert cudart.cudaGraphExecDestroy(executable) == 0
        digest = hashlib.sha256()
        for tensor in (streams, *(t for entry in written for t in entry)):
            if tensor.dtype in (torch.bfloat16, torch.float32):
                assert tensor.isfinite().all()
            digest.update(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes())
        times = times[20:]
        return dict(
            rows=rows, median_us=round(statistics.median(times), 2), best_us=round(min(times), 2),
            digest=digest.hexdigest()[:16],
        )


def main():
    init_workspace_manager(torch.device("cuda"))
    bench = Bench()
    for rows in ROWS * 2:
        print(json.dumps(bench.run(rows)), flush=True)


if __name__ == "__main__":
    main()
