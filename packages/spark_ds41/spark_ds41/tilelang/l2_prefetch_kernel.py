# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TileLang bulk L2 prefetch, the TileLang counterpart of the CuTe DSL kernel in
``l2_prefetch.py``.

Lane 0 of every CTA walks the (ptr, bytes) segment table and issues its share of the
64 KiB chunks (rounded down to 16 bytes for segment tails), each as one
``cp.async.bulk.prefetch.L2`` with an ``evict_last`` cache policy. Cache hints only;
nothing is written.

A prefetch is dropped without a sign when the memory cannot take it. Four CTAs that each
waited 200 ns after a chunk asked for 500 GB/s, twice what the memory gives, and about half
of the lines never came (experiments/2026-12-28-weights-in-the-l2 in spark-ds41f). So all
CTAs follow one schedule: a chunk goes out when the bytes before it have had their time at
``_FILL_GB_S``.
"""

# No `from __future__ import annotations`: TileLang reads the prim_func
# annotations eagerly, and the symbolic shape must resolve.
import tilelang
import tilelang.language as T
import torch

_BULK_CHUNK_BYTES = 65536
_FILL_GB_S = 220  # the rate at which all CTAs together ask for bytes; at 260 the kernels beside a fill wait

# createpolicy has no side effects (the compiler may hoist it); the prefetch does.
_HEADER = r"""
#include <stdint.h>

__device__ __forceinline__ unsigned long long l2pf_policy_evict_last() {
    unsigned long long policy;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

__device__ __forceinline__ unsigned long long l2_prefetch_globaltimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ void l2pf_bulk_prefetch(long long address, int bytes,
                                                   unsigned long long policy) {
    asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;"
                 :: "l"(address), "r"(bytes), "l"(policy));
}

template <int GRID, int CHUNK_BYTES, int GB_S>
__device__ __forceinline__ void l2_prefetch_segments_paced(
    const int64_t* __restrict__ segs,
    int nseg2) {
    if (threadIdx.x != 0) return;
    int bid = (int)blockIdx.x;
    if (bid >= GRID) return;
    unsigned long long policy = l2pf_policy_evict_last();
    unsigned long long start = l2_prefetch_globaltimer();
    int nseg = nseg2 >> 1;
    int chunk_idx = 0;
    unsigned long long before = 0;  // bytes in the chunks before this one; a GB/s is a byte a ns
    for (int s = 0; s < nseg; ++s) {
        long long base = (long long)segs[2 * s];
        long long nbytes = (long long)segs[2 * s + 1];
        for (long long off = 0; off < nbytes; off += (long long)CHUNK_BYTES) {
            long long rem = nbytes - off;
            int size = (int)((rem < (long long)CHUNK_BYTES ? rem : (long long)CHUNK_BYTES) & ~15LL);
            if (size > 0 && (chunk_idx++ % GRID) == bid) {
                while (l2_prefetch_globaltimer() - start < before / GB_S) {}
                l2pf_bulk_prefetch(base + off, size, policy);
            }
            before += (unsigned long long)size;
        }
    }
}
"""


@tilelang.jit(target="cuda")
def l2_prefetch_kernel(grid: int, block: int, chunk: int):
    """The prefetch of a shape-dynamic segment table in 64 KiB bulk-prefetch
    requests paced by ``%globaltimer`` to ``_FILL_GB_S``, however many CTAs share them."""
    g = max(1, int(grid))
    nseg2 = T.dynamic("nseg2")
    step = max(int(chunk), _BULK_CHUNK_BYTES)

    @T.prim_func
    def l2_prefetch(segs: T.Tensor((nseg2,), T.int64)):
        with T.Kernel(g, threads=32) as _bx:
            T.import_source(_HEADER)
            T.call_extern(
                f"l2_prefetch_segments_paced<{g}, {step}, {_FILL_GB_S}>",
                segs,
                nseg2,
                dtype="handle",
            )

    return l2_prefetch


def compile_launcher(grid: int, block: int, chunk: int):
    """Compile once for a shape-dynamic segment table (a cache hit once the kernel
    was prepared); returns (segs_tensor, cuda_stream_handle) -> None, like the CuTe
    launcher."""
    kernel = l2_prefetch_kernel(grid, block, chunk)

    def launch(segs: torch.Tensor, stream_handle: int) -> None:
        # TileLang launches on the current stream of the call.
        with torch.cuda.stream(
            torch.cuda.ExternalStream(stream_handle, device=segs.device)
        ):
            kernel(segs)

    return launch
