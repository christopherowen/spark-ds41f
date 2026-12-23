"""The L2 prefetch kernel with its requests released by landed data instead of a timer.

Today's kernel (``spark_ds41.tilelang.l2_prefetch_kernel``) waits 200 ns after each 64 KiB
request. It cannot see whether the data has arrived. Here every request is followed by a
probe: a 16-byte bulk copy of the request's last bytes into shared memory, which signals a
barrier when it lands. A block keeps at most ``depth`` probes in flight, and issues its next
request when the oldest one has landed. It exits once all of them have.

Chunk size, order, striping over blocks and cache policy are today's, and the request itself
is issued by today's own function. Only cache contents change: no global memory is written.
"""

# No `from __future__ import annotations`: TileLang reads the prim_func annotations eagerly.
import tilelang
import tilelang.language as T
import torch

from spark_ds41.tilelang import l2_prefetch_kernel as today

PROBE_BYTES = 16

# The wait traps after 5 ms (a 15 MB fill takes about 60 us), so that a probe that never
# lands fails the run instead of hanging the node.
_HEADER = today._HEADER + r"""
#define L2PF_PROBE_BYTES 16
#define L2PF_PROBE_TIMEOUT_NS 5000000ULL

__device__ __forceinline__ uint32_t l2pf_shared_address(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// One arrival a phase: the issuing thread's.
__device__ __forceinline__ void l2pf_landed_init(uint32_t landed) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(landed), "r"(1) : "memory");
}

// The phase ends when the thread has arrived and the probe's bytes have landed.
__device__ __forceinline__ void l2pf_probe(uint32_t sink, long long address, uint32_t landed,
                                           unsigned long long policy) {
    asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0], %1;"
                 :: "r"(landed), "r"(L2PF_PROBE_BYTES) : "memory");
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                 "[%0], [%1], %2, [%3], %4;"
                 :: "r"(sink), "l"(address), "r"(L2PF_PROBE_BYTES), "r"(landed), "l"(policy)
                 : "memory");
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(landed) : "memory");
}

__device__ __forceinline__ bool l2pf_try_landed(uint32_t landed, uint32_t parity) {
    uint32_t done;
    asm volatile("{\n"
                 ".reg .pred p;\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
                 "selp.b32 %0, 1, 0, p;\n"
                 "}"
                 : "=r"(done) : "r"(landed), "r"(parity) : "memory");
    return done != 0;
}

__device__ __forceinline__ void l2pf_wait_landed(uint32_t landed, uint32_t parity) {
    if (l2pf_try_landed(landed, parity)) return;
    unsigned long long t0 = l2_prefetch_globaltimer();
    while (!l2pf_try_landed(landed, parity)) {
        if (l2_prefetch_globaltimer() - t0 > L2PF_PROBE_TIMEOUT_NS) __trap();
    }
}

template <int GRID, int CHUNK_BYTES, int DEPTH>
__device__ __forceinline__ void l2_prefetch_segments_gated(
    const int64_t* __restrict__ segs,
    int nseg2) {
    if (threadIdx.x != 0) return;
    int bid = (int)blockIdx.x;
    if (bid >= GRID) return;
    __shared__ __align__(16) unsigned char probe_sink[DEPTH * L2PF_PROBE_BYTES];
    __shared__ __align__(8) unsigned long long probe_landed[DEPTH];
    for (int i = 0; i < DEPTH; ++i) l2pf_landed_init(l2pf_shared_address(&probe_landed[i]));
    unsigned long long policy = l2pf_policy_evict_last();
    int nseg = nseg2 >> 1;
    int issued = 0;
    int chunk_idx = 0;
    for (int s = 0; s < nseg; ++s) {
        long long base = (long long)segs[2 * s];
        long long nbytes = (long long)segs[2 * s + 1];
        for (long long off = 0; off < nbytes; off += (long long)CHUNK_BYTES) {
            if ((chunk_idx % GRID) == bid) {
                long long rem = nbytes - off;
                int size = (int)((rem < (long long)CHUNK_BYTES ? rem : (long long)CHUNK_BYTES) & ~15LL);
                if (size > 0) {
                    // Use r of a slot is phase r of its barrier.
                    int slot = issued % DEPTH;
                    int use = issued / DEPTH;
                    uint32_t landed = l2pf_shared_address(&probe_landed[slot]);
                    if (use > 0) l2pf_wait_landed(landed, (uint32_t)(use - 1) & 1u);
                    l2pf_bulk_prefetch(base + off, size, policy);
                    l2pf_probe(l2pf_shared_address(&probe_sink[slot * L2PF_PROBE_BYTES]),
                               base + off + size - L2PF_PROBE_BYTES, landed, policy);
                    ++issued;
                }
            }
            ++chunk_idx;
        }
    }
    // No copy into this block's shared memory may outlive the block.
    for (int i = issued > DEPTH ? issued - DEPTH : 0; i < issued; ++i) {
        l2pf_wait_landed(l2pf_shared_address(&probe_landed[i % DEPTH]), (uint32_t)(i / DEPTH) & 1u);
    }
}
"""


@tilelang.jit(target="cuda")
def l2_prefetch_gated_kernel(grid: int, chunk: int, depth: int):
    nseg2 = T.dynamic("nseg2")

    @T.prim_func
    def l2_prefetch_gated(segs: T.Tensor((nseg2,), T.int64)):
        with T.Kernel(grid, threads=32) as _bx:
            T.import_source(_HEADER)
            T.call_extern(
                f"l2_prefetch_segments_gated<{grid}, {chunk}, {depth}>",
                segs,
                nseg2,
                dtype="handle",
            )

    return l2_prefetch_gated


def compile_launcher(grid: int, chunk: int, depth: int):
    """``(segs, cuda_stream_handle) -> None``, as today's launcher."""
    kernel = l2_prefetch_gated_kernel(grid, chunk, depth)

    def launch(segs: torch.Tensor, stream_handle: int) -> None:
        with torch.cuda.stream(torch.cuda.ExternalStream(stream_handle, device=segs.device)):
            kernel(segs)

    return launch
