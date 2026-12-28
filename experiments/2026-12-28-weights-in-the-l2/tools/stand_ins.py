"""Two helper kernels of the bench: a delay, and a stand-in for latency-bound work."""

import tilelang
import tilelang.language as T

WALKERS = 4  # a block: enough to see latency, too few to need bandwidth

_HEADER = r"""
#include <stdint.h>

__device__ __forceinline__ int bench_spin(int ns) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    } while (t - t0 < (unsigned long long)ns);
    return 1;
}

__device__ __forceinline__ int bench_walk(const void* table, int at, int steps) {
    const int* next = reinterpret_cast<const int*>(table);
    for (int i = 0; i < steps; ++i) at = next[at];
    return at;
}
"""


@tilelang.jit(target="cuda")
def spin_kernel():
    """Hold the stream for ``ns`` while the host queues the work to be timed behind it."""

    @T.prim_func
    def bench_spin_ns(out: T.Tensor((1,), T.int32), ns: T.int32):
        with T.Kernel(1, threads=32) as _bx:
            T.import_source(_HEADER)
            if T.get_thread_binding() == 0:
                out[0] = T.call_extern("int32", "bench_spin", ns)

    return bench_spin_ns


@tilelang.jit(target="cuda")
def walk_kernel(blocks: int):
    """Dependent loads through a random cycle: its time is memory latency times ``steps``."""
    entries = T.dynamic("entries")

    @T.prim_func
    def bench_latency_walk(
        table: T.Tensor((entries,), T.int32),
        out: T.Tensor((blocks, WALKERS), T.int32),
        steps: T.int32,
    ):
        with T.Kernel(blocks, threads=32) as (bx,):
            T.import_source(_HEADER)
            tx = T.get_thread_binding()
            if tx < WALKERS:
                out[bx, tx] = T.call_extern(
                    "int32", "bench_walk", T.address_of(table[0]), bx * WALKERS + tx, steps
                )

    return bench_latency_walk
