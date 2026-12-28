// Reads, writes and prefetches of a memory range with a chosen L2 eviction class, and a sampler that tells how much of a range the L2 holds.
// A shared library for Python (ctypes): nvcc -O3 -std=c++17 -arch=sm_121 -shared -Xcompiler -fPIC -o libl2probe.so l2_probe.cu
//
// Classes: 0 none given, 1 evict_first, 2 evict_normal, 3 evict_last, 4 evict_unchanged.
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>

using u64 = unsigned long long;

template <int CLASS>
__device__ __forceinline__ u64 policy() {
    u64 p = 0;
    if constexpr (CLASS == 1) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    if constexpr (CLASS == 2) asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
    if constexpr (CLASS == 3) asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    if constexpr (CLASS == 4) asm("createpolicy.fractional.L2::evict_unchanged.b64 %0, 1.0;" : "=l"(p));
    return p;
}

// 16 bytes from global memory past the L1, as a plain load.
template <int CLASS>
__device__ __forceinline__ uint32_t load(u64 at, u64 p) {
    uint32_t a, b, c, d;
    if constexpr (CLASS == 0)
        asm volatile("ld.global.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(at));
    else
        asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(at), "l"(p));
    return a ^ b ^ c ^ d;
}

__device__ __forceinline__ uint32_t mix(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16);
}

template <int CLASS>
__global__ void read_range(u64 base, u64 bytes, uint32_t* sink) {
    const u64 step = (u64)gridDim.x * blockDim.x * 16;
    const u64 p = policy<CLASS>();
    uint32_t x = 0;
    for (u64 at = ((u64)blockIdx.x * blockDim.x + threadIdx.x) * 16; at < bytes; at += step) x ^= load<CLASS>(base + at, p);
    if (x == 0x9E3779B9u) sink[threadIdx.x] = x;
}

// The same through cp.async into shared memory, the instruction of the engine's dense decode tiles (128-byte L2 fetches).
template <int CLASS>
__global__ void copy_range(u64 base, u64 bytes, uint32_t* sink) {
    __shared__ uint4 room[256];
    const u64 step = (u64)gridDim.x * blockDim.x * 16;
    const u64 p = policy<CLASS>();
    u64 to;  // the address itself, so that the compiler keeps the room
    asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(to) : "l"((u64)&room[threadIdx.x]));
    for (u64 at = ((u64)blockIdx.x * blockDim.x + threadIdx.x) * 16; at < bytes; at += step) {
        if constexpr (CLASS == 0)
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" ::"l"(to), "l"(base + at));
        else
            asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::128B [%0], [%1], 16, %2;" ::"l"(to), "l"(base + at), "l"(p));
        asm volatile("cp.async.wait_all;");
    }
    if (room[threadIdx.x].x == 0x9E3779B9u) sink[threadIdx.x] = 1;
}

template <int CLASS>
__global__ void write_range(u64 base, u64 bytes) {
    const u64 step = (u64)gridDim.x * blockDim.x * 16;
    const u64 p = policy<CLASS>();
    for (u64 at = ((u64)blockIdx.x * blockDim.x + threadIdx.x) * 16; at < bytes; at += step) {
        if constexpr (CLASS == 0)
            asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};" ::"l"(base + at), "r"(0));
        else
            asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %1, %1, %1}, %2;" ::"l"(base + at), "r"(0), "l"(p));
    }
}

// The engine's prefetch (l2_prefetch_kernel.py): 64 KiB requests, a burst of two a block, then one every 200 ns a block.
template <int CLASS>
__global__ void prefetch_range(u64 base, u64 bytes, int delay_ns) {
    if (threadIdx.x != 0) return;
    const u64 p = policy<CLASS>();
    int issued = 0;
    for (u64 at = (u64)blockIdx.x * 65536; at < bytes; at += (u64)gridDim.x * 65536) {
        const int size = (int)((bytes - at < 65536 ? bytes - at : 65536) & ~15ull);
        if (!size) break;
        asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" ::"l"(base + at), "r"(size), "l"(p));
        if (++issued >= 2 && delay_ns > 0) {
            u64 from, now;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(from));
            do asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            while (now - from < (u64)delay_ns);
        }
    }
}

// The same with requests of any size, paced by the SM's own clock: block b sends its n-th request at n * cycles, all blocks evenly spread in time.
template <int CLASS>
__global__ void prefetch_even(u64 base, u64 bytes, int chunk, int cycles) {
    if (threadIdx.x != 0) return;
    const u64 p = policy<CLASS>(), from = clock64() - (u64)cycles * (gridDim.x - blockIdx.x) / gridDim.x;
    u64 n = 0;
    for (u64 at = (u64)blockIdx.x * chunk; at < bytes; at += (u64)gridDim.x * chunk) {
        const int size = (int)((bytes - at < (u64)chunk ? bytes - at : (u64)chunk) & ~15ull);
        if (!size) break;
        for (++n; clock64() - from < n * cycles;) {}
        asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" ::"l"(base + at), "r"(size), "l"(p));
    }
}

// A fill that cannot be dropped: bulk copies into shared memory, `depth` of them under way in a block, the next one sent when the oldest has landed.
template <int CLASS>
__global__ void fill_range(u64 base, u64 bytes, int chunk, int depth) {
    extern __shared__ __align__(128) unsigned char room[];
    if (threadIdx.x != 0) return;
    const u64 p = policy<CLASS>();
    auto shared = [&](int offset) { u64 a; asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(a) : "l"((u64)&room[offset])); return a; };
    for (int d = 0; d < depth; ++d) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"l"(shared(d * 8)));
    asm volatile("fence.mbarrier_init.release.cluster;");
    int n = 0;
    auto wait = [&](int i) {
        uint32_t done = 0;
        while (!done)
            asm volatile("{ .reg .pred q; mbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2; selp.u32 %0, 1, 0, q; }" : "=r"(done) : "l"(shared(i % depth * 8)), "r"((i / depth) & 1));
    };
    for (u64 at = (u64)blockIdx.x * chunk; at < bytes; at += (u64)gridDim.x * chunk, ++n) {
        const int size = (int)((bytes - at < (u64)chunk ? bytes - at : (u64)chunk) & ~15ull);
        if (!size) break;
        if (n >= depth) wait(n - depth);
        const u64 bar = shared(n % depth * 8);
        asm volatile("{ .reg .b64 t; mbarrier.arrive.expect_tx.shared::cta.b64 t, [%0], %1; }" ::"l"(bar), "r"(size));
        asm volatile("cp.async.bulk.shared::cluster.global.L2::cache_hint.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3], %4;"
                     ::"l"(shared(128 + n % depth * chunk)), "l"(base + at), "r"(size), "l"(bar), "l"(p));
    }
    for (int i = n > depth ? n - depth : 0; i < n; ++i) wait(i);
}

// Holds a stream for a time, as latency-bound kernels do that leave the memory idle.
__global__ void spin(int cycles) { const u64 from = clock64(); while (clock64() - from < (u64)cycles) {} }

// A stand-in for latency-bound kernels: loads that each depend on the one before, all over a range, one chain a block.
__global__ void walk_range(u64 base, u64 bytes, int loads, uint32_t seed, uint32_t* sink) {
    if (threadIdx.x != 0) return;
    const u64 lines = bytes / 128;
    uint32_t x = seed * 2654435761u + blockIdx.x;
    for (int i = 0; i < loads; ++i) x = mix(x + i) ^ (load<1>(base + mix(x) % lines * 128, policy<1>()) & 1);
    if (x == 0x9E3779B9u) sink[0] = x;
}

// The moments at which %globaltimer changes: (globaltimer ns, clock64) pairs.
__global__ void timer_steps(u64* out, int n) {
    if (threadIdx.x != 0) return;
    u64 last, now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(last));
    for (int i = 0; i < n;) {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (now != last) { out[2 * i] = now; out[2 * i + 1] = clock64(); last = now; ++i; }
    }
}


// Cycles of one 16-byte load from each of `samples` lines spread over the range, one load at a time on an SM. The load asks for evict_unchanged. A line
// 2 KiB away is loaded first, so that the page's translation is there. With `cycles` null, counts[0] += loads and counts[1] += loads under `limit`.
__global__ void sample_range(u64 base, u64 bytes, int samples, uint32_t seed, uint32_t* cycles, uint32_t limit, uint32_t* counts) {
    if (threadIdx.x != 0) return;
    __shared__ volatile uint32_t keep;
    const u64 p = policy<4>(), lines = bytes / 128;
    uint32_t seen = 0, held = 0;
    if (counts) seed ^= counts[0];
    for (int s = blockIdx.x; s < samples; s += gridDim.x) {
        const u64 first = lines * s / samples, room = lines * (s + 1) / samples - first;
        const u64 at = (first + (room ? mix(seed * 2654435761u + s) % room : 0)) * 128;
        keep = load<4>(base + (at ^ 2048) % (lines * 128), p);
        const u64 from = clock64();
        keep = load<4>(base + at + (keep & 0), p);
        const uint32_t took = (uint32_t)(clock64() - from);
        if (cycles) cycles[s] = took;
        ++seen; held += took < limit;
    }
    if (counts) { atomicAdd(&counts[0], seen); atomicAdd(&counts[1], held); }
}

static uint32_t* sink() {
    static uint32_t* at = nullptr;
    if (!at && cudaMalloc(&at, 4096) != cudaSuccess) at = nullptr;
    return at;
}

#define BY_CLASS(NAME, GRID, BLOCK, ...)                                                      \
    switch (kind) {                                                                           \
        case 0: NAME<0><<<GRID, BLOCK, 0, stream>>>(__VA_ARGS__); break;                      \
        case 1: NAME<1><<<GRID, BLOCK, 0, stream>>>(__VA_ARGS__); break;                      \
        case 2: NAME<2><<<GRID, BLOCK, 0, stream>>>(__VA_ARGS__); break;                      \
        case 3: NAME<3><<<GRID, BLOCK, 0, stream>>>(__VA_ARGS__); break;                      \
        default: NAME<4><<<GRID, BLOCK, 0, stream>>>(__VA_ARGS__);                            \
    }                                                                                         \
    return (int)cudaGetLastError();

extern "C" {
int l2_ready() { return sink() ? 0 : 1; }
int l2_read(u64 base, u64 bytes, int kind, cudaStream_t stream) { BY_CLASS(read_range, 192, 256, base, bytes, sink()) }
int l2_copy(u64 base, u64 bytes, int kind, cudaStream_t stream) { BY_CLASS(copy_range, 192, 256, base, bytes, sink()) }
int l2_write(u64 base, u64 bytes, int kind, cudaStream_t stream) { BY_CLASS(write_range, 192, 256, base, bytes) }
int l2_prefetch(u64 base, u64 bytes, int kind, int delay_ns, cudaStream_t stream) { BY_CLASS(prefetch_range, 4, 32, base, bytes, delay_ns) }
int l2_prefetch_even(u64 base, u64 bytes, int kind, int blocks, int chunk, int cycles, cudaStream_t stream) { BY_CLASS(prefetch_even, blocks, 32, base, bytes, chunk, cycles) }
int l2_fill(u64 base, u64 bytes, int kind, int blocks, int chunk, int depth, cudaStream_t stream) {
    const int room = 128 + chunk * depth;
    void (*fill)(u64, u64, int, int) = kind == 1 ? fill_range<1> : kind == 2 ? fill_range<2> : fill_range<3>;
    if (auto code = cudaFuncSetAttribute(fill, cudaFuncAttributeMaxDynamicSharedMemorySize, room)) return (int)code;  // more than 48 KiB must be asked for
    fill<<<blocks, 32, room, stream>>>(base, bytes, chunk, depth);
    return (int)cudaGetLastError();
}
int l2_spin(int cycles, cudaStream_t stream) { spin<<<1, 32, 0, stream>>>(cycles); return (int)cudaGetLastError(); }
int l2_walk(u64 base, u64 bytes, int blocks, int loads, uint32_t seed, cudaStream_t stream) {
    walk_range<<<blocks, 32, 0, stream>>>(base, bytes, loads, seed, sink());
    return (int)cudaGetLastError();
}
int l2_timer(u64* out, int n, cudaStream_t stream) { timer_steps<<<1, 32, 0, stream>>>(out, n); return (int)cudaGetLastError(); }
int l2_sample(u64 base, u64 bytes, int samples, uint32_t seed, uint32_t* cycles, uint32_t limit, uint32_t* counts, cudaStream_t stream) {
    sample_range<<<samples < 48 ? samples : 48, 32, 0, stream>>>(base, bytes, samples, seed, cycles, limit, counts);
    return (int)cudaGetLastError();
}
}
