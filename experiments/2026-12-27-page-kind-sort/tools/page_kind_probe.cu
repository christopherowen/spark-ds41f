// Finds which physical address bits decide whether two pieces of memory slow each other down.
//
// Memory comes from hugetlb pages (2 MiB, 32 MiB, 512 MiB or 1 GiB), so every piece inside one page has a
// known physical address (/proc/self/pagemap, needs root). Each sweep pairs all pieces at random and reads
// every pair once, interleaved, with the whole GPU: once, because a repeated read would come from a cache.
// If the kind of a piece is the parity of some of its address bits, the time of a pair depends on the parity
// of (address a XOR address b) over those bits. A Walsh-Hadamard transform tests every such set of bits.
//
//   page_kind_probe <huge page MiB> <huge pages> <piece KiB> <sweeps> [pairs.csv]
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

#define CHECK(x)                                                                                  \
    do {                                                                                          \
        cudaError_t e_ = (x);                                                                     \
        if (e_ != cudaSuccess) {                                                                  \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

static constexpr uint32_t kRow = 2048;  // one warp reads 32 lanes x 16 bytes x 4

// Rows of a and b alternate; `mul` scatters the rows of a piece so that neighbours in time are not neighbours in memory.
__global__ void read_pair(const uint8_t* a, const uint8_t* b, uint32_t rows, uint32_t mul, uint32_t repeats, uint32_t* sink) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u, warps = gridDim.x * (blockDim.x / 32u);
    uint32_t x = 0;
    for (uint32_t r = 0; r < repeats; ++r)
        for (uint32_t i = warp; i < 2u * rows; i += warps) {
            const uint8_t* base = (i & 1u) ? b : a;
            const uint32_t row = ((i >> 1) * mul + r * 7u) & (rows - 1u);
            const volatile uint4* p = reinterpret_cast<const volatile uint4*>(base + static_cast<size_t>(row) * kRow) + lane;
#pragma unroll
            for (int u = 0; u < 4; ++u) x ^= p[32 * u].x ^ p[32 * u].w;
        }
    if (x == 0x9E3779B9u) sink[lane] = x;
}

static uint64_t physical(int pagemap, const void* p) {
    const long page = sysconf(_SC_PAGESIZE);
    uint64_t e = 0;
    const off_t at = static_cast<off_t>(reinterpret_cast<uintptr_t>(p) / page * 8);
    if (pread(pagemap, &e, 8, at) != 8 || !(e >> 63)) return 0;
    return (e & ((1ull << 55) - 1)) * page + reinterpret_cast<uintptr_t>(p) % page;
}

int main(int argc, char** argv) {
    if (argc < 5) return std::fprintf(stderr, "usage: huge_MiB pages piece_KiB sweeps [pairs.csv]\n"), 2;
    const size_t huge = std::strtoull(argv[1], nullptr, 10) << 20, n = std::strtoull(argv[2], nullptr, 10);
    const size_t piece = std::strtoull(argv[3], nullptr, 10) << 10;
    const int sweeps = std::atoi(argv[4]);
    int log_huge = 0, log_piece = 0;
    while ((size_t(1) << log_huge) < huge) ++log_huge;
    while ((size_t(1) << log_piece) < piece) ++log_piece;
    uint8_t* m = static_cast<uint8_t*>(mmap(nullptr, huge * n, PROT_READ | PROT_WRITE,
                                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | (log_huge << 26), -1, 0));
    if (m == MAP_FAILED) return std::perror("mmap"), 1;
    for (size_t i = 0; i < huge * n; i += 4096) m[i] = 1;
    const int pagemap = open("/proc/self/pagemap", O_RDONLY);
    if (pagemap < 0 || physical(pagemap, m) == 0) return std::fprintf(stderr, "no physical addresses: run as root\n"), 1;
    CHECK(cudaHostRegister(m, huge * n, cudaHostRegisterMapped));
    uint8_t* d = nullptr;
    CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d), m, 0));
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0));
    uint32_t* sink = nullptr;
    CHECK(cudaMalloc(&sink, 4096));
    cudaEvent_t from, to;
    CHECK(cudaEventCreate(&from));
    CHECK(cudaEventCreate(&to));
    const uint32_t rows = static_cast<uint32_t>(piece / kRow);
    const uint32_t mul = rows >= 1024 ? 511u : (rows / 2 - 1) | 1u;
    const size_t total = huge * n / piece;
    std::vector<uint64_t> pa(total);
    uint64_t top = 0;
    for (size_t i = 0; i < total; ++i) top |= pa[i] = physical(pagemap, m + i * piece) >> log_piece;
    int bits = 0;
    while (top >> bits) ++bits;
    if (bits > 26) return std::fprintf(stderr, "%d address bits are too many\n", bits), 1;
    std::mt19937_64 rng(20261227);
    std::vector<uint32_t> order(total);
    std::iota(order.begin(), order.end(), 0u);
    std::vector<double> sum(size_t(1) << bits, 0.0);
    std::vector<float> all, sweep(total / 2);
    std::FILE* out = argc > 5 ? std::fopen(argv[5], "w") : nullptr;
    double squares = 0.0;
    size_t used = 0;
    for (int s = -1; s < sweeps; ++s) {  // sweep -1 only brings the clocks up
        std::shuffle(order.begin(), order.end(), rng);
        for (size_t i = 0; i < total / 2; ++i) {
            CHECK(cudaEventRecord(from));
            read_pair<<<prop.multiProcessorCount, 32 * 4>>>(d + order[2 * i] * piece, d + order[2 * i + 1] * piece, rows, mul, 1, sink);
            CHECK(cudaEventRecord(to));
            CHECK(cudaEventSynchronize(to));
            float ms = 0;
            CHECK(cudaEventElapsedTime(&ms, from, to));
            sweep[i] = 1e3f * ms;
        }
        if (s < 0) continue;
        std::vector<float> sorted = sweep;
        std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end());
        const double mid = sorted[sorted.size() / 2];
        for (size_t i = 0; i < total / 2; ++i) {
            const uint64_t a = pa[order[2 * i]], b = pa[order[2 * i + 1]];
            all.push_back(sweep[i]);
            if (out) std::fprintf(out, "%llx,%llx,%.3f\n", (unsigned long long)a, (unsigned long long)b, sweep[i]);
            const double x = sweep[i] / mid - 1.0;
            if (std::fabs(x) > 0.3) continue;  // something else ran
            sum[a ^ b] += x;
            squares += x * x;
            ++used;
        }
    }
    if (out) std::fclose(out);
    std::sort(all.begin(), all.end());
    for (int q : {1, 10, 25, 50, 75, 90, 99}) {
        const double us = all[all.size() * q / 100];
        std::printf("p%-2d %.3f us %.1f GB/s\n", q, us, 2.0 * piece / us * 1e-3);
    }
    for (size_t h = 1; h < sum.size(); h *= 2)
        for (size_t i = 0; i < sum.size(); i += 2 * h)
            for (size_t j = i; j < i + h; ++j) {
                const double x = sum[j], y = sum[j + h];
                sum[j] = x + y;
                sum[j + h] = x - y;
            }
    // sum[mask] = time of pairs with even parity minus time of pairs with odd parity
    std::vector<uint32_t> best(sum.size() - 1);
    std::iota(best.begin(), best.end(), 1u);
    const size_t show = std::min<size_t>(12, best.size());
    std::partial_sort(best.begin(), best.begin() + show, best.end(),
                      [&](uint32_t x, uint32_t y) { return std::fabs(sum[x]) > std::fabs(sum[y]); });
    const double sd = std::sqrt(squares / used);
    std::printf("%zu pairs, %d address bits from bit %d, spread %.2f%%\n", used, bits, log_piece, 100 * sd);
    for (size_t k = 0; k < show; ++k) {
        std::printf("z %+7.1f  effect %+6.2f%%  bits", sum[best[k]] / (sd * std::sqrt((double)used)), 100 * 2 * sum[best[k]] / used);
        for (int b = 0; b < bits; ++b)
            if (best[k] >> b & 1) std::printf(" %d", b + log_piece);
        std::printf("\n");
    }
    CHECK(cudaHostUnregister(m));
}
