// page_kind_classify.cu of 2026-12-27-page-kind-sort, with one more measurement at the end: reads that are mixed with
// writes, for the four ways in which both can lie in the two halves of the memory (read_write_set, "reads and writes").
//
// Finds the kind of every 2 MiB piece of a memory area by timing alone, and what sorting them is worth.
//
// One launch reads many pairs of pieces back to back; a shared counter hands out the rows, so a pair ends when
// the next begins and the warp that takes the first row of a pair notes the time. Every sweep pairs all pieces at
// random. Pieces p and q of kinds +1/-1 take  middle - gap * kind(p) * kind(q);  the kinds are the assignment that
// explains the times best. Half of the sweeps decides, the other half checks.
//
//   0 sweeps: take the kinds from the addresses (with LOCATE=1) and only measure bandwidth.
//   LOCATE=1 finds the physical address of every piece with find_markers (needs sudo).
//
//   page_kind_classify <GiB> <malloc|create|pieces|huge> <handle or huge page MiB> <sweeps> <soak GiB|auto> [labels.txt]
//     soak: GPU memory taken first and kept, because the driver hands out the smallest free fragments first
//     auto: until less than 128 MiB of free blocks of 64 KiB to 1 MiB are left
//     malloc: one cudaMalloc; create: cuMemCreate handles of that size; pieces: handles of 2 MiB;
//     huge: hugetlb pages, whose physical addresses are known (needs root), to check the classifier
#include <cuda.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#define CHECK(x)                                                                                  \
    do {                                                                                          \
        cudaError_t e_ = static_cast<cudaError_t>(x);                                             \
        if (e_ != cudaSuccess) {                                                                  \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

static constexpr uint32_t kRow = 2048, kPiece = 2u << 20, kRows = kPiece / kRow;
static constexpr uint64_t kBorder = 0x1080000000ull;  // start of RAM + 64 GiB: which half of memory

__device__ __forceinline__ unsigned long long now_ns() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint32_t read_row(const uint8_t* row, uint32_t lane) {
    const uint4* p = reinterpret_cast<const uint4*>(row) + lane; uint32_t x = 0;
#pragma unroll
    for (int u = 0; u < 4; ++u) { const uint4 v = __ldg(p + 32 * u); x ^= v.x ^ v.y ^ v.z ^ v.w; }
    return x;
}

// piece[2 t], piece[2 t + 1]: the pair of test t. began[t]: when its first row was taken; began[tests]: the end.
__global__ void read_pairs(const uint8_t* base, const uint32_t* piece, uint32_t tests, uint32_t* next, unsigned long long* began, uint32_t* sink) {
    const uint32_t lane = threadIdx.x & 31u, total = tests * 2u * kRows; uint32_t x = 0;
    for (;;) {
        uint32_t i = lane == 0 ? atomicAdd(next, 1u) : 0u; i = __shfl_sync(~0u, i, 0);
        if (lane == 0 && i <= total && i % (2u * kRows) == 0) began[i / (2u * kRows)] = now_ns();
        if (i >= total) break;
        const uint32_t in = i % (2u * kRows), row = ((in >> 1) * 511u) & (kRows - 1u);
        x ^= read_row(base + static_cast<size_t>(piece[i / (2u * kRows) * 2u + (in & 1u)]) * kPiece + static_cast<size_t>(row) * kRow, lane);
    }
    if (x == 0x9E3779B9u) sink[lane] = x;
}

enum Order : int { kSpread = 0, kSlices = 1, kInOrder = 2 };
__global__ void read_set(const uint8_t* base, const uint32_t* piece, uint32_t pieces, int order, uint32_t* sink) {
    const uint32_t lane = threadIdx.x & 31u, warp = blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u, warps = gridDim.x * (blockDim.x / 32u);
    const uint32_t total = pieces * kRows, share = total / warps; uint32_t x = 0;
    for (uint32_t k = 0; k < share; ++k) {
        const uint32_t n = k * warps + warp, i = order == kSlices ? warp * share + k : order == kInOrder ? n : (n * 0x9E3779B1u) & (total - 1u);
        x ^= read_row(base + static_cast<size_t>(piece[i / kRows]) * kPiece + static_cast<size_t>(i % kRows) * kRow, lane);
    }
    if (x == 0x9E3779B9u) sink[lane] = x;
}

__device__ __forceinline__ void write_row(uint8_t* row, uint32_t lane, uint32_t x) {
    uint4* p = reinterpret_cast<uint4*>(row) + lane;
#pragma unroll
    for (int u = 0; u < 4; ++u) p[32 * u] = make_uint4(x, lane, u, x);
}
// Every warp reads rows from all over `from` and writes one row somewhere in `to` after every `every` rows it has read (0: never).
// Both sets have `pieces` pieces, a power of two, and no piece in common.
__global__ void read_write_set(uint8_t* base, const uint32_t* from, const uint32_t* to, uint32_t pieces, uint32_t every, uint32_t* sink) {
    const uint32_t lane = threadIdx.x & 31u, warp = blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u, warps = gridDim.x * (blockDim.x / 32u);
    const uint32_t total = pieces * kRows, share = total / warps; uint32_t x = 0;
    for (uint32_t k = 0; k < share; ++k) {
        const uint32_t i = ((k * warps + warp) * 0x9E3779B1u) & (total - 1u);
        x ^= read_row(base + static_cast<size_t>(from[i / kRows]) * kPiece + static_cast<size_t>(i % kRows) * kRow, lane);
        if (every && k % every == every - 1u) {
            const uint32_t j = ((k / every * warps + warp) * 0x9E3779B1u) & (total - 1u);
            write_row(base + static_cast<size_t>(to[j / kRows]) * kPiece + static_cast<size_t>(j % kRows) * kRow, lane, x);
        }
    }
    if (x == 0x9E3779B9u) sink[lane] = x;
}

// Free memory in blocks of 2 MiB and more, or of 64 KiB to 1 MiB: what the driver uses up before it splits a larger block.
static size_t free_blocks(bool of_a_piece) {
    std::FILE* f = std::fopen("/proc/buddyinfo", "r"); char line[1024]; size_t sum = 0; const size_t page = sysconf(_SC_PAGESIZE);
    while (f && std::fgets(line, sizeof line, f)) { char* at = std::strstr(line, "zone"); if (!at) continue; at += 4; while (*at == ' ') ++at; while (*at && *at != ' ') ++at;
        for (size_t block = page;; block *= 2) { char* end; const size_t n = std::strtoull(at, &end, 10); if (end == at) break; if (of_a_piece ? block >= kPiece : block >= 65536 && block < kPiece) sum += n * block; at = end; } }
    if (f) std::fclose(f);
    return sum;
}
static size_t scraps() { return free_blocks(false); }
static size_t large() { return free_blocks(true); }

// The first 16 bytes of every 64 KiB say whose they are; find_markers looks them up in physical memory.
__global__ void write_markers(uint8_t* base, const uint32_t* number, uint32_t chunks, unsigned long long magic) {
    for (uint32_t c = blockIdx.x * blockDim.x + threadIdx.x; c < chunks; c += gridDim.x * blockDim.x)
        *reinterpret_cast<unsigned long long*>(base + static_cast<size_t>(number[c / 32]) * kPiece + (c % 32) * 65536u) = magic,
        *reinterpret_cast<unsigned long long*>(base + static_cast<size_t>(number[c / 32]) * kPiece + (c % 32) * 65536u + 8) = c;
}
// Physical address of every piece, 0 for one that is not 2 MiB in one stretch.
static std::vector<uint64_t> locate(uint8_t* base, const std::vector<uint32_t>& number) {
    const uint32_t total = number.size(); const unsigned long long magic = 0x5eed000000000000ull | (std::chrono::system_clock::now().time_since_epoch().count() & 0xffffffffffffull);
    uint32_t* list; CHECK(cudaMalloc(&list, total * 4)); CHECK(cudaMemcpy(list, number.data(), total * 4, cudaMemcpyHostToDevice));
    write_markers<<<48, 256>>>(base, list, total * 32, magic); CHECK(cudaDeviceSynchronize());
    void* other; CHECK(cudaMalloc(&other, 64u << 20)); CHECK(cudaMemset(other, 1, 64u << 20)); CHECK(cudaDeviceSynchronize()); CHECK(cudaFree(other)); CHECK(cudaFree(list)); // pushes the markers out of the GPU's cache
    char command[128]; std::snprintf(command, sizeof command, "sudo -n ./find_markers %llx", magic); std::FILE* f = popen(command, "r");
    std::vector<uint64_t> chunk(total * 32, 0); unsigned long long c, a; size_t found = 0; while (f && std::fscanf(f, "%llu %llx", &c, &a) == 2) if (c < chunk.size()) { found += chunk[c] == 0; chunk[c] = a; } if (f) pclose(f);
    std::vector<uint64_t> out(total, 0); uint32_t whole = 0, aligned = 0;
    for (uint32_t i = 0; i < total; ++i) { bool one = chunk[i * 32] != 0; for (int k = 1; k < 32; ++k) one = one && chunk[i * 32 + k] == chunk[i * 32] + k * 65536ull; whole += one; aligned += one && chunk[i * 32] % kPiece == 0; if (one) out[i] = chunk[i * 32]; }
    size_t steps[4] = {0, 0, 0, 0}; for (uint32_t i = 0; i + 1 < total; ++i) if (out[i] && out[i + 1]) { const long long q = (long long)out[i + 1] - (long long)out[i]; ++steps[q == kPiece ? 0 : q == -(long long)kPiece ? 1 : std::llabs(q) < (32ll << 20) ? 2 : 3]; }
    std::printf("located %.2f%% of chunks; pieces in one stretch %.2f%%, aligned %.2f%%; next piece: +2 MiB %zu, -2 MiB %zu, less than 32 MiB away %zu, farther %zu\n", 100.0 * found / chunk.size(), 100.0 * whole / total, 100.0 * aligned / total, steps[0], steps[1], steps[2], steps[3]);
    return out;
}

// How often the memory changes from one half to the other, and how pure windows of 512 MiB are.
static void halves(const std::vector<uint64_t>& pa) {
    int changes = 0; std::string line; double pure = 0; const uint32_t window = 256;
    for (uint32_t i = 1; i < pa.size(); ++i) changes += (pa[i] >= kBorder) != (pa[i - 1] >= kBorder);
    for (uint32_t w = 0; w + window <= pa.size(); w += window) { int up = 0; for (uint32_t i = w; i < w + window; ++i) up += pa[i] >= kBorder; const double share = double(up) / window; pure += std::max(share, 1 - share); line += share < 0.02 ? 'L' : share > 0.98 ? 'U' : char('0' + int(share * 10)); }
    std::printf("changes of half: %d; windows of 512 MiB are %.1f%% one half on average\n  %s\n", changes, 100 * pure / (pa.size() / window), line.c_str());
}

struct Pair { uint32_t a, b; float w; };  // w > 0: faster than the middle, so probably the same kind

// Kinds in [-1, 1] that explain the pairs best.
static std::vector<double> solve(const std::vector<Pair>& pairs, uint32_t n, std::mt19937_64& rng) {
    std::vector<double> best; double best_fit = -1e300;
    for (int start = 0; start < 4; ++start) {
        std::vector<double> x(n), f(n); for (double& v : x) v = (rng() & 1) ? 1.0 : -1.0;
        for (int it = 0; it < 60; ++it) {
            std::fill(f.begin(), f.end(), 0.0);
            for (const Pair& p : pairs) { f[p.a] += p.w * x[p.b]; f[p.b] += p.w * x[p.a]; }
            double rms = 0; for (double v : f) rms += v * v; rms = std::sqrt(rms / n) + 1e-12;
            for (uint32_t i = 0; i < n; ++i) x[i] = std::tanh((it < 30 ? 1.0 : 2.5) * f[i] / rms);
        }
        double fit = 0; for (const Pair& p : pairs) fit += p.w * x[p.a] * x[p.b];
        if (fit > best_fit) { best_fit = fit; best = x; }
    }
    return best;
}

int main(int argc, char** argv) {
    if (argc < 6) return std::fprintf(stderr, "usage: GiB malloc|create|pieces|huge handle_MiB sweeps soak_GiB [labels.txt]\n"), 2;
    const size_t bytes = std::strtoull(argv[1], nullptr, 10) << 30; const std::string how = argv[2];
    const size_t handle = how == "pieces" ? kPiece : std::strtoull(argv[3], nullptr, 10) << 20; const int sweeps = std::atoi(argv[4]);
    const uint32_t total = bytes / kPiece; uint8_t* d = nullptr; std::vector<uint64_t> pa;
    void* soak = nullptr; size_t soaked = std::strtoull(argv[5], nullptr, 10) << 30; CHECK(cudaMalloc(&soak, soaked + (1 << 20)));
    if (std::string(argv[5]) == "auto") while (scraps() > (128u << 20) && soaked < (size_t(40) << 30)) { CHECK(cudaMalloc(&soak, 64u << 20)); CHECK(cudaMemset(soak, 0, 64u << 20)); soaked += 64u << 20; }
    std::vector<uint32_t> number(total); std::iota(number.begin(), number.end(), 0u); // of every piece, from the lowest address on
    if (how == "malloc") { CHECK(cudaMalloc(&d, bytes)); }
    else if (how == "huge") {
        int log2 = 0; while ((size_t(1) << log2) < handle) ++log2;
        uint8_t* m = static_cast<uint8_t*>(mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | (log2 << 26), -1, 0));
        if (m == MAP_FAILED) return std::perror("mmap"), 1;
        for (size_t i = 0; i < bytes; i += 4096) m[i] = 1;
        const int fd = open("/proc/self/pagemap", O_RDONLY); const long page = sysconf(_SC_PAGESIZE);
        for (uint32_t i = 0; i < total; ++i) { uint64_t e = 0; if (pread(fd, &e, 8, reinterpret_cast<uintptr_t>(m + size_t(i) * kPiece) / page * 8) != 8) return 1; pa.push_back((e & ((1ull << 55) - 1)) * page); }
        CHECK(cudaHostRegister(m, bytes, cudaHostRegisterMapped)); CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d), m, 0));
    } else {
        CUdeviceptr va = 0; CHECK(cuMemAddressReserve(&va, bytes, size_t(1) << 30, 0, 0));
        CUmemAllocationProp p{}; p.type = CU_MEM_ALLOCATION_TYPE_PINNED; p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        for (size_t at = 0; at < bytes; at += handle) { CUmemGenericAllocationHandle h; CHECK(cuMemCreate(&h, handle, &p, 0)); CHECK(cuMemMap(va + at, handle, 0, h, 0)); CHECK(cuMemRelease(h)); }
        CUmemAccessDesc a{}; a.location = p.location; a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE; CHECK(cuMemSetAccess(va, bytes, &a, 1)); d = reinterpret_cast<uint8_t*>(va);
    }
    if (how != "huge") CHECK(cudaMemset(d, 1, bytes));
    if (how != "huge" && std::getenv("LOCATE")) { pa = locate(d, number); halves(pa); }
    std::printf("== %zu GiB from %s, handles of %zu MiB, after a soak of %.1f GiB\n", bytes >> 30, how.c_str(), handle >> 20, soaked / 1073741824.0);
    if (sweeps == 0 && pa.empty()) return std::fprintf(stderr, "0 sweeps need LOCATE\n"), 2;
    cudaDeviceProp prop{}; CHECK(cudaGetDeviceProperties(&prop, 0));
    uint32_t *list, *sink, *next; unsigned long long* began; const uint32_t tests = total / 2;
    CHECK(cudaMalloc(&list, total * 4)); CHECK(cudaMalloc(&sink, 4096)); CHECK(cudaMalloc(&next, 4)); CHECK(cudaMalloc(&began, (tests + 1) * 8));
    std::mt19937_64 rng(20261227); std::vector<uint32_t> order(total); std::iota(order.begin(), order.end(), 0u);
    std::vector<unsigned long long> t(tests + 1); std::vector<Pair> half[2]; std::vector<float> times; unsigned long long step = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int s = -1; s < sweeps; ++s) {
        std::shuffle(order.begin(), order.end(), rng); std::vector<uint32_t> at(total); for (uint32_t i = 0; i < total; ++i) at[i] = number[order[i]]; CHECK(cudaMemcpy(list, at.data(), total * 4, cudaMemcpyHostToDevice)); CHECK(cudaMemset(next, 0, 4));
        read_pairs<<<prop.multiProcessorCount, 32 * 4>>>(d, list, tests, next, began, sink); CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(t.data(), began, (tests + 1) * 8, cudaMemcpyDeviceToHost)); if (s < 0) continue;
        std::vector<float> us(tests); for (uint32_t i = 0; i < tests; ++i) { us[i] = (t[i + 1] - t[i]) * 1e-3f; step = std::__gcd(step, t[i + 1] - t[i]); }
        for (uint32_t i = 0; i < tests; ++i) { // against the middle of its neighbours, so that a drift does not count
            const uint32_t from = i > 128 ? std::min(i - 128, tests - 257) : 0; std::vector<float> near(us.begin() + from, us.begin() + std::min(tests, from + 257));
            std::nth_element(near.begin(), near.begin() + near.size() / 2, near.end()); const float w = 1.0f - us[i] / near[near.size() / 2];
            times.push_back(us[i]); if (std::fabs(w) < 0.25f) half[s & 1].push_back({order[2 * i], order[2 * i + 1], w});
        }
    }
    std::vector<double> z(total); for (uint32_t i = 0; i < total; ++i) z[i] = !pa.empty() && pa[i] >= kBorder ? 1 : -1;
    if (sweeps > 0) {
    const double read_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::sort(times.begin(), times.end());
    std::printf("%zu pairs in %.0f ms, clock step %llu ns; us p5 %.2f p25 %.2f p50 %.2f p75 %.2f p95 %.2f\n", times.size(), read_ms, step, times[times.size() / 20], times[times.size() / 4], times[times.size() / 2], times[times.size() * 3 / 4], times[times.size() * 19 / 20]);
    const auto x = solve(half[0], total, rng), y = solve(half[1], total, rng);
    std::vector<Pair> both = half[0]; both.insert(both.end(), half[1].begin(), half[1].end()); z = solve(both, total, rng);
    const auto agree = [&](const std::vector<double>& a, const std::vector<double>& b) { int n = 0; for (uint32_t i = 0; i < total; ++i) n += (a[i] > 0) == (b[i] > 0); return 100.0 * std::max<int>(n, total - n) / total; };
    double mean[2] = {0, 0}, sq = 0; int count[2] = {0, 0}; // times of the second half by the kinds of the first
    for (const Pair& p : half[1]) { const int same = (x[p.a] > 0) == (x[p.b] > 0); mean[same] += p.w; sq += p.w * p.w; ++count[same]; }
    mean[0] /= count[0]; mean[1] /= count[1]; const double sd = std::sqrt(sq / half[1].size());
    int plus = 0; for (double v : z) plus += v > 0;
    std::printf("two halves agree on %.2f%% of pieces; unseen pairs: same kind %.2f%% faster, z %.1f, spread %.2f%%; kinds %d : %d\n", agree(x, y), 100 * (mean[1] - mean[0]), (mean[1] - mean[0]) / (sd * std::sqrt(1.0 / count[0] + 1.0 / count[1])), 100 * sd, plus, total - plus);
    if (!pa.empty()) { // which address bits give the kinds? every set of bits at once
        std::vector<double> sum(size_t(1) << 17, 0.0); uint32_t known = 0; for (uint32_t i = 0; i < total; ++i) if (pa[i]) { sum[(pa[i] >> 21) & 0x1FFFF] += z[i] > 0 ? 1 : -1; ++known; }
        for (size_t h = 1; h < sum.size(); h *= 2) for (size_t i = 0; i < sum.size(); i += 2 * h) for (size_t j = i; j < i + h; ++j) { const double u = sum[j], v = sum[j + h]; sum[j] = u + v; sum[j + h] = u - v; }
        std::vector<uint32_t> best(sum.size()); std::iota(best.begin(), best.end(), 0u); std::partial_sort(best.begin(), best.begin() + 6, best.end(), [&](uint32_t a, uint32_t b) { return std::fabs(sum[a]) > std::fabs(sum[b]); });
        for (int k = 0; k < 6; ++k) { std::printf("  rule fits %.2f%% of pieces: bits", 50 + 50 * std::fabs(sum[best[k]]) / std::max(1u, known)); for (int b = 0; b < 17; ++b) if (best[k] >> b & 1) std::printf(" %d", b + 21); std::printf("\n"); }
    }
    if (!pa.empty()) { std::vector<double> truth(total); for (uint32_t i = 0; i < total; ++i) truth[i] = pa[i] >= kBorder ? 1 : -1; std::printf("agrees with the address rule on %.2f%% of pieces\n", agree(z, truth)); }
    std::printf("kind of piece i against i + n:");
    for (uint32_t n : {1u, 2u, 3u, 4u, 8u, 16u, 32u, 64u, 128u, 256u}) { double c = 0; for (uint32_t i = 0; i + n < total; ++i) c += (z[i] > 0) == (z[i + n] > 0) ? 1 : -1; std::printf(" %u:%+.2f", n, c / (total - n)); }
    std::printf("\nfirst pieces: "); for (uint32_t i = 0; i < std::min(total, 128u); ++i) std::printf("%d", z[i] > 0); std::printf("\n");
    if (argc > 6) { std::FILE* f = std::fopen(argv[6], "w"); for (uint32_t i = 0; i < total; ++i) std::fprintf(f, "%d %.4f %llx\n", z[i] > 0, z[i], pa.empty() ? 0ull : (unsigned long long)pa[i]); std::fclose(f); }

    }
    std::vector<uint32_t> of[2]; for (uint32_t i = 0; i < total; ++i) of[z[i] > 0].push_back(i);
    const uint32_t per_set = 256; if (std::min(of[0].size(), of[1].size()) < per_set) return std::printf("too few pieces of one kind for sets\n"), 0;
    const auto take = [&](std::vector<uint32_t> v) { std::shuffle(v.begin(), v.end(), rng); v.resize(per_set); return v; };
    struct Way { const char* name; std::function<std::vector<uint32_t>()> pick; };
    const std::vector<Way> ways = {
        {"as allocated", [&] { std::vector<uint32_t> v(per_set); std::iota(v.begin(), v.end(), uint32_t(rng() % (total / per_set)) * per_set); return v; }},
        {"half and half", [&] { auto a = take(of[0]), b = take(of[1]); std::copy(b.begin(), b.begin() + per_set / 2, a.begin()); std::shuffle(a.begin(), a.end(), rng); return a; }},
        {"one kind", [&] { return take(of[rng() & 1]); }}};
    cudaEvent_t from, to; CHECK(cudaEventCreate(&from)); CHECK(cudaEventCreate(&to));
    for (int warps : {4, 8}) for (int way : {kSpread, kSlices, kInOrder}) {
        std::vector<std::vector<double>> g(ways.size());
        for (int r = 0; r < 60; ++r) { std::vector<int> o = {0, 1, 2}; std::shuffle(o.begin(), o.end(), rng);
            for (int w : o) { auto v = ways[w].pick(); for (uint32_t& i : v) i = number[i]; CHECK(cudaMemcpy(list, v.data(), per_set * 4, cudaMemcpyHostToDevice)); CHECK(cudaEventRecord(from)); read_set<<<prop.multiProcessorCount, 32 * warps>>>(d, list, per_set, way, sink); CHECK(cudaEventRecord(to)); CHECK(cudaEventSynchronize(to)); float ms = 0; CHECK(cudaEventElapsedTime(&ms, from, to)); g[w].push_back(double(per_set) * kPiece / ms * 1e-6); } }
        std::printf("%-8s %d warps/SM:", way == kSpread ? "spread" : way == kSlices ? "slices" : "in order", warps);
        for (size_t w = 0; w < ways.size(); ++w) { std::sort(g[w].begin(), g[w].end()); std::printf("  %s %.1f [%.1f %.1f]", ways[w].name, g[w][30], g[w][6], g[w][53]); }
        std::printf(" GB/s\n");
    }

    // reads and writes
    if (std::min(of[0].size(), of[1].size()) < 2 * per_set) return std::printf("too few pieces of one kind for reads and writes\n"), 0;
    const char* const names[] = {"both mixed", "same half", "other half", "writes mixed"};
    uint32_t* to_list; CHECK(cudaMalloc(&to_list, per_set * 4));
    std::printf("reads and writes, 8 warps/SM, GB/s of both together: median [p10 p90]. mixed: half of the pieces from each half of the memory\n");
    for (uint32_t every : {0u, 16u, 8u, 4u, 2u, 1u}) {
        std::vector<std::vector<double>> g(4);
        for (int r = 0; r < 60; ++r) { std::vector<int> o = {0, 1, 2, 3}; std::shuffle(o.begin(), o.end(), rng);
            for (int w : o) {
                std::vector<uint32_t> a = of[0], b = of[1]; std::shuffle(a.begin(), a.end(), rng); std::shuffle(b.begin(), b.end(), rng); if (rng() & 1) a.swap(b);
                std::vector<uint32_t> from_set, to_set; const uint32_t h = per_set / 2; const auto add = [](std::vector<uint32_t>& v, const std::vector<uint32_t>& u, uint32_t at, uint32_t n) { v.insert(v.end(), u.begin() + at, u.begin() + at + n); };
                if (w == 0) { add(from_set, a, 0, h); add(from_set, b, 0, h); } else add(from_set, a, 0, per_set);
                if (w == 1) add(to_set, a, per_set, per_set); else if (w == 2) add(to_set, b, 0, per_set); else { add(to_set, a, per_set, h); add(to_set, b, per_set, h); }
                std::shuffle(from_set.begin(), from_set.end(), rng); std::shuffle(to_set.begin(), to_set.end(), rng);
                for (uint32_t& i : from_set) i = number[i]; for (uint32_t& i : to_set) i = number[i];
                CHECK(cudaMemcpy(list, from_set.data(), per_set * 4, cudaMemcpyHostToDevice)); CHECK(cudaMemcpy(to_list, to_set.data(), per_set * 4, cudaMemcpyHostToDevice));
                CHECK(cudaEventRecord(from)); read_write_set<<<prop.multiProcessorCount, 32 * 8>>>(d, list, to_list, per_set, every, sink); CHECK(cudaEventRecord(to)); CHECK(cudaEventSynchronize(to));
                float ms = 0; CHECK(cudaEventElapsedTime(&ms, from, to)); const uint32_t warps = prop.multiProcessorCount * 8, share = per_set * kRows / warps;
                g[w].push_back(double(share + (every ? share / every : 0)) * warps * kRow / ms * 1e-6);
            } }
        if (every) std::printf("1 row written per %2u read:", every); else std::printf("only reads:               ");
        for (int w = 0; w < 4; ++w) { std::sort(g[w].begin(), g[w].end()); std::printf("  %s %.1f [%.1f %.1f]", names[w], g[w][30], g[w][6], g[w][53]); }
        std::printf("\n");
    }
}
