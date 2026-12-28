// Plain reads of GPU memory whose physical address is known: what the half of the DRAM, the size of the pages and other traffic do to the
// rate, what memory in many small handles costs, and how well timing alone tells the halves apart.
//
//   halves_probe <GiB> <handle MiB>      needs ./find_markers and sudo for the addresses
//
// Memory is looked at in pieces of 2 MiB. "Whole": one aligned 2 MiB block of the DRAM. "Small": in one half, but put together from smaller blocks.
#include <cuda.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

static constexpr uint32_t kRow = 2048, kPiece = 2u << 20, kRows = kPiece / kRow, kSet = 256, kOther = 64;
static constexpr uint64_t kBorder = 0x1080000000ull;
using List = std::vector<uint32_t>;
static std::mt19937_64 rng(20261228);
static double seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

__device__ __forceinline__ unsigned long long now_ns() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint32_t read_row(const uint8_t* row, uint32_t lane) {
    const uint4* p = reinterpret_cast<const uint4*>(row) + lane; uint32_t x = 0;
#pragma unroll
    for (int u = 0; u < 4; ++u) { const uint4 v = p[32 * u]; x ^= v.x ^ v.y ^ v.z ^ v.w; }
    return x;
}
__device__ __forceinline__ void write_row(uint8_t* row, uint32_t lane, uint32_t x) {
    uint4* p = reinterpret_cast<uint4*>(row) + lane;
#pragma unroll
    for (int u = 0; u < 4; ++u) p[32 * u] = make_uint4(x, x + 1, x + 2, x + 3);
}

// Reads kSet pieces, spread. After every 32 rows a warp also reads (other = 1) or writes (2) one row of the kOther other pieces.
__global__ void read_set(uint8_t* base, const uint32_t* piece, const uint32_t* others, int other, uint32_t* sink) {
    const uint32_t lane = threadIdx.x & 31u, warp = blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u, warps = gridDim.x * (blockDim.x / 32u);
    const uint32_t total = kSet * kRows, share = total / warps; uint32_t x = 0;
    for (uint32_t k = 0; k < share; ++k) {
        const uint32_t n = k * warps + warp, i = (n * 0x9E3779B1u) & (total - 1u);
        x ^= read_row(base + static_cast<size_t>(piece[i / kRows]) * kPiece + static_cast<size_t>(i % kRows) * kRow, lane);
        if (other && k % 32u == 31u) {
            const uint32_t j = ((n / 32u) * 0x9E3779B1u) & (kOther * kRows - 1u);
            uint8_t* row = base + static_cast<size_t>(others[j / kRows]) * kPiece + static_cast<size_t>(j % kRows) * kRow;
            if (other == 1) x ^= read_row(row, lane); else write_row(row, lane, x);
        }
    }
    if (x == 0x9E3779B9u) sink[lane] = x;
}

// As prompts use memory: many short stretches. Reads all pieces in stretches of 512 bytes in random order.
__global__ void read_lines(uint8_t* base, const uint32_t* piece, const uint32_t*, int, uint32_t* sink) {
    const uint32_t lane = threadIdx.x & 31u, warp = blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u, warps = gridDim.x * (blockDim.x / 32u);
    const uint32_t total = kSet * (kPiece / 512u), share = total / warps; uint32_t x = 0;
    for (uint32_t k = 0; k < share; k += 4) {
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t i = ((k + j) * warps + warp) * 0x9E3779B1u & (total - 1u);
            const uint4 v = reinterpret_cast<const uint4*>(base + static_cast<size_t>(piece[i / (kPiece / 512u)]) * kPiece + static_cast<size_t>(i % (kPiece / 512u)) * 512u)[lane];
            x ^= v.x ^ v.y ^ v.z ^ v.w;
        }
    }
    if (x == 0x9E3779B9u) sink[lane] = x;
}

// Copies the first half of the pieces to the second half, in rows, spread.
__global__ void copy_half(uint8_t* base, const uint32_t* piece, const uint32_t*, int, uint32_t* sink) {
    const uint32_t lane = threadIdx.x & 31u, warp = blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u, warps = gridDim.x * (blockDim.x / 32u);
    const uint32_t total = kSet / 2u * kRows, share = total / warps;
    for (uint32_t k = 0; k < share; ++k) {
        const uint32_t i = ((k * warps + warp) * 0x9E3779B1u) & (total - 1u), p = i / kRows; const size_t in = static_cast<size_t>(i % kRows) * kRow;
        const uint4* from = reinterpret_cast<const uint4*>(base + static_cast<size_t>(piece[p]) * kPiece + in) + lane; uint4* to = reinterpret_cast<uint4*>(base + static_cast<size_t>(piece[p + kSet / 2u]) * kPiece + in) + lane;
#pragma unroll
        for (int u = 0; u < 4; ++u) to[32 * u] = from[32 * u];
    }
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

__global__ void write_markers(uint8_t* base, uint32_t chunks, unsigned long long magic) {
    for (uint32_t c = blockIdx.x * blockDim.x + threadIdx.x; c < chunks; c += gridDim.x * blockDim.x) {
        unsigned long long* p = reinterpret_cast<unsigned long long*>(base + static_cast<size_t>(c) * 65536u);
        p[0] = magic; p[1] = c;
    }
}

static double available_gib() {
    std::FILE* f = std::fopen("/proc/meminfo", "r"); char line[256]; double kib = 0;
    while (f && std::fgets(line, sizeof line, f)) if (std::sscanf(line, "MemAvailable: %lf", &kib) == 1) break;
    if (f) std::fclose(f);
    return kib / 1048576;
}

static std::vector<uint64_t> locate(uint8_t* base, uint32_t pieces) {  // of every 64 KiB
    const unsigned long long magic = 0x5eed000000000000ull | (std::chrono::system_clock::now().time_since_epoch().count() & 0xffffffffffffull);
    write_markers<<<48, 256>>>(base, pieces * 32, magic); CHECK(cudaDeviceSynchronize());
    void* other; CHECK(cudaMalloc(&other, 64u << 20)); CHECK(cudaMemset(other, 1, 64u << 20)); CHECK(cudaDeviceSynchronize()); CHECK(cudaFree(other));
    char command[128]; std::snprintf(command, sizeof command, "sudo -n ./find_markers %llx", magic); std::FILE* f = popen(command, "r");
    std::vector<uint64_t> chunk(size_t(pieces) * 32, 0); unsigned long long c, a; size_t found = 0;
    while (f && std::fscanf(f, "%llu %llx", &c, &a) == 2) if (c < chunk.size()) { found += chunk[c] == 0; chunk[c] = a; }
    if (f) pclose(f);
    std::printf("located %.3f%% of the memory\n", 100.0 * found / chunk.size());
    return chunk;
}

struct Way { std::string name; std::function<List()> pick; std::function<List()> others; int other; };
static uint8_t* d; static uint32_t *list, *list2, *sink; static int sms;

enum What { kRead, kLines, kCopy };
static void compare(const char* title, const std::vector<Way>& ways, int rounds, What what = kRead) {
    const size_t against = 0; void (*kernel)(uint8_t*, const uint32_t*, const uint32_t*, int, uint32_t*) = what == kRead ? read_set : what == kLines ? read_lines : copy_half;
    std::vector<std::vector<double>> g(ways.size()); cudaEvent_t from, to; CHECK(cudaEventCreate(&from)); CHECK(cudaEventCreate(&to));
    List o(ways.size()); std::iota(o.begin(), o.end(), 0u);
    for (int r = -2; r < rounds; ++r) { std::shuffle(o.begin(), o.end(), rng);
        for (uint32_t w : o) {
            const List v = ways[w].pick(); CHECK(cudaMemcpy(list, v.data(), kSet * 4, cudaMemcpyHostToDevice));
            if (ways[w].other) { const List u = ways[w].others(); CHECK(cudaMemcpy(list2, u.data(), kOther * 4, cudaMemcpyHostToDevice)); }
            CHECK(cudaEventRecord(from)); kernel<<<sms, 256>>>(d, list, list2, ways[w].other, sink); CHECK(cudaEventRecord(to)); CHECK(cudaEventSynchronize(to));
            float ms = 0; CHECK(cudaEventElapsedTime(&ms, from, to)); if (r >= 0) g[w].push_back(double(kSet) * kPiece / ms * 1e-6);
        } }
    std::printf("== %s (%d rounds; GB/s, median [10%% 90%%]; difference to `%s`, 95%%)\n", title, rounds, ways[against].name.c_str());
    for (size_t w = 0; w < ways.size(); ++w) {
        double m = 0, q = 0; for (int r = 0; r < rounds; ++r) { const double x = 100 * (g[w][r] / g[against][r] - 1); m += x; q += x * x; } m /= rounds;
        const double e = 1.96 * std::sqrt(std::max(0.0, q / rounds - m * m) / rounds); auto s = g[w]; std::sort(s.begin(), s.end());
        std::printf("  %-34s %6.1f [%.1f %.1f]  %+.2f%% +- %.2f\n", ways[w].name.c_str(), s[rounds / 2], s[rounds / 10], s[rounds * 9 / 10], m, e);
    }
}

static List sample(const List& from, uint32_t n) { List v; v.reserve(n); while (v.size() < n) { const uint32_t p = from[rng() % from.size()]; if (std::find(v.begin(), v.end(), p) == v.end()) v.push_back(p); } return v; }

static std::vector<float> pair_times(const List& pairs) {  // microseconds of every pair
    static uint32_t *on = nullptr, *next; static unsigned long long* began; static size_t room = 0; const uint32_t tests = pairs.size() / 2;
    if (room < tests) { room = tests; CHECK(cudaMalloc(&on, room * 8)); CHECK(cudaMalloc(&next, 4)); CHECK(cudaMalloc(&began, (room + 1) * 8)); }
    std::vector<unsigned long long> t(tests + 1); CHECK(cudaMemcpy(on, pairs.data(), pairs.size() * 4, cudaMemcpyHostToDevice)); CHECK(cudaMemset(next, 0, 4));
    read_pairs<<<sms, 128>>>(d, on, tests, next, began, sink); CHECK(cudaMemcpy(t.data(), began, (tests + 1) * 8, cudaMemcpyDeviceToHost));
    std::vector<float> us(tests); for (uint32_t i = 0; i < tests; ++i) us[i] = (t[i + 1] - t[i]) * 1e-3f;
    return us;
}

// Tells the halves by timing alone. First 256 pieces against each other, then every piece against 64 of either kind.
static void classify(uint32_t pieces, const std::vector<int>& truth) {
    const double t0 = seconds(); List all(pieces); std::iota(all.begin(), all.end(), 0u); List few = sample(all, 256); const uint32_t n = few.size();
    struct P { uint32_t a, b; float w; }; std::vector<P> seen; List o(n); std::iota(o.begin(), o.end(), 0u);
    for (int s = 0; s < 64; ++s) {
        std::shuffle(o.begin(), o.end(), rng); List pairs(n); for (uint32_t i = 0; i < n; ++i) pairs[i] = few[o[i]];
        const auto us = pair_times(pairs); auto sorted = us; std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end()); const float middle = sorted[sorted.size() / 2];
        for (uint32_t i = 0; i < us.size(); ++i) if (std::fabs(us[i] / middle - 1) < 0.25f) seen.push_back({o[2 * i], o[2 * i + 1], 1 - us[i] / middle});
    }
    float mean = 0; for (const P& p : seen) mean += p.w; mean /= seen.size(); for (P& p : seen) p.w -= mean;
    std::vector<double> x(n), f(n), best; double fit = -1e300;
    for (int start = 0; start < 8; ++start) { for (double& v : x) v = rng() & 1 ? 1 : -1;
        for (int it = 0; it < 60; ++it) { std::fill(f.begin(), f.end(), 0.0); for (const P& p : seen) { f[p.a] += p.w * x[p.b]; f[p.b] += p.w * x[p.a]; }
            double rms = 0; for (double v : f) rms += v * v; rms = std::sqrt(rms / n) + 1e-12; for (uint32_t i = 0; i < n; ++i) x[i] = std::tanh((it < 30 ? 1 : 2.5) * f[i] / rms); }
        double e = 0; for (const P& p : seen) e += p.w * x[p.a] * x[p.b]; if (e > fit) { fit = e; best = x; } }
    List ref[2]; for (uint32_t i = 0; i < n; ++i) if (std::fabs(best[i]) > 0.9) ref[best[i] > 0].push_back(few[i]);
    std::printf("== halves by timing: references %zu and %zu after %.2f s", ref[0].size(), ref[1].size(), seconds() - t0);
    for (int k : {0, 1}) { int up = 0, known = 0; for (uint32_t p : ref[k]) if (truth[p] >= 0) { up += truth[p]; ++known; } std::printf("; kind %d: %d of %d in the upper half", k, up, known); }
    std::printf("\n"); if (std::min(ref[0].size(), ref[1].size()) < 32) return;
    std::vector<double> score(pieces, 0.0); int up = 0, known = 0; for (uint32_t p : ref[1]) if (truth[p] >= 0) { up += truth[p]; ++known; } const bool one_is_upper = 2 * up > known;
    for (int s = 1; s <= 8; ++s) {
        const double t1 = seconds(); std::shuffle(all.begin(), all.end(), rng); List pairs(size_t(pieces) * 4); const int first = rng() & 1;
        for (uint32_t i = 0; i < pieces; ++i) for (int k = 0; k < 2; ++k) { const auto& r = ref[k ^ first]; pairs[4 * i + 2 * k] = all[i]; pairs[4 * i + 2 * k + 1] = r[i % r.size()]; }
        const auto us = pair_times(pairs); std::vector<float> diff(pieces);
        for (uint32_t i = 0; i < pieces; ++i) diff[i] = (first ? -1 : 1) * (us[2 * i] - us[2 * i + 1]) / (us[2 * i] + us[2 * i + 1]);
        for (uint32_t i = 0; i < pieces; ++i) score[all[i]] += std::max(-0.1f, std::min(0.1f, diff[i]));
        if (s == 1 || s == 2 || s == 4 || s == 8) { size_t right = 0, of = 0; for (uint32_t p = 0; p < pieces; ++p) if (truth[p] >= 0) { ++of; right += (score[p] > 0) == (truth[p] == (one_is_upper ? 1 : 0)); }
            std::printf("  %d sweeps: %.3f%% of %zu pieces right, last sweep %.2f s\n", s, 100.0 * right / of, of, seconds() - t1); }
    }
}

int main(int argc, char** argv) {
    if (argc != 3) return std::fprintf(stderr, "usage: halves_probe <GiB> <handle MiB>\n"), 2;
    const size_t bytes = std::strtoull(argv[1], nullptr, 10) << 30, handle = std::strtoull(argv[2], nullptr, 10) << 20; const uint32_t pieces = bytes / kPiece, handles = bytes / handle;
    CHECK(cudaSetDevice(0)); cudaDeviceProp prop{}; CHECK(cudaGetDeviceProperties(&prop, 0)); sms = prop.multiProcessorCount;
    CHECK(cudaMalloc(&list, kSet * 4)); CHECK(cudaMalloc(&list2, kOther * 4)); CHECK(cudaMalloc(&sink, 4096));
    CUdeviceptr va = 0, vb = 0; CHECK(cuMemAddressReserve(&va, bytes, 0, 0, 0)); CHECK(cuMemAddressReserve(&vb, bytes, 0, 0, 0));
    CUmemAllocationProp p{}; p.type = CU_MEM_ALLOCATION_TYPE_PINNED; p.location.type = CU_MEM_LOCATION_TYPE_DEVICE; CUmemAccessDesc a{}; a.location = p.location; a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    std::vector<CUmemGenericAllocationHandle> h(handles); const double before = available_gib(); double t = seconds();
    for (auto& x : h) CHECK(cuMemCreate(&x, handle, &p, 0)); const double made = seconds() - t; t = seconds();
    for (uint32_t i = 0; i < handles; ++i) CHECK(cuMemMap(va + i * handle, handle, 0, h[i], 0)); const double mapped = seconds() - t; t = seconds();
    CHECK(cuMemSetAccess(va, bytes, &a, 1)); const double access = seconds() - t; d = reinterpret_cast<uint8_t*>(va); CHECK(cudaMemset(d, 1, bytes)); CHECK(cudaDeviceSynchronize());
    std::printf("%u handles of %zu MiB: create %.2f s, map %.2f s, access %.2f s; %.2f GiB of memory gone for %.0f GiB\n", handles, handle >> 20, made, mapped, access, before - available_gib(), bytes / 1073741824.0);
    {   // the same handles at other addresses, in another order
        t = seconds(); List o(handles); std::iota(o.begin(), o.end(), 0u); std::shuffle(o.begin(), o.end(), rng); for (uint32_t i = 0; i < handles; ++i) CHECK(cuMemMap(vb + i * handle, handle, 0, h[o[i]], 0)); CHECK(cuMemSetAccess(vb, bytes, &a, 1)); const double again = seconds() - t; t = seconds();
        CHECK(cudaDeviceSynchronize()); CHECK(cuMemUnmap(vb, bytes)); std::printf("map them once more in another order %.2f s, unmap %.2f s\n", again, seconds() - t); }
    const auto chunk = locate(d, pieces); std::vector<int> truth(pieces, -1); List whole[2], small[2]; uint32_t both = 0;
    for (uint32_t i = 0; i < pieces; ++i) { int up = 0, found = 0; bool one = chunk[i * 32ull] % kPiece == 0; for (int k = 0; k < 32; ++k) { const uint64_t at = chunk[i * 32ull + k]; found += at != 0; up += at >= kBorder; one = one && at == chunk[i * 32ull] + k * 65536ull; }
        if (found != 32) continue; if (up != 0 && up != 32) { ++both; continue; } truth[i] = up == 32; (one ? whole : small)[truth[i]].push_back(i); }
    for (uint32_t i : {1000u, 10000u, 20000u, 30000u}) { std::printf("  chunks of piece %u at %llx:", i, (unsigned long long)chunk[i * 32ull]); for (int k = 0; k < 32; ++k) std::printf(" %lld", ((long long)chunk[i * 32ull + k] - (long long)chunk[i * 32ull]) / 65536); std::printf("\n"); }
    std::printf("GiB: whole pieces lower %.1f upper %.1f; small ones lower %.1f upper %.1f; from both halves %.1f\n", whole[0].size() / 512.0, whole[1].size() / 512.0, small[0].size() / 512.0, small[1].size() / 512.0, both / 512.0);
    for (size_t unit : {size_t(1), handle / kPiece, size_t(8), size_t(16), size_t(32), size_t(256)}) { uint32_t pure = 0, of = 0; for (uint32_t i = 0; i + unit <= pieces; i += unit) { int lo = 0, up = 0; for (size_t k = 0; k < unit; ++k) { lo += truth[i + k] == 0; up += truth[i + k] == 1; } ++of; pure += lo == int(unit) || up == int(unit); } std::printf("  stretches of %zu MiB in one half: %.1f%%\n", unit * 2, 100.0 * pure / of); }
    std::string line; for (uint32_t w = 0; w + 256 <= pieces; w += 256) { int up = 0; for (uint32_t i = w; i < w + 256; ++i) up += truth[i] == 1; line += up == 0 ? 'L' : up == 256 ? 'U' : char('0' + up * 10 / 257); } std::printf("  by 512 MiB in the order of allocation: %s\n", line.c_str());
    if (std::min(whole[0].size(), whole[1].size()) < 2048) return std::printf("too little whole memory of one half\n"), 0;
    const auto mix = [&](double upper) { return [&, upper] { const uint32_t n = std::lround(kSet * upper); List v = n ? sample(whole[1], n) : List(), w = n < kSet ? sample(whole[0], kSet - n) : List(); v.insert(v.end(), w.begin(), w.end()); std::shuffle(v.begin(), v.end(), rng); return v; }; };
    std::vector<Way> ways; for (double u : {0.0, 0.0625, 0.125, 0.25, 0.5, 0.75, 0.875, 0.9375, 1.0}) { char name[64]; std::snprintf(name, sizeof name, "%.1f%% in the upper half", 100 * u); ways.push_back({name, mix(u), nullptr, 0}); }
    for (int k : {0, 1}) if (small[k].size() > 512) ways.push_back({k ? "small pieces, upper half" : "small pieces, lower half", [&, k] { return sample(small[k], kSet); }, nullptr, 0});
    compare("reads alone", ways, 300);
    ways.clear(); for (int k : {0, 1}) for (int other : {0, 1, 2}) for (int half : {0, 1}) { if (!other && half) continue;
        ways.push_back({std::string("read ") + (k ? "upper" : "lower") + (other ? other == 1 ? ", 3% other reads in " : ", 3% writes in " : ", nothing else") + (other ? half ? "upper" : "lower" : ""), mix(k), [&, half] { return sample(whole[half], kOther); }, other}); }
    compare("with other traffic", ways, 300);
    ways.clear(); for (double u : {0.5, 0.0, 1.0}) { char name[64]; std::snprintf(name, sizeof name, "%.0f%% in the upper half", 100 * u); ways.push_back({name, mix(u), nullptr, 0}); }
    compare("stretches of 512 bytes in random order", ways, 300, kLines);
    const auto copy = [&](double from, double to) { return [&, from, to] { List v = mix(from)(); if (from != to) { const List w = mix(to)(); std::copy(w.begin(), w.begin() + kSet / 2, v.begin() + kSet / 2); } return v; }; };
    ways = {{"both halves to both halves", copy(0.5, 0.5), nullptr, 0}, {"lower to lower", copy(0, 0), nullptr, 0}, {"upper to upper", copy(1, 1), nullptr, 0}, {"lower to upper", copy(0, 1), nullptr, 0}, {"upper to lower", copy(1, 0), nullptr, 0}};
    compare("copies", ways, 300, kCopy);
    classify(pieces, truth);
}
