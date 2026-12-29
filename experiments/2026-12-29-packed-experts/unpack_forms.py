#!/usr/bin/env python3
"""unpack_forms.py ONE   Which kernel unpacks an expert fastest? ONE: one_packed.py's file. Every form is compared with the plain tiles, timed on whole experts and on 4 pieces a launch, from GPU memory and from pinned memory."""
import ctypes, struct, sys
import numpy as np, torch
raw = open(sys.argv[1], "rb").read(); count = struct.unpack_from("<I", raw)[0]; tables = np.frombuffer(raw, np.uint16, 16384, 4).copy(); at = 4 + 32768; packed, plain = [], []
for _ in range(count):
    n, m = struct.unpack_from("<II", raw, at); at += 8; packed.append(np.frombuffer(raw, np.uint8, n, at)); at += n; plain.append(np.frombuffer(raw, np.uint8, m, at)); at += m
def one_zero(t): t = np.where((t & 15) == 8, t & 0xF0, t); return np.where((t & 0xF0) == 0x80, t & 15, t).astype(np.uint8)
want = torch.from_numpy(one_zero(np.concatenate(plain))).cuda(); offsets = np.cumsum([0] + [len(p) for p in plain])
HEAD = r"""
#define BITS 12
#define MASK ((1u << BITS) - 1)
#define GROUP 32
#define BATCH 18
struct Batch { const unsigned *in[BATCH]; uint4 *out[BATCH]; unsigned chunks[BATCH]; const unsigned *tables; };
#define PARTS \
    const unsigned which = blockIdx.x / BLOCKS, chunks = batch.chunks[which], first = blockIdx.x % BLOCKS * blockDim.x; \
    if (first >= chunks) return; \
    const unsigned *piece = batch.in[which], *firsts = piece + 1, shortest = piece[0]; uint4 *out = batch.out[which]; \
    const unsigned short *names = (const unsigned short *)(firsts + (chunks + GROUP - 1) / GROUP); \
    const unsigned char *longer = (const unsigned char *)(names + chunks); const unsigned *codes = (const unsigned *)longer + (chunks + 3) / 4;
#define WHERE \
    unsigned head = names[c], group = c / GROUP * GROUP, at = firsts[c / GROUP] + (c - group) * shortest; \
    for (unsigned i = group; i < c; i += 4) { unsigned four = *(const unsigned *)(longer + i); if (c - i < 4) four &= (1u << 8 * (c - i)) - 1; \
        four = (four & 0xFF00FF) + (four >> 8 & 0xFF00FF); at += (four & 0xFFFF) + (four >> 16); }
#define TABLE \
    __shared__ unsigned table[(4 << BITS) / 2]; for (unsigned i = threadIdx.x; i < (4 << BITS) / 2; i += blockDim.x) table[i] = batch.tables[i]; __syncthreads(); \
    const unsigned short *entries = (const unsigned short *)table;
"""
WORDS = """for (unsigned k = 0; k < 4; k++) { unsigned bytes = 0; for (unsigned half = 0; half < 2; half++) {
    unsigned w = __funnelshift_r(low, high, at), e = t[w & MASK], n = e >> 8, f = t[(w >> n) & MASK]; bytes |= ((e & 255) | (f & 255) << 8) << 16 * half; at += n + (f >> 8);
    if (at >= 32) { at -= 32; word++; low = high; high = codes[word + 1]; } } four[k] = bytes; }"""
LOOP = "for (unsigned c = first + threadIdx.x; c < chunks; c += BLOCKS * blockDim.x) { WHERE "
START = "unsigned word = at >> 5, low = codes[word], high = codes[word + 1]; at &= 31; "
EIGHT = "for (unsigned b = 0; b < 8; b++) { const unsigned short *t = entries + (((head >> 2 * b) & 3) << BITS); unsigned four[4]; "
OUT = " out[c * 8 + b] = make_uint4(four[0], four[1], four[2], four[3]); } }"
FORMS = {
"now": "TABLE " + LOOP + START + EIGHT + WORDS + OUT,
"writes of 32 bytes": "TABLE " + LOOP + START + "uint4 held; " + EIGHT + WORDS + " uint4 v = make_uint4(four[0], four[1], four[2], four[3]); if (b & 1) { out[c * 8 + b - 1] = held; out[c * 8 + b] = v; } else held = v; } }",
"writes at the end": "TABLE " + LOOP + START + "uint4 held[8]; " + EIGHT + WORDS + " held[b] = make_uint4(four[0], four[1], four[2], four[3]); } for (unsigned b = 0; b < 8; b++) out[c * 8 + b] = held[b]; }",
"reads of 16 bytes": "TABLE " + LOOP + "const uint4 *lines = (const uint4 *)((unsigned long long)(codes + (at >> 5)) & ~15ull); unsigned skip = (unsigned)((unsigned long long)(codes + (at >> 5)) & 15) / 4, have = 4 - skip; uint4 line = *lines++; at &= 31; "
  "auto next = [&]() { if (!have) { line = *lines++; have = 4; } have--; unsigned r = have == 3 ? line.x : have == 2 ? line.y : have == 1 ? line.z : line.w; return r; }; unsigned low = next(), high = next(); " + EIGHT + WORDS.replace("word++; low = high; high = codes[word + 1];", "low = high; high = next();") + OUT,
"reads first": "TABLE __shared__ uint4 near[THREADS * 10]; " + LOOP + "const uint4 *lines = (const uint4 *)((unsigned long long)(codes + (at >> 5)) & ~15ull); unsigned from = (unsigned)((unsigned long long)(codes + (at >> 5)) & 15) / 4; uint4 *mine = near + threadIdx.x * 10; for (unsigned i = 0; i < 10; i++) mine[i] = lines[i]; const unsigned *local = (const unsigned *)mine; unsigned word = from, low = local[word], high = local[word + 1]; at &= 31; " + EIGHT + WORDS.replace("codes[", "local[") + OUT,
"tables not in shared": "const unsigned short *entries = (const unsigned short *)batch.tables; " + LOOP + START + EIGHT + WORDS + OUT,
"only reads": "TABLE unsigned sum = 0; " + LOOP + "for (unsigned i = 0; i < 29; i++) sum += codes[(at >> 5) + i]; sum += head; } if (sum == 12345) out[0].x = sum;",
"only writes": "for (unsigned c = first + threadIdx.x; c < chunks; c += BLOCKS * blockDim.x) for (unsigned b = 0; b < 8; b++) out[c * 8 + b] = make_uint4(c, b, shortest, 0);",
}
rtc = ctypes.CDLL("libnvrtc.so.13"); cuda = ctypes.CDLL("libcuda.so.1"); torch.zeros(1, device="cuda")
def compiled(body, blocks, threads):
    source = HEAD + '\nextern "C" __global__ void f(Batch batch) { PARTS ' + body + " }"; program, size = ctypes.c_void_p(), ctypes.c_size_t(); options = [f"-DBLOCKS={blocks}".encode(), f"-DTHREADS={threads}".encode(), b"--std=c++17", b"--gpu-architecture=sm_121"]
    rtc.nvrtcCreateProgram(ctypes.byref(program), source.encode(), b"f.cu", 0, None, None); code = rtc.nvrtcCompileProgram(program, len(options), (ctypes.c_char_p * len(options))(*options))
    if code: rtc.nvrtcGetProgramLogSize(program, ctypes.byref(size)); log = ctypes.create_string_buffer(size.value); rtc.nvrtcGetProgramLog(program, log); return log.value.decode()[:600]
    rtc.nvrtcGetCUBINSize(program, ctypes.byref(size)); image = ctypes.create_string_buffer(size.value); rtc.nvrtcGetCUBIN(program, image); mod, function = ctypes.c_void_p(), ctypes.c_void_p()
    code = cuda.cuModuleLoadData(ctypes.byref(mod), image) or cuda.cuModuleGetFunction(ctypes.byref(function), mod, b"f"); return function if code == 0 else f"error {code}"
class Batch(ctypes.Structure): _fields_ = [("in_", ctypes.c_uint64 * 18), ("out", ctypes.c_uint64 * 18), ("chunks", ctypes.c_uint * 18), ("tables", ctypes.c_uint64)]
table = torch.from_numpy(tables.view(np.uint8)).cuda(); out = torch.zeros(len(want), dtype=torch.uint8, device="cuda"); M = 1 << 20
place = {"GPU": torch.zeros(19 * M, dtype=torch.uint8, device="cuda"), "pinned": torch.zeros(19 * M, dtype=torch.uint8).pin_memory()}
for held in place.values():
    for i, p in enumerate(packed): held[i * M : i * M + len(p)].copy_(torch.from_numpy(p.copy()))
def launch(function, blocks, threads, held, some):
    a = Batch(); a.tables = table.data_ptr()
    for j, i in enumerate(some): a.in_[j] = held.data_ptr() + i * M; a.out[j] = out.data_ptr() + int(offsets[i]); a.chunks[j] = len(plain[i]) // 128
    code = cuda.cuLaunchKernel(function, blocks * len(some), 1, 1, threads, 1, 1, 0, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), (ctypes.c_void_p * 1)(ctypes.addressof(a)), None); assert code == 0, code
def train(call):
    call(); torch.cuda.synchronize(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); v = []
    for _ in range(5): a.record(); [call() for _ in range(40)]; b.record(); b.synchronize(); v.append(a.elapsed_time(b) / 40)
    return sorted(v)[2]
gpu = want.clone(); print(f"copy GPU to GPU {train(lambda: out.copy_(gpu)):.3f} ms, packed pinned to GPU {train(lambda: place['GPU'].copy_(place['pinned'], non_blocking=True)) * sum(map(len, packed)) / (19 * M):.3f} ms", flush=True)
for name, body in FORMS.items():
    for blocks, threads in ((16, 256), (32, 256), (8, 512), (16, 512), (4, 1024), (8, 1024), (2, 1024)):
        if threads > 512 and name == "reads first": continue
        f = compiled(body, blocks, threads)
        if isinstance(f, str): print(name, blocks, threads, f, flush=True); break
        line = f"{name:22} {blocks:3} x {threads:4} a piece:"; good = True
        for where, held in place.items():
            if not name.startswith("only"): out.zero_(); launch(f, blocks, threads, held, range(18)); torch.cuda.synchronize(); good = good and torch.equal(out, want)
            whole = train(lambda: launch(f, blocks, threads, held, range(18))); parts = train(lambda: [launch(f, blocks, threads, held, range(i, min(18, i + 4))) for i in range(0, 18, 4)]); line += f"  {where}: whole {whole:.3f}, by 4 pieces {parts:.3f} ms"
        print(line + ("" if good else "  WRONG"), flush=True)
