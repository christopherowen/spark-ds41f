#!/usr/bin/env python3
"""unpack.py FOLDER LAYER:EXPERT...   How fast does the GPU unpack an expert's 4-bit codes? In the image; FOLDER as take_experts.py writes it.

The form: each block of 32 codes names one of 4 tables, each table is a prefix code for pairs of codes, at most L bits long, and every 256 codes have a start
position. -0 is written as 0. Packs the codes of the experts' three matrices, unpacks them with a kernel, compares, and times it against the plain copy
of the 4-bit codes that the reader does today, from pinned host memory and in pieces as there."""
import ctypes, importlib.util, os, sys, time
import numpy as np, torch

FOLDER, EXPERTS = sys.argv[1], sys.argv[2:]; sys.argv = [sys.argv[0], FOLDER, "/dev/null"]
here = os.path.dirname(os.path.abspath(__file__))
def module(name):
    spec = importlib.util.spec_from_file_location(name, f"{here}/{name}.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
forms = module("block_forms"); base = forms.base; TABLES = 4

SOURCE = r"""
extern "C" __global__ void unpack(const unsigned *in, const unsigned *heads, const unsigned *firsts, const unsigned *tables, uint4 *out, unsigned chunks) {
    __shared__ unsigned table[(4 << L) / 2];
    for (unsigned i = threadIdx.x; i < (4 << L) / 2; i += blockDim.x) table[i] = tables[i];
    __syncthreads();
    const unsigned short *entry = (const unsigned short *)table;
    for (unsigned c = blockIdx.x * blockDim.x + threadIdx.x; c < chunks; c += gridDim.x * blockDim.x) {
        unsigned head = heads[c], at = firsts[c >> 6] + (head >> 16), word = at >> 5, low = in[word], high = in[word + 1]; at &= 31;
        for (unsigned b = 0; b < 8; b++) {
            const unsigned short *t = entry + (((head >> 2 * b) & 3) << L); unsigned four[4];
            for (unsigned k = 0; k < 4; k++) {
                unsigned bytes = 0;
                for (unsigned half = 0; half < 2; half++) {
                    unsigned w = __funnelshift_r(low, high, at), e = t[w & ((1 << L) - 1)], n = e >> 8, f = t[(w >> n) & ((1 << L) - 1)];
                    bytes |= ((e & 255) | (f & 255) << 8) << 16 * half; at += n + (f >> 8);
                    if (at >= 32) { at -= 32; word++; low = high; high = in[word + 1]; }
                }
                four[k] = bytes;
            }
            out[c * 8 + b] = make_uint4(four[0], four[1], four[2], four[3]);
        }
    }
}
"""


def compiled(limit):
    rtc = ctypes.CDLL("libnvrtc.so.13"); program = ctypes.c_void_p(); options = [f"-DL={limit}".encode(), b"--gpu-architecture=sm_121"]
    rtc.nvrtcCreateProgram(ctypes.byref(program), SOURCE.encode(), b"unpack.cu", 0, None, None); code = rtc.nvrtcCompileProgram(program, len(options), (ctypes.c_char_p * len(options))(*options))
    size = ctypes.c_size_t()
    if code: rtc.nvrtcGetProgramLogSize(program, ctypes.byref(size)); log = ctypes.create_string_buffer(size.value); rtc.nvrtcGetProgramLog(program, log); raise SystemExit(log.value.decode())
    rtc.nvrtcGetCUBINSize(program, ctypes.byref(size)); image = ctypes.create_string_buffer(size.value); rtc.nvrtcGetCUBIN(program, image)
    cuda = ctypes.CDLL("libcuda.so.1"); mod, function = ctypes.c_void_p(), ctypes.c_void_p()
    code = cuda.cuModuleLoadData(ctypes.byref(mod), image) or cuda.cuModuleGetFunction(ctypes.byref(function), mod, b"unpack"); assert code == 0, f"error {code}, {size.value} bytes"
    return cuda, function


def pack(names_of, limit):
    """Packed words, heads, first positions, tables, and the plain bytes."""
    pairs, names, tables = [], [], []; words = heads = firsts = None; at = 0; sizes = []
    for i, name in enumerate(names_of):
        codes, _ = base.load(name); codes[codes == 8] = 0; b = codes.reshape(-1, 32); hist = np.bincount((np.arange(len(b))[:, None] * 16 + b).ravel(), minlength=len(b) * 16).reshape(-1, 1, 16)
        pairs.append((b[:, ::2] | b[:, 1::2] << 4).astype(np.uint8)); names.append(base.fit(hist, TABLES)[1])
    pairs, names = np.concatenate(pairs), np.concatenate(names)  # one set of tables for the expert
    entries, codes, lens = np.zeros((TABLES, 1 << limit), np.uint16), np.zeros((TABLES, 256), np.uint32), np.zeros((TABLES, 256), np.int64)
    for t in range(TABLES):
        lens[t] = forms.lengths(np.bincount(pairs[names == t].ravel(), minlength=256) + 1, limit); c = 0
        for l in range(1, limit + 1):
            for s in np.flatnonzero(lens[t] == l):
                r = int(format(c >> (limit - l), f"0{l}b")[::-1], 2); codes[t, s] = r; entries[t, r :: 1 << l] = s | l << 8; c += 1 << (limit - l)
    long, code = lens[names[:, None], pairs].ravel(), codes[names[:, None], pairs].ravel().astype(np.uint64)
    ends = np.cumsum(long); starts = ends - long; chunk = starts[::128]; first = chunk[::64]; head = ((chunk - np.repeat(first, 64)[: len(chunk)]) << 16).astype(np.uint32)
    assert (chunk - np.repeat(first, 64)[: len(chunk)]).max() < 65536
    for b in range(8): head |= (names[b::8].astype(np.uint32) << 2 * b)
    wide = code << (starts & 31).astype(np.uint64); words = np.zeros(int(ends[-1] >> 5) + 4, np.uint32)
    np.bitwise_or.at(words, starts >> 5, (wide & 0xFFFFFFFF).astype(np.uint32)); np.bitwise_or.at(words, (starts >> 5) + 1, (wide >> np.uint64(32)).astype(np.uint32))
    return words, head, first.astype(np.uint32), entries, pairs.reshape(-1)


def train(call, wanted=0.03):
    """Milliseconds a call on the GPU, from a train of about 30 ms."""
    call(); torch.cuda.synchronize(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); a.record(); [call() for _ in range(8)]; b.record(); b.synchronize(); n = max(8, int(wanted * 8e3 / max(a.elapsed_time(b), .01)))
    best = []
    for _ in range(5): a.record(); [call() for _ in range(n)]; b.record(); b.synchronize(); best.append(a.elapsed_time(b) / n)
    return np.median(best)


torch.zeros(1, device="cuda"); device = lambda x: torch.from_numpy(x.view(np.uint8).reshape(-1).copy()).cuda(); pinned = lambda x: torch.from_numpy(x.view(np.uint8).reshape(-1).copy()).pin_memory()
for limit in (12, 11, 10, 9):
    cuda, function = compiled(limit)
    for which in EXPERTS:
        layer, expert = which.split(":"); words, head, first, entries, plain = pack([f"layers.{layer}.ffn.experts.{expert}.{m}" for m in ("w1", "w3", "w2")], limit)
        size = words.nbytes + head.nbytes + first.nbytes + entries.nbytes; print(f"{limit} bits, expert {which}: {size:,} of {plain.nbytes:,} bytes, {100 * (1 - size / plain.nbytes):.2f}% smaller", flush=True)
        out = torch.zeros(plain.nbytes, dtype=torch.uint8, device="cuda"); want = torch.from_numpy(plain).cuda()
        for where, put in (("GPU memory", device), ("pinned memory", pinned)):
            args = [put(x) for x in (words, head, first)] + [device(entries)]

            def launch(blocks, threads, begin=0, chunks=len(head)):
                values = [ctypes.c_uint64(args[0].data_ptr()), ctypes.c_uint64(args[1].data_ptr() + 4 * begin), ctypes.c_uint64(args[2].data_ptr() + begin // 64 * 4), ctypes.c_uint64(args[3].data_ptr()), ctypes.c_uint64(out.data_ptr() + 128 * begin), ctypes.c_uint(chunks)]
                pointers = (ctypes.c_void_p * 6)(*(ctypes.addressof(v) for v in values)); assert cuda.cuLaunchKernel(function, blocks, 1, 1, threads, 1, 1, 0, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), pointers, None) == 0

            out.zero_(); launch(96, 512); torch.cuda.synchronize(); assert torch.equal(out, want), "wrong"
            whole = {(b, t): train(lambda: launch(b, t)) for b, t in ((48, 512), (48, 1024), (96, 512), (192, 256), (96, 1024))}; (b, t), ms = min(whole.items(), key=lambda x: x[1])
            piece = 8192 + 512; n = len(head) // piece  # as much as 1 MiB of packed bytes
            pieces = train(lambda: [launch(48, 256, i * piece, piece) for i in range(n)]) * len(head) / (n * piece)
            source = put(plain); copy = train(lambda: out.copy_(source, non_blocking=True))
            print(f"  from {where}: whole expert {ms:.3f} ms ({b} blocks of {t}), in pieces of 1 MiB {pieces:.3f} ms; plain copy {copy:.3f} ms", flush=True)
