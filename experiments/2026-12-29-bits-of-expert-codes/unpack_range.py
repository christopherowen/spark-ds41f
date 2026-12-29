#!/usr/bin/env python3
"""unpack_range.py FOLDER LAYER:EXPERT...   How fast does the GPU unpack experts from the arithmetic code of range_forms.py? In the image.

Packs the codes of the experts' three matrices (-0 written as 0), unpacks them with a kernel, compares, and times it: from GPU memory, which is the time it
takes from other kernels, and from pinned host memory after a copy, which is the way of a read. Beside it the plain copy of the 4-bit codes."""
import ctypes, importlib.util, os, sys
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
def module(name):
    spec = importlib.util.spec_from_file_location(name, f"{here}/{name}.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
forms = module("range_forms"); base = forms.base; TABLES = 4

SOURCE = r"""
extern "C" __global__ void unpack(const unsigned short *in, const unsigned *states, const unsigned short *heads, const unsigned *firsts, const unsigned *names,
                                  const unsigned *tables, uint4 *out, unsigned chunks) {
    __shared__ unsigned table[4 << P];
    for (unsigned i = threadIdx.x; i < (4 << P); i += blockDim.x) table[i] = tables[i];
    __syncthreads();
    for (unsigned c = blockIdx.x * blockDim.x + threadIdx.x; c < chunks; c += gridDim.x * blockDim.x) {
        const unsigned short *next = in + firsts[c >> 6] + heads[c]; unsigned x = states[c];
        for (unsigned g = 0; g < N / 512; g++) {
            unsigned name = names[c * (N / 512) + g];
            for (unsigned b = 0; b < 16; b++) {
                const unsigned *t = table + (((name >> 2 * b) & 3) << P); unsigned four[4];
                for (unsigned k = 0; k < 4; k++) {
                    unsigned eight = 0;
                    for (unsigned j = 0; j < 32; j += 4) {
                        unsigned e = t[x & ((1 << P) - 1)]; eight |= (e & 15) << j; x = ((e >> 4) & 4095) * (x >> P) + (e >> 16);
                        if (x < 65536) x = x << 16 | *next++;
                    }
                    four[k] = eight;
                }
                out[(c * (N / 512) + g) * 16 + b] = make_uint4(four[0], four[1], four[2], four[3]);
            }
        }
    }
}
"""


def pack(names_of, bits, n):
    codes = np.concatenate([base.load(name)[0].ravel() for name in names_of]).astype(np.int64); codes[codes == 8] = 0; b = codes.reshape(-1, 32)
    counts = np.bincount((np.arange(len(b))[:, None] * 16 + b).ravel(), minlength=len(b) * 16).reshape(-1, 16); names = base.fit(counts[:, None, :], TABLES)[1]
    freq = np.stack([forms.frequencies(counts[names == t].sum(0), bits) for t in range(TABLES)]); states, words, used = forms.encode(codes.reshape(-1, n), names.reshape(-1, n // 32), freq, bits, n)
    order = np.arange(words.shape[1])[None, :] < used[:, None]; back = np.take_along_axis(words, np.maximum(used[:, None] - 1 - np.arange(words.shape[1])[None, :], 0), 1)
    stream = np.concatenate([back[order], np.zeros(2, np.uint16)]); starts = np.cumsum(used) - used; firsts = starts[::64]; heads = starts - np.repeat(firsts, 64)[: len(starts)]; assert heads.max() < 65536
    names16 = names.reshape(-1, 16).astype(np.uint32); packed = np.zeros(len(names16), np.uint32)
    for i in range(16): packed |= names16[:, i] << 2 * i
    table = np.zeros((TABLES, 1 << bits), np.uint32)
    for t in range(TABLES):
        s = np.repeat(np.arange(16), freq[t]); low = np.arange(1 << bits); table[t] = s | freq[t][s] << 4 | (low - (np.cumsum(freq[t]) - freq[t])[s]) << 16
    plain = (codes[::2] | codes[1::2] << 4).astype(np.uint8)
    return [stream, states, heads.astype(np.uint16), firsts.astype(np.uint32), packed, table], plain


def compiled(torch, bits, n):
    rtc = ctypes.CDLL("libnvrtc.so.13"); program = ctypes.c_void_p(); options = [f"-DP={bits}".encode(), f"-DN={n}".encode(), b"--gpu-architecture=sm_121"]
    rtc.nvrtcCreateProgram(ctypes.byref(program), SOURCE.encode(), b"unpack.cu", 0, None, None); code = rtc.nvrtcCompileProgram(program, len(options), (ctypes.c_char_p * len(options))(*options)); size = ctypes.c_size_t()
    if code: rtc.nvrtcGetProgramLogSize(program, ctypes.byref(size)); log = ctypes.create_string_buffer(size.value); rtc.nvrtcGetProgramLog(program, log); raise SystemExit(log.value.decode())
    rtc.nvrtcGetCUBINSize(program, ctypes.byref(size)); image = ctypes.create_string_buffer(size.value); rtc.nvrtcGetCUBIN(program, image)
    cuda = ctypes.CDLL("libcuda.so.1"); mod, function = ctypes.c_void_p(), ctypes.c_void_p()
    code = cuda.cuModuleLoadData(ctypes.byref(mod), image) or cuda.cuModuleGetFunction(ctypes.byref(function), mod, b"unpack"); assert code == 0, f"error {code}"
    return cuda, function


def main():
    import torch
    torch.zeros(1, device="cuda"); device = lambda x: torch.from_numpy(x.view(np.uint8).reshape(-1).copy()).cuda()

    def train(call, wanted=0.03):
        call(); torch.cuda.synchronize(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); a.record(); [call() for _ in range(8)]; b.record(); b.synchronize(); n = max(8, int(wanted * 8e3 / max(a.elapsed_time(b), .01)))
        best = []
        for _ in range(5): a.record(); [call() for _ in range(n)]; b.record(); b.synchronize(); best.append(a.elapsed_time(b) / n)
        return float(np.median(best))

    for bits, n in ((10, 1024), (8, 1024), (9, 1024), (10, 512), (10, 2048), (9, 2048), (10, 4096)):
        cuda, function = compiled(torch, bits, n)
        for which in sys.argv[2:]:
            layer, expert = which.split(":"); parts, plain = pack([f"layers.{layer}.ffn.experts.{expert}.{m}" for m in ("w1", "w3", "w2")], bits, n); size = sum(p.nbytes for p in parts); chunks = len(parts[1])
            args = [device(p) for p in parts]; out = torch.zeros(plain.nbytes, dtype=torch.uint8, device="cuda"); want = torch.from_numpy(plain).cuda()

            def launch(blocks, threads, begin=0, count=chunks):
                at = [args[0].data_ptr(), args[1].data_ptr() + 4 * begin, args[2].data_ptr() + 2 * begin, args[3].data_ptr() + begin // 64 * 4, args[4].data_ptr() + n // 512 * 4 * begin, args[5].data_ptr(), out.data_ptr() + n // 2 * begin]
                values = [ctypes.c_uint64(v) for v in at] + [ctypes.c_uint(count)]; pointers = (ctypes.c_void_p * 8)(*(ctypes.addressof(v) for v in values))
                assert cuda.cuLaunchKernel(function, blocks, 1, 1, threads, 1, 1, 0, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), pointers, None) == 0

            out.zero_(); launch(96, 512); torch.cuda.synchronize(); assert torch.equal(out, want), "wrong"
            shapes = [(b, t) for b in (48, 96, 192) for t in (128, 256, 512, 1024) if b * t <= 2 * chunks]; whole = {s: train(lambda: launch(*s)) for s in shapes}; s, ms = min(whole.items(), key=lambda v: v[1])
            print(f"steps of 1/{1 << bits}, chunks of {n}, expert {which}: {size:,} of {plain.nbytes:,} bytes, {100 * (1 - size / plain.nbytes):.2f}% smaller; whole expert {ms:.3f} ms ({s[0]} blocks of {s[1]})", end="")
            for mib in (4, 1):  # as much as so many MiB unpacked
                piece = (mib << 20) // (n // 2) // 64 * 64; k = chunks // piece; small = {b: train(lambda: [launch(b, -(-piece // b), i * piece, piece) for i in range(k)]) / k for b in (24, 48, 96)}
                b, t = min(small.items(), key=lambda v: v[1]); print(f", {mib} MiB in {t * 1e3:.1f} us ({b} blocks)", end="")
            source = torch.from_numpy(parts[0].view(np.uint8).copy()).pin_memory(); both = train(lambda: (args[0].copy_(source, non_blocking=True), launch(*s))); full = torch.from_numpy(plain).pin_memory()
            print(f"; copy from pinned memory and unpack {both:.3f} ms, plain copy {train(lambda: out.copy_(full, non_blocking=True)):.3f} ms", flush=True)


if __name__ == "__main__": main()
