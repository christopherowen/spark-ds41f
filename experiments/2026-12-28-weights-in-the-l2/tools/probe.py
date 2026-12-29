"""The library of l2_probe.cu for Python. L2_PROBE names the built file."""
import ctypes, os

import torch
from cuda.bindings import driver as cu

NONE, FIRST, NORMAL, LAST, UNCHANGED = range(5)
NAMES = ("no hint", "evict_first", "evict_normal", "evict_last", "evict_unchanged")
MB = 1_000_000
library = ctypes.CDLL(os.environ.get("L2_PROBE", "/w/libl2probe.so"))
u64, integer, u32, pointer = ctypes.c_uint64, ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p
library.l2_read.argtypes = library.l2_copy.argtypes = library.l2_write.argtypes = [u64, u64, integer, pointer]
library.l2_prefetch.argtypes = [u64, u64, integer, integer, pointer]
library.l2_prefetch_even.argtypes = library.l2_fill.argtypes = [u64, u64, integer, integer, integer, integer, pointer]
library.l2_spin.argtypes, library.l2_timer.argtypes = [integer, pointer], [pointer, integer, pointer]
library.l2_walk.argtypes = [u64, u64, integer, integer, u32, pointer]
library.l2_sample.argtypes = [u64, u64, integer, u32, pointer, u32, pointer, pointer]
LIMIT = [0]  # cycles below which a load came from the L2; set by calibrate()


def stream():
    return torch.cuda.current_stream().cuda_stream


def ok(code):
    if code:
        raise RuntimeError(f"CUDA error {code}")


def span(t, bytes=None, start=0):
    size = t.numel() * t.element_size()
    return t.data_ptr() + start, min(size - start, size if bytes is None else int(bytes))


def read(t, kind=NONE, bytes=None, start=0): ok(library.l2_read(*span(t, bytes, start), kind, stream()))
def copy(t, kind=FIRST, bytes=None, start=0): ok(library.l2_copy(*span(t, bytes, start), kind, stream()))
def write(t, kind=NONE, bytes=None, start=0): ok(library.l2_write(*span(t, bytes, start), kind, stream()))
def prefetch(t, kind=LAST, bytes=None, start=0, delay_ns=200): ok(library.l2_prefetch(*span(t, bytes, start), kind, delay_ns, stream()))



def even(t, kind=LAST, bytes=None, start=0, blocks=4, chunk=65536, cycles=2200):
    ok(library.l2_prefetch_even(*span(t, bytes, start), kind, blocks, chunk, cycles, stream()))


def fill(t, kind=LAST, bytes=None, start=0, blocks=4, chunk=16384, depth=4):
    ok(library.l2_fill(*span(t, bytes, start), kind, blocks, chunk, depth, stream()))


def spin(cycles): ok(library.l2_spin(cycles, stream()))
def walk(t, blocks=16, loads=100): ok(library.l2_walk(*span(t), blocks, loads, next(seeds), stream()))


seeds = iter(range(1, 1 << 31))


def cycles(t, samples=960, bytes=None, start=0):
    out = torch.empty(samples, dtype=torch.int32, device="cuda")
    ok(library.l2_sample(*span(t, bytes, start), samples, next(seeds), out.data_ptr(), 0, None, stream()))
    return out.cpu()


def held(t, samples=960, bytes=None, start=0):
    """The share of the range that the L2 holds, from sampled lines."""
    return float((cycles(t, samples, bytes, start) < LIMIT[0]).float().mean())


def reset():
    """Turns evict_last lines into ordinary ones."""
    torch.cuda.synchronize()
    code, = cu.cuCtxResetPersistingL2Cache()
    assert code == cu.CUresult.CUDA_SUCCESS, code


def calibrate(small, other):
    """The limit between a load from the L2 and one from memory: halfway between their medians. The lines that should be held are loaded
    with evict_normal, because a range loaded without a hint or with evict_first may not be kept."""
    cycles(small); cycles(small, 480)  # new device memory for the results empties the L2, so it is allocated before
    reset(); read(other, NORMAL); read(small, NORMAL); read(small, NORMAL)
    near = cycles(small).float()
    read(other, NORMAL); read(other, NORMAL)
    far = cycles(small).float()
    LIMIT[0] = int((near.median() + far.median()) / 2)
    part = lambda x, q: int(x.quantile(q))
    result = {"near": [part(near, q) for q in (.05, .5, .95)], "far": [part(far, q) for q in (.05, .5, .95)], "limit": LIMIT[0],
              "near_wrong": float((near >= LIMIT[0]).float().mean()), "far_wrong": float((far < LIMIT[0]).float().mean())}
    if result["near_wrong"] > .05 or result["far_wrong"] > .05:
        raise SystemExit(f"the sampler cannot tell the L2 from memory: {result}")
    return result


def train(launch, us=500, most=256):
    """Mean time of one launch in us, from launches in a row that together take about `us`."""
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def run(n):
        begin.record()
        for _ in range(n):
            launch()
        end.record(); end.synchronize()
        return begin.elapsed_time(end) * 1e3 / n

    one = run(4)
    return run(max(4, min(most, round(us / max(one, 1)))))
