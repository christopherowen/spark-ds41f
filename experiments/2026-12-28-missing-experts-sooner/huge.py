"""huge.py CACHE.PY ring|frames|both: puts the staging pieces or the frames of a copy of cache.py in huge pages, to time them. Not part of any version."""
import sys
p, what = sys.argv[1], sys.argv[2]
s = open(p).read()
helper = '''

class _HugeStaging:
    """Huge pages of the process, registered with CUDA (scratch version, never freed)."""

    def __init__(self, nbytes):
        import mmap
        size = (nbytes + (4 << 20) - 1) & -(2 << 20)
        self.map = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        self.map.madvise(mmap.MADV_HUGEPAGE)
        start = ctypes.addressof(ctypes.c_char.from_buffer(self.map))
        self.at = (start + (2 << 20) - 1) & -(2 << 20)
        ctypes.memset(self.at, 0, nbytes)
        err = _get_cudart().cudaHostRegister(ctypes.c_void_p(self.at), ctypes.c_size_t(nbytes), 2)
        if err:
            raise RuntimeError(f"cudaHostRegister failed with {err}")
        with open("/proc/self/smaps") as f:
            text = f.read()
        i = text.find(f"{start:x}-")
        huge = next((l for l in text[i:i + 3000].splitlines() if l.startswith("AnonHugePages")), "?") if i >= 0 else "?"
        print(f"[huge] {nbytes >> 20} MiB at {self.at:#x}: {huge}", flush=True)


_huge_kept = []


def alloc_huge(shape, dtype=torch.uint8, *, align=0, device=None):
    n = 1
    for d in shape:
        n *= d
    n *= dtype.itemsize
    m = _HugeStaging(n)
    _huge_kept.append(m)
    raw = torch.from_numpy(np.ctypeslib.as_array((ctypes.c_uint8 * n).from_address(m.at)))
    host = raw.view(dtype).view(shape)
    return host, as_cuda_zero_copy(host, device=torch.device("cuda" if device is None else device), owner=m)


class _CudaDeviceArray:'''
assert s.count("\n\nclass _CudaDeviceArray:") == 1
s = s.replace("\n\nclass _CudaDeviceArray:", helper, 1)
if what in ("frames", "both"):
    i = s.index("class _Frames"); j = s.index("alloc_pinned_aligned(shape", i)
    s = s[:j] + "alloc_huge(shape" + s[j + len("alloc_pinned_aligned(shape"):]
if what in ("ring", "both"):
    import re
    m = [x for x in re.finditer(r"alloc_pinned_aligned\(", s) if "STAGING_PIECE_BYTES" in s[x.start():x.start() + 160]]
    assert len(m) == 1, len(m)
    k = m[0].start(); s = s[:k] + "alloc_huge(" + s[k + len("alloc_pinned_aligned("):]
open(p, "w").write(s)
