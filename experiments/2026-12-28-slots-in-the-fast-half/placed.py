"""GPU memory whose half of the DRAM is known, put behind any address. For the timing scripts of this folder.

Takes memory in handles of 2 MiB, lets kernels.sh look up where each lies, and hands them out by kind: "U" and "L" are 2 MiB in one stretch of
the upper and the lower half, "s" pieces put together from smaller blocks.
"""
import ctypes, time
from pathlib import Path

import numpy as np
import torch

from spark_ds41.expert_slots.cache import _CUmemAccess, _CUmemProp, _MappedDeviceArray

GRANULE, CHUNK, BORDER = 2 << 20, 65536, 0x1080000000


class Memory:
    def __init__(self, gib: float, out: Path, device=0):
        torch.cuda.init()
        torch.cuda.current_stream().synchronize()
        self.cuda, self.device = ctypes.CDLL("libcuda.so.1"), device
        n = int(gib * 512)
        t = time.perf_counter()
        self.handles = [self._create() for _ in range(n)]
        everything = self.behind(range(n))
        words = everything.view(torch.int64)
        magic = 0x5EED000000000000 | time.time_ns() & 0xFFFFFFFFFFFF
        chunks = n * GRANULE // CHUNK
        words[:: CHUNK // 8] = magic
        words[1 :: CHUNK // 8] = torch.arange(chunks, device=words.device)
        torch.ones(64 << 20, dtype=torch.int64, device=words.device).sum().item()
        torch.cuda.synchronize()
        (out / "magic.new").write_text(f"{magic:x}")
        (out / "magic.new").rename(out / "magic")
        while not (out / "marks").exists():
            time.sleep(0.2)
        at = np.zeros(chunks, np.int64)
        for line in open(out / "marks"):
            chunk, address = line.split()
            if int(chunk) < chunks:  # other memory may hold the mark by chance
                at[int(chunk)] = int(address, 16)
        (out / "marks").unlink()
        at = at.reshape(n, -1)
        found, upper = (at > 0).all(1), at >= BORDER
        whole = found & (at == at[:, :1] + np.arange(at.shape[1]) * CHUNK).all(1)
        self.free = {"U": np.flatnonzero(whole & upper.all(1)), "L": np.flatnonzero(whole & ~upper.any(1)), "s": np.flatnonzero(found & ~whole)}
        for kind in "UL":
            self.free[kind] = self.free[kind][np.argsort(at[self.free[kind], 0])]
        self.free = {k: list(v) for k, v in self.free.items()}
        self.at = at
        self.story = f"{n} pieces of 2 MiB in {time.perf_counter() - t:.1f} s, {(at > 0).mean():.3%} found; GiB by kind: " + ", ".join(
            f"{k} {len(v) / 512:.1f}" for k, v in self.free.items())

    def _create(self):
        handle, prop = ctypes.c_uint64(), _CUmemProp(type=1, location_type=1, location_id=self.device)
        self._call("cuMemCreate", ctypes.byref(handle), ctypes.c_size_t(GRANULE), ctypes.byref(prop), ctypes.c_uint64(0))
        return handle

    def _call(self, name, *args):
        if err := getattr(self.cuda, name)(*args):
            raise RuntimeError(f"{name} failed with CUDA error {err}")

    def take(self, kind: str, granules: int) -> list[int]:
        got, self.free[kind] = self.free[kind][:granules], self.free[kind][granules:]
        assert len(got) == granules, f"too little memory of kind {kind}"
        return got

    def release_rest(self):
        """Give back what nobody took. The first mapping of everything must be gone."""
        for kind in self.free:
            for i in self.free[kind]:
                self._call("cuMemRelease", self.handles[i])
            self.free[kind] = []

    def behind(self, pieces) -> torch.Tensor:
        pieces = list(pieces)
        return torch.as_tensor(_Behind(self, pieces), device=f"cuda:{self.device}")

    def tensor(self, kind: str, shape, dtype) -> torch.Tensor:
        nbytes = int(np.prod(shape)) * dtype.itemsize
        return self.behind(self.take(kind, -(-nbytes // GRANULE)))[:nbytes].view(dtype).view(shape)


class _Behind:
    def __init__(self, memory: Memory, pieces: list[int]):
        self.memory, size = memory, len(pieces) * GRANULE
        base = ctypes.c_uint64()
        self.base, self.size = base, size
        memory._call("cuMemAddressReserve", ctypes.byref(base), ctypes.c_size_t(size), ctypes.c_size_t(GRANULE), ctypes.c_uint64(0), ctypes.c_uint64(0))
        for i, piece in enumerate(pieces):
            memory._call("cuMemMap", ctypes.c_uint64(base.value + i * GRANULE), ctypes.c_size_t(GRANULE), ctypes.c_size_t(0), memory.handles[piece], ctypes.c_uint64(0))
        access = _CUmemAccess(1, memory.device, 3)
        memory._call("cuMemSetAccess", base, ctypes.c_size_t(size), ctypes.byref(access), ctypes.c_size_t(1))
        self.__cuda_array_interface__ = {"shape": (size,), "typestr": "|u1", "data": (int(base.value), False), "version": 3}

    def __del__(self):
        self.memory.cuda.cuMemUnmap(self.base, ctypes.c_size_t(self.size))
        self.memory.cuda.cuMemAddressFree(self.base, ctypes.c_size_t(self.size))
