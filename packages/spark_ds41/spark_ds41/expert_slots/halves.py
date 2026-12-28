# SPDX-License-Identifier: Apache-2.0
"""Which half of the DRAM a piece of GPU memory lies in, told by timing alone.

A Spark's 128 GB are two halves of 64 GiB, one after the other in the physical address space,
and the GPU reads memory that lies in one of them 7 to 9% faster than memory that mixes both
(``experiments/2026-12-27-page-kind-sort``). A process cannot see physical addresses. But two
pieces that are read at the same time take longer if they lie in different halves, so the times
of enough pairs tell which pieces belong together.
"""

# No `from __future__ import annotations`: TileLang reads the prim_func annotations eagerly.
import functools

import numpy as np
import tilelang
import tilelang.language as T
import torch

# The GPU's page, and what is told apart. The border between the halves is on a 512 MiB boundary.
PIECE = 2 << 20
_GRID, _BLOCK = 48, 128
_SAMPLE, _SAMPLE_SWEEPS = 256, 64
# Pairs of one half are 5 to 9% faster. Below this the memory has no halves that matter.
_MIN_GAIN = 0.02

_HEADER = r"""
#include <stdint.h>

__device__ __forceinline__ long long halves_now() {
    long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Reads the pairs of 2 MiB pieces one after the other, both pieces of a pair at once, in rows of 2 KiB.
// began[p]: when the first row of pair p was taken; began[pairs]: the end.
__device__ __forceinline__ void halves_time_pairs(const int64_t* pieces, int count, int* taken, int64_t* began, int* sink) {
    constexpr uint32_t kRow = 2048, kRows = (2u << 20) / kRow;
    const uint32_t lane = threadIdx.x & 31u, total = (uint32_t)count * kRows;
    uint32_t x = 0;
    for (;;) {
        uint32_t i = lane == 0 ? (uint32_t)atomicAdd(taken, 1) : 0u;
        i = __shfl_sync(~0u, i, 0);
        if (lane == 0 && i <= total && i % (2u * kRows) == 0) began[i / (2u * kRows)] = halves_now();
        if (i >= total) break;
        const uint32_t in = i % (2u * kRows), row = ((in >> 1) * 511u) & (kRows - 1u);
        const uint4* p = reinterpret_cast<const uint4*>(pieces[i / (2u * kRows) * 2u + (in & 1u)] + (int64_t)row * kRow) + lane;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint4 v = p[32 * u];
            x ^= v.x ^ v.y ^ v.z ^ v.w;
        }
    }
    if (x == 0x9E3779B9u) sink[lane] = (int)x;
}
"""


@tilelang.jit(target="cuda")
def time_pairs_kernel(grid: int, block: int):
    count, ends = T.dynamic("count"), T.dynamic("ends")

    @T.prim_func
    def time_pairs(
        pieces: T.Tensor((count,), T.int64),
        taken: T.Tensor((1,), T.int32),
        began: T.Tensor((ends,), T.int64),
        sink: T.Tensor((32,), T.int32),
    ):
        with T.Kernel(grid, threads=block) as _bx:
            T.import_source(_HEADER)
            T.call_extern(
                "halves_time_pairs", pieces, count, taken, began, sink, dtype="handle"
            )

    return time_pairs


@functools.cache  # so that later calls, with TileLang's cache frozen, find it
def _kernel():
    return time_pairs_kernel(_GRID, _BLOCK)


def pair_times(addresses: np.ndarray, device: torch.device) -> np.ndarray:
    """Nanoseconds of every pair ``(addresses[2 p], addresses[2 p + 1])`` of pieces."""
    pieces = torch.from_numpy(np.ascontiguousarray(addresses, dtype=np.int64)).to(device)
    began = torch.zeros(pieces.numel() // 2 + 1, dtype=torch.int64, device=device)
    small = torch.zeros(33, dtype=torch.int32, device=device)
    _kernel()(pieces, small[:1], began, small[1:])
    return np.diff(began.cpu().numpy())


def _two_kinds(n: int, a: np.ndarray, b: np.ndarray, gain: np.ndarray, rng) -> np.ndarray:
    """Numbers in [-1, 1] for ``n`` pieces whose products explain the pairs' gains best."""
    best, best_fit = np.zeros(n), -np.inf
    for _ in range(8):
        x = rng.choice([-1.0, 1.0], n)
        for step in range(60):
            pull = np.bincount(a, gain * x[b], n) + np.bincount(b, gain * x[a], n)
            x = np.tanh((1.0 if step < 30 else 2.5) * pull / (np.sqrt(np.mean(pull**2)) + 1e-12))
        fit = float(np.sum(gain * x[a] * x[b]))
        if fit > best_fit:
            best, best_fit = x, fit
    return best


def two_kinds(addresses: np.ndarray, times=pair_times, *, device=None) -> tuple | None:
    """Addresses of some pieces of each half, or ``None`` if the times show no two halves.

    Which of the two is which half stays unknown.
    """
    n = len(addresses)
    rng = np.random.default_rng(0)
    if n < 2 * _SAMPLE:
        return None
    few = rng.choice(n, _SAMPLE, replace=False)
    pairs = np.concatenate([rng.permutation(_SAMPLE) for _ in range(_SAMPLE_SWEEPS)])
    a, b = pairs[0::2], pairs[1::2]
    took = times(addresses[few[pairs]], device).astype(np.float64)
    gain = 1.0 - took / np.median(took)
    kept = np.abs(gain) < 0.25
    a, b, gain = a[kept], b[kept], gain[kept] - gain[kept].mean()
    x = _two_kinds(_SAMPLE, a, b, gain, rng)
    same = x[a] * x[b]
    known = tuple(addresses[few[kind]] for kind in (x > 0.9, x < -0.9))
    if min(len(k) for k in known) < _SAMPLE // 16:
        return None
    if gain[same > 0.8].mean() - gain[same < -0.8].mean() < _MIN_GAIN:
        return None
    return known


def compare(
    addresses: np.ndarray, known: tuple, times=pair_times, *, sweeps: int, device=None
) -> np.ndarray:
    """One number a piece, above zero if it lies in the half of ``known[0]``.

    Each sweep reads every piece beside one of either kind. The two reads are far apart: the
    second would otherwise find the piece in the L2.
    """
    n = len(addresses)
    rng = np.random.default_rng(1)
    score = np.zeros(n)
    for _ in range(sweeps):
        took = np.empty((2, n))
        for k in (0, 1):
            order = rng.permutation(n)
            tests = np.empty((n, 2), np.int64)
            tests[:, 0] = addresses[order]
            tests[:, 1] = np.resize(rng.permutation(known[k]), n)
            took[k, order] = times(tests.ravel(), device)
        score += np.clip((took[1] - took[0]) / took.sum(0), -0.1, 0.1)
    return score / sweeps
