# SPDX-License-Identifier: Apache-2.0
"""The kernel that unpacks tiles gives the bytes that the CPU gives, also beside a damaged piece."""

import ctypes

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

MIB = 1 << 20


def _tiles(rng, nbytes: int) -> np.ndarray:
    spread = np.repeat(rng.choice([3.0, 3.5, 4.0, 4.5], nbytes // 16), 32)
    size = np.minimum(np.abs(rng.normal(0, spread)), 7).astype(np.uint8)
    codes = size | rng.integers(0, 2, size.size, np.uint8) << 3
    return codes[::2] | codes[1::2] << 4


def _unpack(pieces, sizes, table):
    """Unpack with one launch, as launch_unpack in _reader.c does."""
    from spark_ds41.expert_slots import packed

    class Batch(ctypes.Structure):
        _fields_ = [
            ("source", ctypes.c_uint64 * packed.UNPACK_BATCH),
            ("tables", ctypes.c_uint64 * packed.UNPACK_BATCH),
            ("out", ctypes.c_uint64 * packed.UNPACK_BATCH),
            ("chunks", ctypes.c_uint * packed.UNPACK_BATCH),
        ]

    held = [torch.from_numpy(piece).cuda() for piece in pieces]
    table = torch.from_numpy(table.reshape(-1).view(np.uint8).copy()).cuda()
    out = [torch.zeros(size, dtype=torch.uint8, device="cuda") for size in sizes]
    batch = Batch()
    for i, (piece, tiles) in enumerate(zip(held, out, strict=True)):
        batch.source[i], batch.tables[i], batch.out[i] = piece.data_ptr(), table.data_ptr(), tiles.data_ptr()
        batch.chunks[i] = len(tiles) // packed.CHUNK
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    args = (ctypes.c_void_p * 1)(ctypes.addressof(batch))
    cuda, function = ctypes.CDLL("libcuda.so.1"), ctypes.c_void_p(packed.unpack_function())
    assert cuda.cuLaunchKernel(function, len(pieces) * packed.UNPACK_BLOCKS, 1, 1, 256, 1, 1, 0, stream, args, None) == 0
    torch.cuda.synchronize()
    return [tiles.cpu().numpy() for tiles in out]


@pytest.mark.parametrize("damaged", [False, True], ids=["good", "one-damaged"])
def test_pieces_come_out_as_they_went_in(damaged):
    from spark_ds41.expert_slots import _native, packed

    reader, rng = _native.load(), np.random.default_rng(3)
    sizes = [MIB, 256 << 10, 640 << 10, MIB]
    tiles = [_tiles(rng, size) for size in sizes]
    entries = packed.fit_tables(tiles[0])
    pieces = [np.zeros(size, np.uint8) for size in sizes]
    for source, piece in zip(tiles, pieces, strict=True):
        (used,) = reader.pack_tiles(entries.tobytes(), True, source, piece)
        assert used < len(piece)
    if damaged:  # positions of 32 bits: without a limit these lead 512 MiB away
        pieces[1][: 4 + 4 * (sizes[1] // 4096)] = 255
    got = _unpack(pieces, sizes, entries)
    for i, source in enumerate(tiles):
        if not (damaged and i == 1):
            assert np.array_equal(got[i], packed.one_zero(source))
