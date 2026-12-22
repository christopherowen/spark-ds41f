"""One instruction that loads four separate rows of a matrix into a shared-memory tile.

``cp.async.bulk.tensor`` in ``tile::gather4`` mode takes one column and four row
coordinates and writes the four pieces to consecutive tile rows. ``T.tma_gather4`` only
fills a separate 4-row buffer, so ``gather4`` emits the same intrinsic for any four rows
of a larger tile. TileLang itself needs no change.
"""

import tilelang.language as T
from tvm import tirx

WIDTH = 128  # bytes of each row one gather loads
_UINT8, _NO_INTERLEAVE, _SWIZZLE_128B, _L2_128B, _FILL_ZERO = 0, 0, 3, 1, 0


def gather4(src, tile, stage, row, col, rows, barrier):
    """Load bytes ``col`` to ``col + 128`` of four ``src`` rows into ``tile[stage, row:row + 4]``.

    ``src`` is a contiguous matrix of one-byte elements. ``tile`` is ``[stages, tile rows,
    128]`` in the 128-byte swizzled layout TileLang gives the operands of an ``mma``, with
    a multiple of eight rows a stage; ``row`` is a multiple of four. One thread calls this
    per four rows, after ``4 * 128`` bytes were added to what ``barrier`` expects.
    """
    height, width = src.shape
    descriptor = T.create_tma_descriptor(
        _UINT8, 2, src.data,
        width, height,  # shape, innermost first
        1, width,  # strides in bytes
        WIDTH, 1,  # box: the four rows are implied by the mode
        1, 1,
        _NO_INTERLEAVE, _SWIZZLE_128B, _L2_128B, _FILL_ZERO,
    )
    # The instruction needs the address where the tile row starts and swizzles from there
    # by itself. Indexing the tile swizzles too: in tile row r, the 16-byte piece at the
    # start of the row is the one with logical index r % 8.
    start = T.access_ptr(tirx.BufferLoad(tile, [stage, row, row % 8 * 16]), "w", 16)
    return tirx.call_intrin(
        "handle", tirx.op.Op.get("tl.tma_load_gather4"),
        descriptor, barrier, start, col, *rows, 0,
    )
