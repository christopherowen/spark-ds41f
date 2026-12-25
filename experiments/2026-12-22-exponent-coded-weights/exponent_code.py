"""Exact exponent coding of FP8 (E4M3) weights: layout, encoder, reference decoder.

A tile is 8 output rows by 128 input columns, 1,024 weights: what one warp feeds
to four FP8 MMAs. Lane ``l`` owns 32 of them, eight for each MMA (``LANE_ORDER``).

Every weight keeps its sign and mantissa as a raw nibble. Its exponent becomes a
2-bit tag, for some tags followed by one or two code bits:

    tag 0, tag 1        exponents e0 and e1
    tag 2 + 1 bit       e2, e3
    tag 3 + 2 bits      e4, e5, e6, or an escape to the raw 4-bit exponent

``e0..e6`` are the seven most frequent exponents of the matrix, most frequent
first. A tile is stored as

    fixed  768 bytes    16 nibble bytes a lane, then 8 tag bytes a lane
    tail   whole words  the lanes' code bits in lane order, then the escapes'
                        exponents in lane order

and ``offsets[t]`` is the word its tail starts at. A lane finds its bits in the
tail from the tag counts of the lanes before it, so there are no per-lane offsets.
"""

from dataclasses import dataclass

import numpy as np

ROWS, COLS, LANES, PER_LANE = 8, 128, 32, 32
TILE = ROWS * COLS
FIXED = 768
PAD_WORDS = 3  # a lane reads up to three words from where its bits start


def lane_order() -> np.ndarray:
    """``[LANES, PER_LANE]`` positions in the row-major tile. Lane ``l`` reads row
    ``l // 4``; in each 32-column MMA it holds columns ``4 * (l % 4)`` to ``+3`` and
    the same 16 further on (the B fragment of an 8-bit m16n8k32 MMA)."""
    lane = np.arange(LANES)[:, None]
    index = np.arange(PER_LANE)[None]
    step, value = index // 8, index % 8
    col = 32 * step + 4 * (lane % 4) + value % 4 + 16 * (value // 4)
    return (lane // 4) * COLS + col


LANE_ORDER = lane_order()


@dataclass
class Coded:
    shape: tuple[int, int]
    lut: int  # exponent of code i in bits 4i..4i+3; code 7 (escape) holds zero
    fixed: np.ndarray  # uint8 [tiles, FIXED]
    offsets: np.ndarray  # uint32 [tiles]
    tail: np.ndarray  # uint32 [words + PAD_WORDS]

    @property
    def nbytes(self) -> int:
        return self.fixed.nbytes + self.offsets.nbytes + self.tail.nbytes + 4


def to_lanes(weight: np.ndarray) -> np.ndarray:
    """uint8 ``[N, K]`` to ``[tiles, LANES, PER_LANE]``; tiles go along K first."""
    n, k = weight.shape
    if weight.dtype != np.uint8 or n % ROWS or k % COLS:
        raise ValueError(f"need a uint8 weight of whole {ROWS}x{COLS} tiles")
    tiles = weight.reshape(n // ROWS, ROWS, k // COLS, COLS).transpose(0, 2, 1, 3)
    return tiles.reshape(-1, TILE)[:, LANE_ORDER]


def from_lanes(lanes: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    n, k = shape
    tiles = np.empty((lanes.shape[0], TILE), np.uint8)
    tiles[:, LANE_ORDER.ravel()] = lanes.reshape(lanes.shape[0], TILE)
    return (
        tiles.reshape(n // ROWS, k // COLS, ROWS, COLS).transpose(0, 2, 1, 3).reshape(n, k)
    )


def _pack_bits(bits: np.ndarray) -> np.ndarray:
    return np.packbits(bits.astype(np.uint8), axis=-1, bitorder="little")


def encode(weight: np.ndarray) -> Coded:
    lanes = to_lanes(weight)
    tiles = lanes.shape[0]
    exponent = (lanes >> 3) & 15
    order = np.argsort(-np.bincount(exponent.ravel(), minlength=16), kind="stable")
    code_of = np.full(16, 7, np.uint8)
    code_of[order[:7]] = np.arange(7)
    code = code_of[exponent]
    lut = sum(int(e) << (4 * i) for i, e in enumerate(order[:7]))

    nibble = ((lanes >> 4) & 8) | (lanes & 7)
    planes = (nibble[..., 0::2] | (nibble[..., 1::2] << 4)).reshape(tiles, -1)
    tag = np.where(code < 2, code, np.where(code < 4, 2, 3)).astype(np.uint8)
    tags = _pack_bits(np.stack([tag & 1, tag >> 1], -1).reshape(tiles, LANES * PER_LANE * 2))
    fixed = np.concatenate([planes, tags], axis=1).astype(np.uint8)

    # The tail's bits: codes of every lane, then the escapes' exponents.
    rest = np.where(tag == 2, code - 2, np.where(tag == 3, code - 4, 0)).reshape(tiles, TILE)
    width = np.where(tag == 2, 1, np.where(tag == 3, 2, 0)).reshape(tiles, TILE)
    code_bits = np.stack([rest & 1, rest >> 1], -1)
    code_live = np.arange(2) < width[..., None]
    flat = exponent.reshape(tiles, TILE)
    escape_bits = (flat[..., None] >> np.arange(4)) & 1
    escape_live = np.repeat((code.reshape(tiles, TILE) == 7)[..., None], 4, -1)
    offsets, words, at = np.empty(tiles, np.uint32), [], 0
    for t in range(tiles):
        bits = np.concatenate([code_bits[t][code_live[t]], escape_bits[t][escape_live[t]]])
        packed = _pack_bits(np.pad(bits, (0, -len(bits) % 32))).view("<u4")
        offsets[t] = at
        at += len(packed)
        words.append(packed)
    tail = np.concatenate([*words, np.zeros(PAD_WORDS, np.uint32)]).astype(np.uint32)
    return Coded(weight.shape, lut, fixed, offsets, tail)


def decode(coded: Coded) -> np.ndarray:
    """The definition, one weight at a time over all tiles; not the fast decoder."""
    tiles = coded.fixed.shape[0]
    planes = coded.fixed[:, : TILE // 2]
    nibble = np.stack([planes & 15, planes >> 4], -1).reshape(tiles, TILE)
    tag_bits = np.unpackbits(coded.fixed[:, TILE // 2 :], axis=1, bitorder="little")
    tag = tag_bits[:, 0::2] | (tag_bits[:, 1::2] << 1)
    tail = np.unpackbits(coded.tail.view(np.uint8), bitorder="little")
    table = np.array([(coded.lut >> (4 * i)) & 15 for i in range(8)], np.uint8)
    out = np.empty((tiles, TILE), np.uint8)
    for t in range(tiles):
        at, codes = int(coded.offsets[t]) * 32, np.empty(TILE, np.uint8)
        for i, g in enumerate(tag[t]):
            if g < 2:
                codes[i] = g
            elif g == 2:
                codes[i], at = 2 + tail[at], at + 1
            else:
                codes[i], at = 4 + tail[at] + 2 * tail[at + 1], at + 2
        exponent = table[codes]
        for i in np.flatnonzero(codes == 7):
            exponent[i], at = tail[at : at + 4] @ (1, 2, 4, 8), at + 4
        out[t] = ((nibble[t] & 8) << 4) | (exponent << 3) | (nibble[t] & 7)
    return from_lanes(out.reshape(tiles, LANES, PER_LANE), coded.shape)
