# SPDX-License-Identifier: Apache-2.0
"""Packed tiles without a GPU: packing loses nothing but the sign of zeros, and the reader puts the same bytes into the slots from a packed file as from a plain one."""

import json
import struct

import numpy as np
import pytest

from .test_native_reader_failures import _load, _Pool, disk  # noqa: F401

MIB = 1 << 20


def _tiles(rng, nbytes: int, spreads=(3.0, 3.5, 4.0, 4.5)) -> np.ndarray:
    """Pairs of 4-bit codes like an expert's: a scale for 32 weights, so that some blocks have smaller numbers than others.

    With these spreads they get 8% smaller and the chunks of a piece differ by up to 173 bits; real ones 7.9% and 163.
    """
    spread = np.repeat(rng.choice(spreads, nbytes // 16), 32)
    size = np.minimum(np.abs(rng.normal(0, spread)), 7).astype(np.uint8)
    codes = size | rng.integers(0, 2, size.size, np.uint8) << 3
    return codes[::2] | codes[1::2] << 4


@pytest.fixture
def reader(monkeypatch, disk):  # noqa: F811
    from spark_ds41.expert_slots import _native, packed

    reader = _load(_native, monkeypatch, disk, "")
    monkeypatch.setattr(packed._native, "load", lambda: reader)
    return reader


@pytest.mark.parametrize("keep_sign", [False, True], ids=["one-zero", "every-sign"])
@pytest.mark.parametrize("nbytes", [MIB, MIB + (256 << 10), 5 * MIB // 8], ids=str)
def test_tiles_are_the_same_after_packing(reader, nbytes, keep_sign):
    from spark_ds41.expert_slots import packed

    rng = np.random.default_rng(nbytes)
    tiles, other = _tiles(rng, nbytes), _tiles(rng, MIB)
    table = packed.fit_tables(other, keep_sign).tobytes()
    out = np.zeros(nbytes, np.uint8)
    used = reader.pack_tiles(table, not keep_sign, tiles, out)
    assert all(size % 4096 == 0 for size in used)
    assert sum(used) < (0.98 if keep_sign else 0.94) * nbytes
    want, at = tiles if keep_sign else packed.one_zero(tiles), 0
    for i, size in enumerate(used):
        plain = np.empty(min(MIB, nbytes - i * MIB), np.uint8)
        reader.unpack_tiles(table, out[at : at + size], plain)
        assert np.array_equal(plain, want[i * MIB : (i + 1) * MIB])
        at += size


@pytest.mark.parametrize("kind", ["random", "half-zero"])
def test_tiles_that_do_not_suit_the_form_stay_as_they_are(reader, kind):
    from spark_ds41.expert_slots import packed

    rng = np.random.default_rng(5)
    tiles = rng.integers(0, 256, MIB, np.uint8)  # these get no smaller
    if kind == "half-zero":  # and these have chunks too different in length
        tiles = _tiles(rng, MIB)
        tiles[: MIB // 2] = 0
    out = np.zeros(MIB, np.uint8)
    table = packed.fit_tables(_tiles(rng, MIB)).tobytes()
    assert reader.pack_tiles(table, True, tiles, out) == (MIB,)
    assert np.array_equal(out, tiles)


@pytest.mark.parametrize("nbytes", [MIB, 256 << 10], ids=str)
def test_a_damaged_piece_is_read_within_its_plain_size(reader, nbytes):
    """It gives wrong bytes. Codes that are all as long as they can be would lead to half as much again."""
    from spark_ds41.expert_slots import packed

    entries = packed.fit_tables(_tiles(np.random.default_rng(nbytes), MIB, (1.6, 1.9, 2.3, 2.8)))  # has rare bytes
    out = np.zeros(3 * nbytes, np.uint8)
    longest = int(np.argmax(entries[0] >> 8))
    assert entries[0, longest] >> 8 == packed.BITS
    # Every block names table 0, and every code is one of its longest.
    chunks = nbytes // 128
    names = 4 + chunks // 32 * 4
    codes = names + 3 * chunks
    out[names : names + 2 * chunks] = 0
    word = longest | longest << 12
    out[codes:nbytes] = np.resize(np.array([word & 255, word >> 8 & 255, word >> 16], np.uint8), nbytes - codes)
    results = []
    for behind in (0, 255):  # what stands behind the plain size changes nothing
        out[nbytes:] = behind
        plain = np.empty(nbytes, np.uint8)
        reader.unpack_tiles(entries.tobytes(), out[: nbytes - 4096], plain)
        results.append(plain)
    assert np.array_equal(*results)


class _PackedPool(_Pool):
    """A pool of a few larger experts with a packed file beside the plain one. Calls for at least ``least`` experts read the packed one, and then the slots hold one zero."""

    tiles = MIB + (256 << 10)

    def __init__(self, reader, disk, experts, slots, pieces, metas, least=1):  # noqa: F811
        from spark_ds41.expert_slots import packed

        super().__init__(reader, disk, experts, slots, pieces, metas, stream=0)
        for role in (0, self.tiles + self.meta):
            for expert in range(experts):
                self.pack[expert, role : role + self.tiles] = _tiles(self.rng, self.tiles)
        self.pack[1, :MIB] = self.rng.integers(0, 256, MIB, np.uint8)  # one piece that gets no smaller
        sizes = {f"{role}_{name}": size for role in ("w13", "w2") for name, size in (("tiles_slot_bytes", self.tiles), ("meta_aligned_bytes", self.meta))}
        text = json.dumps({"num_experts": experts, "expert_stride": self.pack.shape[1], **sizes}).encode()
        path = disk / "prepared.bin"
        path.write_bytes((b"DS41EXPK" + struct.pack("<II", 2, len(text)) + text).ljust(4096, b"\0") + self.pack.tobytes())
        assert packed.open_packed(path) is None
        self.file = packed.write_packed(path, workers=2)
        assert self.file.info["packed_bytes"] < 0.98 * self.file.info["plain_bytes"]
        self.layer = reader.register_pool_file(self.capsule, str(path), experts)
        form = reader.register_pool_file(self.capsule, str(self.file.path), experts)
        reader.set_packed(self.capsule, form, self.file.at.tobytes(), self.file.entries.tobytes(), 0, self.layer, least)
        first = self.file.info["parts"]  # of expert 1
        assert self.file.at[first + 1] - self.file.at[first] == MIB // 4096
        self.plain, self.unpacked = self.pack, self.pack.copy()
        for role in (0, self.tiles + self.meta):
            tiles = self.unpacked[:, role : role + self.tiles]
            tiles[:] = packed.one_zero(tiles)
        self.unpacked[1, :MIB] = self.plain[1, :MIB]  # stored as it is, with the signs of its zeros
        assert not np.array_equal(self.plain, self.unpacked)

    def check_from(self, form, experts, slots, roles=("w13", "w2")):
        self.pack = form
        self.check(experts, slots, roles)

    def pieces_unpacked(self) -> int:
        return self.reader.stats(self.capsule)["pieces_unpacked"]


@pytest.mark.parametrize("staging", [(64, 64), (2, 1)], ids=["ample-staging", "short-staging"])
def test_slots_hold_the_same_from_a_packed_file(reader, disk, staging):  # noqa: F811
    pool = _PackedPool(reader, disk, 9, 9, *staging)
    slots = np.arange(9)
    for first in (0, 1):
        order = pool.rng.permutation(9)
        pool.read(order, slots, first=first)
        reader.wait_role(pool.capsule, reader.ROLE_W13, 0)
        pool.check_from(pool.unpacked, order, slots, ["w13"])
        reader.wait_role(pool.capsule, reader.ROLE_W2, 0)
        pool.check_from(pool.unpacked, order, slots)
    stats = reader.stats(pool.capsule)
    assert stats["plain_bytes_read"] == 2 * pool.plain.nbytes > stats["total_bytes_read"]
    order = pool.rng.permutation(9)  # a read for later has the plain file, also when it is taken over
    pool.read(order, slots, background=True)
    reader.wait_role(pool.capsule, reader.ROLE_ALL, 0)
    pool.read(order[:0], slots[:0], taken_over=slots)
    reader.wait_role(pool.capsule, reader.ROLE_ALL, 0)
    pool.check_from(pool.plain, order, slots)
    if staging[0] > 2:  # with room for a first half, which is read before the number of experts is known
        assert reader.start_first_half(pool.capsule, pool.layer, 4)
        pool.read([4], [2])
        reader.wait_role(pool.capsule, reader.ROLE_ALL, 0)
        pool.check_from(pool.plain, [4], [2], ["w13"])
        pool.check_from(pool.unpacked, [4], [2], ["w2"])
    reader.close_reader(pool.capsule)


@pytest.mark.parametrize("staging", [(64, 64), (2, 1)], ids=["ample-staging", "short-staging"])
def test_only_calls_for_several_experts_read_the_packed_file(reader, disk, staging):  # noqa: F811
    pool = _PackedPool(reader, disk, 9, 9, *staging, least=3)
    for count in (1, 2, 3, 2, 9):
        before, order, slots = pool.pieces_unpacked(), pool.rng.permutation(9)[:count], pool.rng.permutation(9)[:count]
        pool.read(order, slots)
        reader.wait_role(pool.capsule, reader.ROLE_ALL, 0)
        pool.check_from(pool.plain if count < 3 else pool.unpacked, order, slots)
        assert (pool.pieces_unpacked() > before) == (count >= 3)
    reader.close_reader(pool.capsule)


def test_a_packed_file_of_another_prepared_one_is_not_used(reader, disk):  # noqa: F811
    from spark_ds41.expert_slots import packed

    pool = _PackedPool(reader, disk, 3, 3, 8, 8)
    path = disk / "prepared.bin"
    assert packed.open_packed(path) is not None
    data = bytearray(path.read_bytes())
    data[100] ^= 1
    path.write_bytes(data)
    assert packed.open_packed(path) is None
    reader.close_reader(pool.capsule)


def test_wrong_parts_are_refused(reader, disk):  # noqa: F811
    pool = _PackedPool(reader, disk, 3, 3, 8, 8)
    layer = reader.register_pool_file(pool.capsule, str(pool.file.path), 3)
    at = pool.file.at.copy()
    at[2] = at[1]
    with pytest.raises(ValueError, match="wrong size"):
        reader.set_packed(pool.capsule, layer, at.tobytes(), pool.file.entries.tobytes(), 0, pool.layer, 1)
    reader.close_reader(pool.capsule)
