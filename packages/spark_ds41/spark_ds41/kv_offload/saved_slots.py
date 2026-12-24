# SPDX-License-Identifier: Apache-2.0
"""The scheduler's list of the KV blocks on NVMe, kept in a file across restarts.

One fixed-size record per ring slot, in the ring's directory on the head node. A record
is written when every rank has confirmed its copy of the block, and cleared when the slot
is given to another block.

The file is a hint, never an authority. It is used only when its header names this build,
model, settings and layout; each record has a checksum; and a load still checks every
block's own label (stamp, generation, key, slot) and checksum on every rank. A record that
is wrong or out of date therefore costs a recompute, not a wrong answer. That is why
nothing here waits for the disk: a power cut can lose the last records or keep old ones.

No failure in here may stop the engine. It then serves without the list, as after a first
boot, and says so once in the log.
"""

from __future__ import annotations

import hashlib
import logging
import os
import queue
import secrets
import struct
import threading
import zlib
from collections.abc import Iterable, Iterator, Sequence
from typing import NamedTuple

logger = logging.getLogger("vllm.spark_ds41.kv_offload")

FILE_NAME = "kv_slots.bin"
MAGIC = b"DS41KVSL"
VERSION = 1
HEADER_BYTES = 4096
# magic, version, slots, slab bytes, seed, identity; then the CRC32 of those.
_HEADER = struct.Struct("<8sIIQI32s")
_CRC = struct.Struct("<I")
MAX_KEY_BYTES = 48
# CRC32 of the rest (seeded per file), key length, parent slot, generation, key hash,
# parent generation, key.
_RECORD = struct.Struct(f"<IIi4xQQQ{MAX_KEY_BYTES}s")
RECORD_BYTES = _RECORD.size
_EMPTY = bytes(RECORD_BYTES)


class SavedSlot(NamedTuple):
    generation: int
    slot: int
    key_hash64: int
    parent_slot: int
    parent_generation: int
    key: bytes


def files_state(paths: Iterable[str]) -> list[tuple[str, int, int]]:
    """Name, size and modification time of every file at or below ``paths``: what tells
    a replaced adapter or mounted source file from the one that wrote the blocks."""
    found: list[tuple[str, int, int]] = []

    def add(path: str) -> None:
        try:
            info = os.stat(path)
        except OSError:
            found.append((path, -1, -1))
        else:
            found.append((path, info.st_size, info.st_mtime_ns))

    for path in sorted(set(paths)):
        if not os.path.isdir(path):
            add(path)
            continue
        for folder, folders, names in os.walk(path, followlinks=True):
            folders[:] = sorted(name for name in folders if name != "__pycache__")
            for name in sorted(names):
                add(os.path.join(folder, name))
    return found


def identity_digest(profile: str, paths: Iterable[str]) -> bytes:
    """What the saved blocks depend on: the profile's digest and the files it mounts."""
    return hashlib.sha256(repr((profile, files_state(paths))).encode()).digest()


def _runs(records: list[tuple[int, bytes]]) -> Iterator[tuple[int, bytes]]:
    """The records of neighbouring slots joined, so a batch takes few system calls."""
    records.sort(key=lambda record: record[0])
    start = 0
    for end in range(1, len(records) + 1):
        if end == len(records) or records[end][0] != records[end - 1][0] + 1:
            yield records[start][0], b"".join(record for _, record in records[start:end])
            start = end


class SavedSlots:
    """The file. ``load`` once, then ``put``/``clear`` from the scheduler's thread; a
    thread of its own does the writing."""

    def __init__(
        self, path: str, *, num_slots: int, slab_bytes: int, identity: bytes
    ) -> None:
        self._path = path
        self._num_slots = int(num_slots)
        self._slab_bytes = int(slab_bytes)
        self._identity = bytes(identity)
        self._seed = 0
        self._fd = -1
        self._queue: queue.SimpleQueue[list[tuple[int, bytes]] | None] = (
            queue.SimpleQueue()
        )
        self._thread: threading.Thread | None = None
        # Held while the descriptor is used or closed.
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return self._fd >= 0

    def load(self) -> list[SavedSlot]:
        """Open the file and return its blocks, oldest first, at most one per key."""
        try:
            os.makedirs(os.path.dirname(self._path), exist_ok=True)
            self._fd = os.open(self._path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
            blocks = self._read()
        except OSError as error:
            self._give_up("cannot be opened", error)
            return []
        self._thread = threading.Thread(
            target=self._write_queued, name="kv-saved-slots", daemon=True
        )
        self._thread.start()
        return blocks

    def _read(self) -> list[SavedSlot]:
        reason = self._header_problem(os.pread(self._fd, HEADER_BYTES, 0))
        if reason is not None:
            logger.info("KV offload: starting empty, %s", reason)
            self._start_empty()
            return []
        size = self._num_slots * RECORD_BYTES
        chunks, done = [], 0
        while done < size:
            chunk = os.pread(self._fd, min(size - done, 1 << 24), HEADER_BYTES + done)
            if not chunk:
                break
            chunks.append(chunk)
            done += len(chunk)
        data = memoryview(b"".join(chunks))
        by_key: dict[bytes, SavedSlot] = {}
        damaged = 0
        stale: list[int] = []
        for slot in range(len(data) // RECORD_BYTES):
            raw = data[slot * RECORD_BYTES : (slot + 1) * RECORD_BYTES]
            crc, key_len, parent, gen, key_hash, parent_gen, key = _RECORD.unpack(raw)
            if gen == 0:
                continue
            if crc != zlib.crc32(raw[4:], self._seed) or not 0 < key_len <= MAX_KEY_BYTES:
                damaged += 1
                stale.append(slot)
                continue
            key = key[:key_len]
            # Two slots can claim one key when a power cut kept an old record.
            held = by_key.get(key)
            if held is None or held.generation < gen:
                if held is not None:
                    stale.append(held.slot)
                by_key[key] = SavedSlot(gen, slot, key_hash, parent, parent_gen, key)
            else:
                stale.append(slot)
        if stale:
            self.clear(stale)
        logger.info(
            "KV offload: %d blocks (%.1f GiB a node) kept from before the restart%s",
            len(by_key),
            len(by_key) * self._slab_bytes / 2**30,
            f"; {damaged} damaged records ignored" if damaged else "",
        )
        return sorted(by_key.values())

    def _header_problem(self, raw: bytes) -> str | None:
        if len(raw) < _HEADER.size + _CRC.size or not raw.startswith(MAGIC):
            return "no list of earlier blocks"
        fields = raw[: _HEADER.size]
        if _CRC.unpack_from(raw, _HEADER.size)[0] != zlib.crc32(fields):
            return "the list of earlier blocks is damaged"
        _, version, slots, slab, seed, identity = _HEADER.unpack(fields)
        if (version, slots, slab) != (VERSION, self._num_slots, self._slab_bytes):
            return "the earlier blocks have another layout"
        if identity != self._identity:
            return "the earlier blocks are from another build, model or setting"
        self._seed = seed
        return None

    def _start_empty(self) -> None:
        """A new seed fails the checksum of every earlier record, queued ones included."""
        self._seed = secrets.randbits(32)
        fields = _HEADER.pack(
            MAGIC, VERSION, self._num_slots, self._slab_bytes, self._seed, self._identity
        )
        header = fields + _CRC.pack(zlib.crc32(fields))
        os.ftruncate(self._fd, 0)
        os.pwrite(self._fd, header.ljust(HEADER_BYTES, b"\0"), 0)
        os.ftruncate(self._fd, HEADER_BYTES + self._num_slots * RECORD_BYTES)
        os.fsync(self._fd)

    def put(self, blocks: Sequence[SavedSlot]) -> None:
        if self._fd < 0:
            return
        records = []
        for block in blocks:
            if len(block.key) > MAX_KEY_BYTES:
                continue
            body = _RECORD.pack(
                0,
                len(block.key),
                block.parent_slot,
                block.generation,
                block.key_hash64,
                block.parent_generation,
                block.key,
            )[4:]
            records.append((block.slot, _CRC.pack(zlib.crc32(body, self._seed)) + body))
        if records:
            self._queue.put(records)

    def clear(self, slots: Iterable[int]) -> None:
        records = [(slot, _EMPTY) for slot in slots]
        if records and self._fd >= 0:
            self._queue.put(records)

    def reset(self) -> None:
        with self._lock:
            if self._fd < 0:
                return
            try:
                self._start_empty()
            except OSError as error:
                self._give_up("cannot be reset", error)

    def _write_queued(self) -> None:
        while (records := self._queue.get()) is not None:
            with self._lock:
                if self._fd < 0:
                    continue
                try:
                    for slot, run in _runs(records):
                        os.pwrite(self._fd, run, HEADER_BYTES + slot * RECORD_BYTES)
                except OSError as error:
                    self._give_up("cannot be written", error)

    def _give_up(self, what: str, error: OSError) -> None:
        """Serve on without the file, and remove it: it no longer matches the ring."""
        logger.warning(
            "KV offload: the list of saved blocks %s (%s: %s). Serving goes on; "
            "conversations will not survive a restart.",
            what,
            self._path,
            error,
        )
        fd, self._fd = self._fd, -1
        if fd >= 0:
            os.close(fd)
        try:
            os.unlink(self._path)
        except OSError:
            pass

    def close(self, timeout: float = 5.0) -> None:
        """Write what is queued and close. The blocks stay listed."""
        thread, self._thread = self._thread, None
        if thread is not None:
            self._queue.put(None)
            thread.join(timeout)
            if thread.is_alive():
                return
        with self._lock:
            fd, self._fd = self._fd, -1
            if fd >= 0:
                os.close(fd)
