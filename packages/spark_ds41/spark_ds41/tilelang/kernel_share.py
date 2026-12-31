# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ranks with cold kernel caches compile each kernel once between them.

The ranks declare the same calls, but for the few kernels that carry their rank, and
each compiled all of them. Here a rank claims a call in the distributed store before it
submits it to a compile process, and publishes the files TileLang cached for it. A rank
that finds a call claimed goes on to the next one, and puts the published files into its
own cache when they arrive.

The files are an offer, nothing more. Every call still goes through this rank's own
compile process, which traces it, computes its cache key and looks that key up: files of
another key (a kernel that depends on its rank unseen, another compiler) are not found
there, and the kernel is compiled here. So are calls whose files do not arrive: their
rank could not send them, or nothing was finished anywhere for ``STALL_S``.

There is no lock to leave behind. A claim is a counter in the store of this one start,
and an entry appears in the cache by one rename, whole.
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import os
import shutil
import tarfile
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

POLL_S = 0.5
STALL_S = 60.0
# A larger value would go to the store in a message near its limit of 8 MiB.
MAX_ENTRY_BYTES = 4 * 2**20
# Rank 0's process holds what all ranks publish until they have prepared.
MAX_PUBLISHED_BYTES = 256 * 2**20
_REFUSED = b"-"


def pack_entry(path: Path, key: str) -> bytes:
    """The cache entry ``key`` at ``path`` as one value of the store."""
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as tar:
        tar.add(path, arcname=".")
    return key.encode() + b"\n" + gzip.compress(archive.getvalue(), 1)


def install_entry(data: bytes, entry_path: Callable[[str], str]) -> str:
    """Put a packed entry into this rank's cache, whole or not at all; return its key.
    An entry the cache already has stays as it is."""
    name, _, packed = data.partition(b"\n")
    key = name.decode()
    if not key or key.startswith(".") or Path(key).name != key:
        raise ValueError(f"not a cache key: {key!r}")
    path = Path(entry_path(key))
    if path.exists():
        return key
    archive = gzip.decompress(packed)  # all of it, so its checksum is checked
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = tempfile.mkdtemp(prefix=".peer-", dir=path.parent)
    try:
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
            tar.extractall(staged, filter="data")
        os.chmod(staged, 0o755)  # mkdtemp's 0700 would hide it from the host's user
        try:
            os.rename(staged, path)
        except OSError:
            if not path.exists():  # else another process was first
                raise
    finally:
        shutil.rmtree(staged, ignore_errors=True)
    return key


class KernelShare:
    """This rank's side of the exchange, over the store of the startup heartbeat."""

    def __init__(self, store: Any) -> None:
        self._store = store
        self._published: list[str] = []
        self.published_bytes = 0
        self.begin("", [], str)

    def begin(
        self,
        provenance: str,
        signatures: list[str | None],
        entry_path: Callable[[str], str],
    ) -> None:
        """Start on a list of missing calls. A call without a signature stays here."""
        self._names = [
            None
            if signature is None
            else "vllm/startup/kernel/"
            + hashlib.sha256(f"{provenance}\0{signature}".encode()).hexdigest()
            for signature in signatures
        ]
        self._entry_path = entry_path
        self._began = time.time() - 1.0  # a file's time is coarser than this clock
        self._owed: set[int] = set()  # claimed, not yet published
        self.awaited: set[int] = set()
        self._here: set[int] = set()  # awaited before, now this rank's to prepare
        self._installed: dict[int, str] = {}
        self.received = 0  # calls whose key was that of the files another rank sent
        self.differed = 0  # calls whose key was not
        self._moved = time.monotonic()
        self._polled = 0.0

    def claim(self, index: int) -> bool:
        """Whether call ``index`` is this rank's to submit now; otherwise it is awaited."""
        name = self._names[index]
        if name is None or index in self._here:
            return True
        try:
            first = self._store.add(f"{name}/claims", 1) == 1
        except Exception:
            return True
        (self._owed if first else self.awaited).add(index)
        return first

    def finished(self, index: int, key: str) -> None:
        """Call ``index`` is loaded here, under ``key``. Send its files if they are owed."""
        self._moved = time.monotonic()
        if index in self._installed:
            if self._installed[index] == key:
                self.received += 1
            else:
                self.differed += 1
        if index not in self._owed:
            return
        data = _REFUSED
        with contextlib.suppress(Exception):
            path = Path(self._entry_path(key))
            # An older entry was not compiled now, and the other ranks may well have it.
            if path.stat().st_mtime >= self._began:
                data = pack_entry(path, key)
        if (
            len(data) > MAX_ENTRY_BYTES
            or self.published_bytes + len(data) > MAX_PUBLISHED_BYTES
        ):
            data = _REFUSED
        self._send(index, data)

    def _send(self, index: int, data: bytes) -> None:
        self._owed.discard(index)
        name = f"{self._names[index]}/entry"
        with contextlib.suppress(Exception):
            self._store.set(name, data)
            self._published.append(name)
            self.published_bytes += len(data)

    def arrived(self, idle: bool) -> list[int]:
        """The awaited calls to submit now: their files are in this rank's cache, or will
        not come. Waits a moment if there are none and the caller is ``idle``."""
        now = time.monotonic()
        ready: list[int] = []
        if self.awaited and now - self._polled >= POLL_S:
            self._polled = now
            for index in sorted(self.awaited):
                name = f"{self._names[index]}/entry"
                try:
                    # ``get`` would wait for the key and hold up the heartbeat.
                    if not self._store.check([name]):
                        continue
                    data = self._store.get(name)
                    if data != _REFUSED:
                        self._installed[index] = install_entry(data, self._entry_path)
                except Exception:
                    pass  # this rank compiles it
                ready.append(index)
            if ready:
                self._moved = now
            elif now - self._moved > STALL_S:
                ready = sorted(self.awaited)
            self.awaited.difference_update(ready)
            self._here.update(ready)
        if idle and self.awaited and not ready:
            time.sleep(min(0.05, POLL_S))
        return ready

    def end(self) -> None:
        """Release the ranks that await a call this rank claimed and did not finish."""
        for index in list(self._owed):
            self._send(index, _REFUSED)

    def delete_published(self) -> None:
        """Free this rank's entries. Only after a rendezvous: no rank awaits one then."""
        for name in self._published:
            with contextlib.suppress(Exception):
                self._store.delete_key(name)
        self._published.clear()
