# SPDX-License-Identifier: Apache-2.0
"""Ranks with cold caches compile each kernel once between them (no GPU)."""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from spark_ds41.tilelang import kernel_share, prepare
from spark_ds41.tilelang.kernel_share import KernelShare


class _Store:
    """The part of torch's TCPStore the exchange uses."""

    def __init__(self) -> None:
        self.data: dict[str, bytes] = {}
        self._lock = threading.Lock()

    def add(self, key: str, amount: int) -> int:
        with self._lock:
            value = int(self.data.get(key, b"0")) + amount
            self.data[key] = str(value).encode()
            return value

    def set(self, key: str, value: bytes) -> None:
        with self._lock:
            self.data[key] = value

    def check(self, keys: list[str]) -> bool:
        with self._lock:
            return all(key in self.data for key in keys)

    def get(self, key: str) -> bytes:
        with self._lock:
            return self.data[key]

    def delete_key(self, key: str) -> bool:
        with self._lock:
            return self.data.pop(key, None) is not None


def test_every_startup_store_shares_compiles(monkeypatch):
    monkeypatch.setenv("TILELANG_SHARE_COMPILES", "0")
    monkeypatch.setattr(prepare, "_SHARE", None)
    store = _Store()
    prepare.share_compiles(store)
    try:
        share = prepare._SHARE
        assert share is not None
        share.begin("p", ["same"], str)
        assert share.claim(0)
        share.end()
        assert any(key.endswith("/entry") for key in store.data)
    finally:
        prepare.stop_sharing()
    assert prepare._SHARE is None
    assert not any(key.endswith("/entry") for key in store.data)


class _Pool(ThreadPoolExecutor):
    def __init__(self, workers, *, mp_context=None, max_tasks_per_child=None):
        super().__init__(workers)


class _Rank:
    """One rank's cache directory and its ``@tilelang.jit`` function. ``build`` stands for
    what the cache key holds and the call does not show."""

    func = SimpleNamespace(parse_args=lambda *args, **kw: (args, kw))

    def __init__(self, root: Path, build: str = "") -> None:
        self.root = root
        self.build = build
        self.compiled: list = []
        self.prepared: dict = {}

    def entry(self, key: str) -> str:
        return str(self.root / "kernels" / key)

    def binary(self, name) -> bytes:
        return f"binary {name} {self.build}".encode() * 50

    def _record_prepared_kernel(self, key, kernel) -> None:
        self.prepared[key] = kernel


def _compile(job):
    """What a compile process does: compute the key, look it up, else write the files."""
    rank = job.rank
    key = f"key{job.name}{rank.build}"
    path = Path(rank.entry(key))
    if not path.exists():
        time.sleep(0.002)
        rank.compiled.append(job.name)
        path.mkdir(parents=True)
        (path / "executable.so").write_bytes(rank.binary(job.name))
        (path / "params.json").write_text("{}")
    return key, False


def _load(rank, key):
    path = Path(rank.entry(key)) / "executable.so"
    return path.read_bytes() if path.exists() else None


@pytest.fixture
def start(monkeypatch, tmp_path):
    """Returns a function that prepares each rank's calls, all ranks at once, and checks
    that each has the kernels it would have compiled."""
    import concurrent.futures

    from tilelang import env as tl_env

    from spark_ds41 import cpu_lists
    from spark_ds41.worker import mem_utils

    monkeypatch.setattr(tl_env, "is_cache_enabled", lambda: True)
    monkeypatch.setattr(cpu_lists, "empty_cpu_lists", lambda: 0)
    monkeypatch.setattr(mem_utils, "reclaim_uma_memory", lambda **kw: None)
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", _Pool)
    monkeypatch.setattr(prepare, "available_memory_gib", lambda *a: 39.0)
    monkeypatch.setattr(prepare, "_compile_cpu_count", lambda: 4)
    monkeypatch.setattr(
        prepare,
        "_compile_job",
        lambda call, cache_dir: SimpleNamespace(
            module="m", attr="f", rank=call[0], name=call[1][0]
        ),
    )
    monkeypatch.setattr(prepare, "_compile_in_process", _compile)
    monkeypatch.setattr(prepare, "_load_by_key", _load)
    monkeypatch.setattr(kernel_share, "POLL_S", 0.01)
    monkeypatch.delenv("TILELANG_COMPILE_WORKERS", raising=False)

    def run(names, store, builds=None, roots=None):
        count = range(len(names))
        ranks = [
            _Rank(tmp_path / str(roots[n] if roots else n), builds[n] if builds else "")
            for n in count
        ]
        shares = [KernelShare(store) for _ in ranks]
        errors: list = []

        def prepare_rank(n):
            try:
                shares[n].begin("p", list(map(str, names[n])), ranks[n].entry)
                kernels = prepare._prepare_misses_in_processes(
                    [(ranks[n], (name,), {}) for name in names[n]], None, shares[n]
                )
                assert kernels == [ranks[n].binary(name) for name in names[n]]
                assert len(ranks[n].prepared) == len(names[n])
            except BaseException as exc:
                errors.append((n, exc))

        threads = [threading.Thread(target=prepare_rank, args=(n,)) for n in count]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(60)
            assert not thread.is_alive()
        assert not list(tmp_path.glob("*/kernels/.peer-*"))
        return ranks, shares, errors

    return run


def test_four_cold_ranks_compile_each_kernel_once(start):
    # Two kernels of each rank carry its number, as the RoCE kernels do.
    names = [[*range(100), f"r{n}a", f"r{n}b"] for n in range(4)]
    store = _Store()
    ranks, shares, errors = start(names, store)
    assert not errors
    compiled = [str(name) for rank in ranks for name in rank.compiled]
    assert sorted(compiled) == sorted({str(name) for row in names for name in row})
    assert all(rank.compiled for rank in ranks)
    assert sum(share.received for share in shares) == 3 * 100
    # After the rendezvous only the claims' counters stay.
    for share in shares:
        share.delete_published()
    assert not [key for key in store.data if key.endswith("/entry")]


def test_a_cold_rank_beside_warm_ones_compiles_all_itself(start):
    ranks, _, errors = start([list(range(40))], _Store())
    assert not errors and len(ranks[0].compiled) == 40


def test_a_kernel_with_another_key_is_compiled_here(start):
    """Another compiler on one node, or a kernel that depends on its rank unseen."""
    ranks, shares, errors = start(
        [list(range(30))] * 3, _Store(), builds=["", "", "other"]
    )
    assert not errors
    assert len(ranks[2].compiled) == 30
    assert shares[2].received == 0 and shares[2].differed > 0
    # What rank 2 claimed first is no use to the others, and they compile it too.
    assert {*ranks[0].compiled, *ranks[1].compiled} == set(range(30))


def test_ranks_with_one_cache_directory_compile_each_kernel_once(start):
    ranks, _, errors = start([list(range(40))] * 3, _Store(), roots=[0, 0, 0])
    assert not errors
    assert sorted(name for rank in ranks for name in rank.compiled) == list(range(40))


def test_a_rank_that_stops_after_its_claims_is_not_awaited_forever(start, monkeypatch):
    monkeypatch.setattr(kernel_share, "STALL_S", 0.2)
    store = _Store()
    gone = KernelShare(store)
    gone.begin("p", [str(n) for n in range(5)], str)
    assert all(gone.claim(n) for n in range(5))
    ranks, _, errors = start([list(range(20))], store)
    assert not errors and len(ranks[0].compiled) == 20


def test_a_failed_compile_releases_the_other_ranks(start, monkeypatch):
    def compile_or_fail(job):
        if job.rank.root.name == "0":
            raise RuntimeError("nvcc")
        return _compile(job)

    monkeypatch.setattr(prepare, "_compile_in_process", compile_or_fail)
    started = time.monotonic()
    ranks, _, errors = start([list(range(30))] * 2, _Store())
    # Rank 0 goes on to its threads; rank 1 has every kernel, long before STALL_S.
    assert [(n, str(exc)) for n, exc in errors] == [(0, "nvcc")]
    assert len(ranks[1].compiled) == 30
    assert time.monotonic() - started < 30


def test_a_store_that_fails_leaves_each_rank_to_itself(start):
    class Lost(_Store):
        def add(self, key, amount):
            raise RuntimeError("connection reset")

    ranks, _, errors = start([list(range(20))] * 2, Lost())
    assert not errors and [len(rank.compiled) for rank in ranks] == [20, 20]


def test_damaged_files_never_reach_the_cache(start):
    class Damaging(_Store):
        def set(self, key, value):
            super().set(key, value[:-20])

    ranks, shares, errors = start([list(range(20))] * 2, Damaging())
    assert not errors and [len(rank.compiled) for rank in ranks] == [20, 20]
    assert [share.received for share in shares] == [0, 0]


def _packed(tmp_path: Path) -> tuple[bytes, Path, _Rank]:
    source, here = _Rank(tmp_path / "source"), _Rank(tmp_path / "here")
    key, _ = _compile(SimpleNamespace(rank=source, name=1))
    return kernel_share.pack_entry(Path(source.entry(key)), key), here.root, here


def test_an_entry_appears_whole_or_not_at_all(tmp_path, monkeypatch):
    data, root, rank = _packed(tmp_path)

    def stop(staged, path):
        assert (Path(staged) / "executable.so").read_bytes() == rank.binary(1)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(os, "rename", stop)
        with pytest.raises(KeyboardInterrupt):
            kernel_share.install_entry(data, rank.entry)
    assert list((root / "kernels").iterdir()) == []
    assert kernel_share.install_entry(data, rank.entry) == "key1"
    assert _load(rank, "key1") == rank.binary(1)


def test_an_entry_another_process_installed_first_stays(tmp_path, monkeypatch):
    data, root, rank = _packed(tmp_path)
    rename = os.rename

    def lose(staged, path):
        Path(path).mkdir()
        (Path(path) / "executable.so").write_bytes(b"first")
        rename(staged, path)  # refused: the directory is there and not empty

    monkeypatch.setattr(os, "rename", lose)
    assert kernel_share.install_entry(data, rank.entry) == "key1"
    assert _load(rank, "key1") == b"first"
    assert [path.name for path in (root / "kernels").iterdir()] == ["key1"]


@pytest.mark.parametrize("limit", ["MAX_ENTRY_BYTES", "MAX_PUBLISHED_BYTES", "age"])
def test_what_is_not_sent_is_compiled_by_each_rank(tmp_path, monkeypatch, limit):
    monkeypatch.setattr(kernel_share, "POLL_S", 0.0)
    store, rank = _Store(), _Rank(tmp_path)
    here, there = KernelShare(store), KernelShare(store)
    for share in (here, there):
        share.begin("p", ["0"], rank.entry)
    assert here.claim(0) and not there.claim(0)
    assert there.arrived(idle=False) == []
    key, _ = _compile(SimpleNamespace(rank=rank, name=0))
    if limit == "age":  # the cache had it before this start
        os.utime(rank.entry(key), (1.0, 1.0))
    else:
        monkeypatch.setattr(kernel_share, limit, 64)
    here.finished(0, key)
    assert here.published_bytes == 1
    assert there.arrived(idle=False) == [0] and not there.awaited
    assert there.claim(0)


def test_an_entry_cannot_leave_the_cache(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for key in ("../../elsewhere", "..", ""):
        data = kernel_share.pack_entry(source, key)
        with pytest.raises(ValueError, match="not a cache key"):
            kernel_share.install_entry(data, lambda key: str(tmp_path / "cache" / key))
