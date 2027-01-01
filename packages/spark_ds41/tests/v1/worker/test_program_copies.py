# SPDX-License-Identifier: Apache-2.0
"""The host's copies of loaded GPU programs, moved to a file."""

import ctypes
import hashlib
import os
import subprocess
import sys

import pytest
import torch

DIRECTORY = os.environ.get("PROGRAM_COPIES_TEST_DIR", "/cache")


def _child() -> None:
    from spark_ds41.worker.program_copies import find_programs, move_programs_to_file

    gpu = torch.randn(64, 256, device="cuda")
    cpu, index = gpu.cpu(), torch.arange(0, 64, 3)

    def kernels():
        return [
            gpu.half() @ gpu.half().T,
            gpu.masked_fill(gpu > 0, 0),
            gpu.sort(-1)[0],
            gpu.index_select(0, index.cuda()),
        ]

    first = kernels()
    torch.cuda.synchronize()
    count, moved, freed = move_programs_to_file(DIRECTORY)
    print(f"{count} programs, {moved >> 20} MiB moved, {freed >> 20} MiB freed")
    assert count > 4 and moved > 100 << 20
    assert freed > moved * 0.9
    left = [end - start for start, end in find_programs() if end - start > 1 << 20]
    assert not left, left
    # The same kernels, others of the moved programs, and programs not loaded before.
    assert all(torch.equal(a, b) for a, b in zip(first, kernels()))
    assert torch.equal(gpu.long().masked_fill(gpu > 0, 3).cpu(), cpu.long().masked_fill(cpu > 0, 3))
    assert torch.equal(gpu.double().sort(-1)[0].cpu(), cpu.double().sort(-1)[0])
    assert torch.equal(gpu.int().index_select(0, index.cuda()).cpu(), cpu.int().index_select(0, index))
    assert torch.equal(gpu.gt(0).cumsum(-1).cpu(), cpu.gt(0).cumsum(-1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.skipif(not os.path.isdir(DIRECTORY), reason="needs a directory on a drive")
def test_kernels_start_from_programs_moved_to_a_file():
    environment = {**os.environ, "MALLOC_MMAP_THRESHOLD_": "1048576"}  # as in the cluster profile
    child = subprocess.run(
        [sys.executable, __file__], capture_output=True, text=True, env=environment
    )
    print(child.stdout)
    assert child.returncode == 0, child.stderr[-3000:]


def _leftover() -> None:
    from spark_ds41.worker.program_copies import find_programs, move_programs_to_file

    libc = ctypes.CDLL(None)
    libc.malloc.restype, libc.malloc.argtypes = ctypes.c_void_p, (ctypes.c_size_t,)
    assert libc.mallopt(-3, 2 << 20)  # from 2 MiB on, an allocation has pages of its own

    def program(size: int) -> bytes:
        header = bytearray(b"\x7fELF\x02\x01\x01\x41".ljust(64, b"\0"))
        header[18:20] = (190).to_bytes(2, "little")  # for CUDA
        header[40:48] = (size - 64).to_bytes(8, "little")
        header[58:62] = bytes([64, 0, 1, 0])  # one section header of 64 bytes, at the end
        return bytes(header) + os.urandom(size - 64)

    def put(size: int, before: int = 0) -> tuple[int, int]:
        at = libc.malloc(size + before) + before
        ctypes.memmove(at, program(size), size)
        return at, at + size

    def file_of(at: int) -> bool:
        with open("/proc/self/maps") as f:
            for line in f:
                first, last = (int(x, 16) for x in line.split()[0].split("-"))
                if first <= at < last:
                    return line.split()[4] != "0"
        raise AssertionError(hex(at))

    alone, behind_tables, leftover = put(3 << 20), put(4 << 20, 64 << 10), put(1 << 20)
    digest = lambda: hashlib.sha256(ctypes.string_at(behind_tables[0], 4 << 20)).digest()
    before = digest()  # kept bytes would be one more program
    assert sorted(find_programs()) == sorted([alone, behind_tables])
    count, moved, _ = move_programs_to_file(DIRECTORY)
    assert count == 2 and 6 << 20 < moved < 7 << 20
    assert file_of(alone[0] + (1 << 20)) and file_of(behind_tables[0] + (1 << 20))
    assert not file_of(leftover[0] + (1 << 19))  # somebody may be writing there
    assert not file_of(behind_tables[0] - (64 << 10))
    assert digest() == before


@pytest.mark.skipif(not os.path.isdir(DIRECTORY), reason="needs a directory on a drive")
def test_only_programs_with_pages_of_their_own_are_moved():
    """2027-01-01: a start on one Spark ended in an assertion of Python that cannot fail, 0.1 s
    after a second swap of 809 programs. They were what freed programs had left behind, and in 9
    of 18 starts somebody wrote to such a page around its swap."""
    child = subprocess.run(
        [sys.executable, __file__, "leftover"], capture_output=True, text=True
    )
    assert child.returncode == 0, child.stderr[-3000:]


@pytest.mark.parametrize("slots,folder,moves", [(100, True, 1), (100, False, 0), (0, True, 0)])
@pytest.mark.parametrize("world", [1, 2])
def test_ranks_that_read_experts_into_slots_move_their_copies(
    tmp_path, monkeypatch, slots, folder, moves, world
):
    from types import SimpleNamespace

    from spark_ds41 import cluster_features
    from spark_ds41.worker import mixin, program_copies

    config = cluster_features.ExpertOffloadConfig(
        global_slots=slots, cache_dir=str(tmp_path) if folder else None
    )
    monkeypatch.setattr(cluster_features, "get_expert_offload_config", lambda *_: config)
    calls = []
    monkeypatch.setattr(
        program_copies, "move_programs_to_file", lambda path: calls.append(path) or (3, 2, 1)
    )
    parallel = SimpleNamespace(tensor_parallel_size=world)
    mixin.move_program_copies(SimpleNamespace(parallel_config=parallel))
    assert calls == [str(tmp_path)] * moves


if __name__ == "__main__":
    _leftover() if sys.argv[1:] else _child()
