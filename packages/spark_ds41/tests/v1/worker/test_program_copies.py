# SPDX-License-Identifier: Apache-2.0
"""The host's copies of loaded GPU programs, moved to a file."""

import os
import re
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
    child = subprocess.run([sys.executable, __file__], capture_output=True, text=True)
    print(child.stdout)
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
    _child()
