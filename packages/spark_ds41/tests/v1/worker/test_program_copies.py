# SPDX-License-Identifier: Apache-2.0
"""The host's copies of loaded GPU programs, moved to a file."""

import os
import re
import subprocess
import sys

import pytest
import torch

DIRECTORY = os.environ.get("PROGRAM_COPIES_TEST_DIR", "/cache")


def _anonymous_mib() -> int:
    with open("/proc/self/status") as f:
        return int(re.search(r"RssAnon:\s+(\d+)", f.read())[1]) // 1024


def _child() -> None:
    from spark_ds41.worker.program_copies import (
        find_images,
        find_programs,
        move_program_copies_to_file,
    )

    gpu = torch.randn(64, 256, device="cuda")
    cpu, index = gpu.cpu(), torch.arange(0, 64, 3)
    first = [gpu.half() @ gpu.half().T, gpu.masked_fill(gpu > 0, 0), gpu.sort(-1)[0]]
    first.append(gpu.index_select(0, index.cuda()))
    torch.cuda.synchronize()
    memory = os.open("/proc/self/mem", os.O_RDONLY)
    images = find_images(find_programs(memory), memory)
    print("images:", [round((end - start) / 2**20, 2) for start, end in images])
    assert images
    before = _anonymous_mib()
    count, moved = move_program_copies_to_file(DIRECTORY)
    freed = before - _anonymous_mib()
    assert count > 4 and moved > 100 << 20, (count, moved)
    # An image's allocation has pages that were never written.
    assert freed > (moved >> 20) * 0.8, (freed, moved >> 20)
    # Nothing is left to move, and the copies still read as programs.
    assert not [1 for a, b in find_programs(memory) if b - a > 1 << 20]
    # The same kernels, others of the moved programs, and programs not loaded before.
    again = [gpu.half() @ gpu.half().T, gpu.masked_fill(gpu > 0, 0), gpu.sort(-1)[0]]
    again.append(gpu.index_select(0, index.cuda()))
    assert all(torch.equal(a, b) for a, b in zip(first, again))
    assert torch.equal(gpu.long().masked_fill(gpu > 0, 3).cpu(), cpu.long().masked_fill(cpu > 0, 3))
    assert torch.equal(gpu.double().sort(-1)[1].cpu(), cpu.double().sort(-1)[1])
    assert torch.equal(gpu.int().index_select(0, index.cuda()).cpu(), cpu.int().index_select(0, index))
    assert torch.equal(gpu.gt(0).cumsum(-1).cpu(), cpu.gt(0).cumsum(-1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.skipif(not os.path.isdir(DIRECTORY), reason="needs a directory on a drive")
def test_kernels_start_from_programs_moved_to_a_file():
    child = subprocess.run([sys.executable, __file__], capture_output=True, text=True)
    print(child.stdout)
    assert child.returncode == 0, child.stderr[-3000:]


if __name__ == "__main__":
    _child()
