"""A buffer that stays must not keep a large block of PyTorch's from going back."""

import pytest
import torch

from spark_ds41.worker.mem_utils import before_lasting_buffer

MIB = 1 << 20


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("size", [1.6, 24])
def test_a_lasting_buffer_keeps_only_its_own_segment(first, size):
    """One Spark, 2027-01-02: a table of 1.6 MiB held 112 MiB after the start."""
    torch.cuda.empty_cache()
    before = torch.cuda.memory_reserved()
    block = torch.empty(112 * MIB, dtype=torch.uint8, device="cuda")
    del block
    if first:
        before_lasting_buffer()
    stays = torch.empty(int(size * MIB), dtype=torch.uint8, device="cuda")
    torch.cuda.empty_cache()
    held = (torch.cuda.memory_reserved() - before) / MIB
    del stays
    torch.cuda.empty_cache()
    assert held <= max(20, size) if first else held >= 112
