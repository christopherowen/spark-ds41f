"""A small buffer that stays must not keep a large block of PyTorch's from going back."""

import pytest
import torch

from spark_ds41.expert_slots.cache import alloc_device_aligned

MIB = 1 << 20


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("size", [1.6, 24])
@pytest.mark.parametrize("own", [False, True])
def test_a_lasting_buffer_holds_only_itself(own, size):
    """One Spark, 2027-01-02: a table of 1.6 MiB, made while another buffer used a part of the
    same block, held its 112 MiB for good."""
    torch.cuda.empty_cache()
    before = torch.cuda.memory_reserved()
    block = torch.empty(112 * MIB, dtype=torch.uint8, device="cuda")
    del block
    passing = torch.empty(40 * MIB, dtype=torch.uint8, device="cuda")
    torch.cuda.empty_cache()  # does not help: the block is in use
    n = int(size * MIB)
    stays = alloc_device_aligned((n,)) if own else torch.empty(n, dtype=torch.uint8, device="cuda")
    del passing
    torch.cuda.empty_cache()
    held = (torch.cuda.memory_reserved() - before) / MIB
    stays.fill_(1)
    assert int(stays.sum(dtype=torch.int64)) == n
    assert held == (0 if own else 112)
