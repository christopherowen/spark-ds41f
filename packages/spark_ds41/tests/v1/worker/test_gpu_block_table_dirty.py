# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU BlockTables circular compressor ring, DCP slot mapping, tail clearing, and dirty-step elision seams."""

import pytest
import torch

from spark_ds41.model.compressor import CompressorRingManager
from vllm.platforms import current_platform
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.gpu.block_table import BlockTables, slot_mapping_mode

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="requires CUDA",
)


@pytest.mark.parametrize("cp_rank", range(4))
def test_dcp_slot_mapping_with_smaller_kernel_blocks(cp_rank: int):
    """DCP interleave is expressed in logical-block token coordinates."""
    device = torch.device("cuda")
    block_tables = BlockTables(
        block_sizes=[128],
        max_num_reqs=1,
        max_num_batched_tokens=1024,
        max_num_blocks_per_group=[2],
        device=device,
        cp_size=4,
        cp_rank=cp_rank,
        cp_interleave=128,
    )
    block_tables.append_block_ids(
        req_index=0,
        new_block_ids=([5, 9],),
        overwrite=True,
    )
    block_tables.apply_staged_writes()

    idx_mapping = torch.zeros(1, dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, 1024], dtype=torch.int32, device=device)
    positions = torch.arange(1024, dtype=torch.int64, device=device)
    actual = block_tables.compute_slot_mappings(
        idx_mapping,
        query_start_loc,
        positions,
        num_tokens_padded=1024,
    )[0]

    expected = torch.full((1024,), -1, dtype=torch.int64, device=device)
    first_start = cp_rank * 128
    second_start = 512 + first_start
    expected[first_start : first_start + 128] = torch.arange(
        5 * 128, 6 * 128, dtype=torch.int64, device=device
    )
    expected[second_start : second_start + 128] = torch.arange(
        9 * 128, 10 * 128, dtype=torch.int64, device=device
    )
    assert torch.equal(actual, expected)


def test_mixed_group_cp_slot_mapping():
    """Replicated draft and sharded target groups use independent CP geometry."""
    device = torch.device("cuda")
    block_tables = BlockTables(
        block_sizes=[128, 128],
        max_num_reqs=1,
        max_num_batched_tokens=1024,
        max_num_blocks_per_group=[2, 8],
        device=device,
        cp_size=4,
        cp_rank=1,
        cp_interleave=128,
        dcp_sharded=[True, False],
    )
    block_tables.append_block_ids(
        req_index=0,
        new_block_ids=([5, 9], list(range(20, 28))),
        overwrite=True,
    )
    block_tables.apply_staged_writes()

    idx_mapping = torch.zeros(1, dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, 1024], dtype=torch.int32, device=device)
    positions = torch.arange(1024, dtype=torch.int64, device=device)
    actual = block_tables.compute_slot_mappings(
        idx_mapping,
        query_start_loc,
        positions,
        num_tokens_padded=1024,
    )

    expected_sharded = torch.full((1024,), -1, dtype=torch.int64, device=device)
    expected_sharded[128:256] = torch.arange(
        5 * 128, 6 * 128, dtype=torch.int64, device=device
    )
    expected_sharded[640:768] = torch.arange(
        9 * 128, 10 * 128, dtype=torch.int64, device=device
    )
    expected_replicated = torch.cat(
        [
            torch.arange(block_id * 128, (block_id + 1) * 128, device=device)
            for block_id in range(20, 28)
        ]
    )

    assert torch.equal(actual[0], expected_sharded)
    assert torch.equal(actual[1], expected_replicated)


def test_group_cp_sizes_rebuilt_with_layout_tensors():
    """CuMem wake-up must restore per-group CP and circular ring flags."""
    device = torch.device("cuda")
    block_tables = BlockTables(
        block_sizes=[128, 8],
        max_num_reqs=1,
        max_num_batched_tokens=16,
        max_num_blocks_per_group=[1, 1],
        device=device,
        cp_size=4,
        cp_rank=1,
        cp_interleave=128,
        dcp_sharded=[True, False],
        slot_mapping_circular=[False, True],
    )
    block_tables.dcp_sharded.fill_(False)
    block_tables.slot_mapping_circular.fill_(False)

    block_tables.init_block_table_layout_tensors()

    assert block_tables.dcp_sharded.tolist() == [True, False]
    assert block_tables.slot_mapping_circular.tolist() == [False, True]


def test_gather_block_tables_clears_shortened_row_tail():
    """A shortened request row must not retain block ids from its prior owner."""
    device = torch.device("cuda")
    block_tables = BlockTables(
        block_sizes=[16],
        max_num_reqs=1,
        max_num_batched_tokens=16,
        max_num_blocks_per_group=[4],
        device=device,
    )
    idx_mapping = torch.zeros(1, dtype=torch.int32, device=device)
    block_tables.append_block_ids(
        req_index=0,
        new_block_ids=([7, 8, 9],),
        overwrite=True,
    )
    block_tables.apply_staged_writes()
    block_tables.gather_block_tables(idx_mapping, num_reqs_padded=1)
    block_tables.append_block_ids(
        req_index=0,
        new_block_ids=([11],),
        overwrite=True,
    )
    block_tables.apply_staged_writes()

    gathered = block_tables.gather_block_tables(idx_mapping, num_reqs_padded=1)[0]
    torch.accelerator.synchronize()

    assert gathered[0, 0].item() == 11
    assert (gathered[0, 1:] == 0).all()


def test_block_tables_circular_group_maps_positions_into_its_ring():
    """A circular-buffer group holds one block per request as a ring. With the
    runner's per-spec settings, every position maps into that block at position
    modulo the block size; a request without a ring block and padding tokens map
    to padding, and positional groups are unchanged."""
    device = torch.device("cuda")
    layers = (
        FullAttentionManager.layer_config(
            AttentionSpec(
                block_size=16, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
            )
        ),
        CompressorRingManager.layer_config(
            AttentionSpec(
                block_size=8,
                num_kv_heads=1,
                head_size=1024,
                head_size_v=0,
                dtype=torch.float32,
            )
        ),
    )
    enabled, circular = zip(*(slot_mapping_mode(layer) for layer in layers))
    block_tables = BlockTables(
        block_sizes=[layer.spec.block_size for layer in layers],
        max_num_reqs=2,
        max_num_batched_tokens=64,
        max_num_blocks_per_group=[4, 1],
        device=device,
        slot_mapping_enabled=list(enabled),
        slot_mapping_circular=list(circular),
    )
    block_tables.append_block_ids(
        req_index=0, new_block_ids=([3, 4, 5], [9]), overwrite=True
    )
    block_tables.append_block_ids(req_index=1, new_block_ids=([6], []), overwrite=True)
    block_tables.apply_staged_writes()

    positions = list(range(3, 40)) + [5, 6]
    idx_mapping = torch.tensor([0, 1], dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, 37, 39], dtype=torch.int32, device=device)
    slot_mappings = block_tables.compute_slot_mappings(
        idx_mapping,
        query_start_loc,
        torch.tensor(positions + [0, 0], dtype=torch.int64, device=device),
        num_tokens_padded=len(positions) + 2,
    )
    torch.accelerator.synchronize()

    ring = [9 * 8 + p % 8 for p in positions[:37]]
    assert slot_mappings[1].tolist() == ring + [-1] * 4
    paged = [[3, 4, 5][p // 16] * 16 + p % 16 for p in positions[:37]]
    assert slot_mappings[0].tolist() == paged + [6 * 16 + 5, 6 * 16 + 6, -1, -1]


def test_block_tables_apply_staged_writes_skips_clean_decode_steps(monkeypatch):
    """Non-allocating decode steps (overwrite=False, empty block_ids) skip UVA/GPU writes."""
    device = torch.device("cuda")
    block_tables = BlockTables(
        block_sizes=[16, 32],
        max_num_reqs=4,
        max_num_batched_tokens=64,
        max_num_blocks_per_group=[8, 8],
        device=device,
    )
    block_tables.append_block_ids(
        req_index=0,
        new_block_ids=([1, 2], [3]),
        overwrite=True,
    )
    assert block_tables._dirty
    block_tables.apply_staged_writes()
    assert not block_tables._dirty

    # Append empty block lists as on a normal decode step that allocates no new blocks.
    block_tables.append_block_ids(
        req_index=0,
        new_block_ids=([], []),
        overwrite=False,
    )
    assert not block_tables._dirty

    monkeypatch.setattr(
        block_tables.fused_writer,
        "apply",
        lambda *a, **kw: pytest.fail("clean decode step must skip fused_writer.apply"),
    )
    monkeypatch.setattr(
        block_tables.num_blocks,
        "copy_to_uva",
        lambda *a, **kw: pytest.fail(
            "clean decode step must skip num_blocks.copy_to_uva"
        ),
    )
    block_tables.apply_staged_writes()


def test_block_tables_apply_staged_writes_applies_writes_staged_on_a_table():
    """The skip covers only a step with nothing staged: a write staged on a table
    directly, outside append_block_ids, still lands on the next apply."""
    device = torch.device("cuda")
    block_tables = BlockTables(
        block_sizes=[16, 32],
        max_num_reqs=4,
        max_num_batched_tokens=64,
        max_num_blocks_per_group=[8, 8],
        device=device,
    )
    block_tables.block_tables[1].stage_write(2, 3, [7, 8])
    assert not block_tables._dirty
    block_tables.apply_staged_writes()
    torch.accelerator.synchronize()
    assert block_tables.block_tables[1].gpu[2, 3:5].tolist() == [7, 8]
    assert not block_tables.block_tables[1]._staged_write_indices


def test_gather_block_tables_multi_group_dirty_row_watermark():
    """Multi-group dst_ptrs (19 KV groups as in DeepSeek-V4.1) must track and clear
    dirty padded rows across repeated gathers without Tensor.__eq__ ambiguity."""
    from spark_ds41.sampling import tilelang_inputs

    device = torch.device("cuda")
    block_sizes = [128] * 7 + [256] + [32] * 3 + [128] * 8
    max_blocks = [4] * len(block_sizes)
    block_tables = BlockTables(
        block_sizes=block_sizes,
        max_num_reqs=8,
        max_num_batched_tokens=256,
        max_num_blocks_per_group=max_blocks,
        device=device,
    )
    for req_idx in range(4):
        block_tables.append_block_ids(
            req_index=req_idx,
            new_block_ids=tuple([req_idx * 10 + g + 1, req_idx * 10 + g + 2] for g in range(len(block_sizes))),
            overwrite=True,
        )
    block_tables.apply_staged_writes()

    # Step 1: 4 live requests padded to 8 rows.
    idx4 = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)
    g1 = block_tables.gather_block_tables(idx4, num_reqs_padded=8)
    torch.accelerator.synchronize()
    assert len(g1) == 19
    assert g1[0][3, 0].item() == 31
    assert (g1[0][4:8] == 0).all()

    # Step 2: shrink to 1 live request padded to 8 rows; rows 1..3 must be zeroed.
    idx1 = torch.tensor([2], dtype=torch.int32, device=device)
    g2 = block_tables.gather_block_tables(idx1, num_reqs_padded=8)
    torch.accelerator.synchronize()
    assert g2[0][0, 0].item() == 21
    assert (g2[0][1:8] == 0).all()
    assert (g2[18][1:8] == 0).all()

    # Step 3: steady 1 live request padded to 8 rows + explicit invalidation.
    g3 = block_tables.gather_block_tables(idx1, num_reqs_padded=8)
    torch.accelerator.synchronize()
    assert g3[0][0, 0].item() == 21
    assert (g3[0][1:8] == 0).all()
    tilelang_inputs.invalidate_gather_block_tables(block_tables.input_block_table_ptrs)
    g4 = block_tables.gather_block_tables(idx1, num_reqs_padded=8)
    torch.accelerator.synchronize()
    assert g4[0][0, 0].item() == 21
