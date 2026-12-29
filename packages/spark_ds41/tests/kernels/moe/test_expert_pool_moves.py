# SPDX-License-Identifier: Apache-2.0
"""A prompt's scratch pushes experts to other slots while the drive reads new ones."""

from pathlib import Path

import numpy as np
import pytest
import torch

from spark_ds41.expert_slots.cache import (
    ExpertPackMeta,
    GlobalExpertSlotPool,
    pack_layer_experts,
)
from tests.kernels.moe.test_deepseek_v41_expert_slots import _make_random_weights

EXPERTS, SLOTS, LENT = 64, 96, 16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("full", [True, False])
def test_what_is_read_after_the_moves_stays(tmp_path: Path, full: bool):
    """The moves wait on the main stream behind other work; the copies of what the drive reads
    have a stream of their own, and one may go to a slot that a move is still to fill."""
    from spark_ds41.tilelang import linear, moe

    topk, hidden, inter = 4, 1024, 512
    ref_plan = moe.MoeExpertsV41Plan(EXPERTS, topk, hidden, inter, narrow_codes=False, slot_map=False)
    plan = moe.MoeExpertsV41Plan(
        EXPERTS, topk, hidden, inter, num_slots=SLOTS, narrow_codes=False, slot_map=True
    )
    ref_plan.declare_kernels()
    plan.declare_kernels()
    meta, refs, packs = ExpertPackMeta.from_plan(plan), [], []
    for layer in range(2):
        raw = _make_random_weights(EXPERTS, hidden, inter, seed=9500 + layer)
        refs.append(ref_plan.prepare_weights(*raw))
        packs.append(
            pack_layer_experts(tmp_path / f"l{layer}.bin", meta, *plan.prepare_weights(*raw))
        )
    pool = GlobalExpertSlotPool(
        meta, total_slots=SLOTS, slot_memory="device", prefill_scratch_in_slots=True
    )
    views = [pool.register_layer(meta=meta, pack_path=path) for path in packs]
    pool.finalize_allocation()

    def read(layer: int, experts: range | list[int], keep: set[int]) -> dict[int, int]:
        chosen, slots = pool.allocate_slots(
            layer, list(experts), protected_slots=keep, is_prefill=True, stream_synced=True,
            tick=pool.step_tick(is_prefill=True),
        )
        file = views[layer]._ensure_file_registered()
        pool._mod.submit_pool_reads(
            pool._reader,
            np.full(len(chosen), file, dtype=np.int32).tobytes(),
            np.asarray(chosen, dtype=np.int32).tobytes(),
            np.asarray(slots, dtype=np.int32).tobytes(),
            False,
        )
        pool._w2_pending = True
        pool.wait_all_pending()
        return dict(zip(chosen, slots))

    def holds(layer: int, experts: list[int]) -> bool:
        ids = torch.tensor([experts], dtype=torch.int32, device="cuda")
        x = linear.cast_mxfp8(torch.ones(1, hidden, dtype=torch.bfloat16, device="cuda"))
        weights = torch.full((1, topk), 1.0 / topk, device="cuda")
        got, want = (
            torch.empty(1, hidden, dtype=torch.bfloat16, device="cuda") for _ in range(2)
        )
        shared = torch.zeros(1, hidden, dtype=torch.bfloat16, device="cuda")
        misses = views[layer].misses
        views[layer].run(plan, x, ids, weights, got, shared=shared)
        assert views[layer].misses == misses
        ref_plan.run(x, ids, weights, refs[layer], want, shared=shared)
        torch.cuda.synchronize()
        return torch.equal(got, want)

    try:
        if full:
            read(0, range(EXPERTS), set())
            read(1, range(SLOTS - EXPERTS), set())
        else:
            read(1, range(topk), set())
        torch.cuda.synchronize()
        first = SLOTS - LENT
        pool.slot_score[:first] = 0.0
        pool.slot_score[first:] = 2.0  # worth more than what the first slots hold
        owners = list(zip(pool.slot_owner_layer.tolist(), pool.slot_owner_expert.tolist()))
        free = len(pool._free_slots)

        work = torch.randn(4096, 4096, device="cuda")
        for _ in range(60):
            work @ work
        pool.borrow_scratch(LENT * meta.w13_tiles_slot_bytes)
        assert not torch.cuda.current_stream().query()  # the moves are still to come
        now = list(zip(pool.slot_owner_layer.tolist(), pool.slot_owner_expert.tolist()))
        moved = [s for s in range(first) if now[s] != owners[s]]
        if full:
            assert sorted(now[s] for s in moved) == sorted(owners[first:])
            slots = set(moved[:topk])
            new = list(range(EXPERTS - topk, EXPERTS))
            got = read(1, new, set(range(first)) - slots)
            assert set(got.values()) == slots
        else:
            assert not moved and len(pool._free_slots) == free - LENT  # nothing to move
            new = list(range(topk, first))[:EXPERTS - topk]
            assert len(read(1, new, set())) == len(new)
        torch.cuda.synchronize()
        there = [now[s] for s in moved[topk:]] + [(1, expert) for expert in new]
        for layer in range(2):
            experts = [expert for on, expert in there if on == layer]
            for i in range(0, len(experts) - topk + 1, topk):
                assert holds(layer, experts[i : i + topk]), (layer, experts[i : i + topk])
    finally:
        pool.close()
