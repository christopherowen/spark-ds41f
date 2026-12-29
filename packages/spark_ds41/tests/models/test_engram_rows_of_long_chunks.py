# SPDX-License-Identifier: Apache-2.0
"""The worker reads the Engram rows of a prompt's next chunk ahead. It has to expect the chunk
that the scheduler takes, also where the last one takes the rest of the prompt along."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from spark_ds41.cluster_features import get_chunk_sizes
from spark_ds41.model.model_state import DeepseekV41ModelState
from spark_ds41.scheduler.long_chunks import LongChunks
from spark_ds41.tilelang import engram_hash

pytestmark = pytest.mark.cpu_test

USUAL, LONG, DECODES = 8192, 12288, 48


def _config(budget: int):
    return SimpleNamespace(
        max_decode_rows=DECODES,
        additional_config={
            "expert_offload": {"global_slots": 5848, "prefill_memory_slots": 563}
        },
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=budget,
            long_prefill_token_threshold=USUAL,
            align_prefill_chunks=True,
        ),
    )


def _model(budget: int, read: list[int]):
    rows = SimpleNamespace(check_early=False, prefetch=lambda ids: read.append(len(ids)))
    engrams = [
        SimpleNamespace(
            layer_hash_index=i,
            embed_tokens=SimpleNamespace(column_mask=0xFFFFFF, disk_rows=rows),
        )
        for i in range(2)
    ]
    geometry = engram_hash.build_geometry(
        layer_ids=(1, 14), base_table_size=19, compressed_vocab_size=32
    )
    return SimpleNamespace(
        start_layer=0,
        end_layer=2,
        layers=[SimpleNamespace(engram=engram) for engram in engrams],
        engram_hash=SimpleNamespace(
            layout=SimpleNamespace(
                geometry=geometry, token_map=np.arange(32, dtype=np.int32)
            )
        ),
        engram_layout=SimpleNamespace(caps=(SimpleNamespace(max_tokens=budget),)),
    )


@pytest.mark.parametrize("cached", [0, 3000])
@pytest.mark.parametrize("alone", [True, False])
@pytest.mark.parametrize("budget", [LONG + DECODES, USUAL + DECODES])
@pytest.mark.parametrize(
    "tokens", [5000, 8192, 8193, 12288, 12289, 16384, 17000, 20480, 20481, 30000]
)
def test_the_rows_of_the_next_chunk_are_read_ahead(tokens, budget, alone, cached):
    config = _config(budget)
    sizes = get_chunk_sizes(config)
    assert sizes.long == (LONG if budget > LONG else 0)
    chunks = LongChunks(sizes)
    chunks.longest = sizes.long if alone else 0

    def scheduled(done: int) -> int:
        left = tokens - done
        long = chunks.chunk(done, min(left, chunks.threshold or left), USUAL)
        return long if long is not None else min(left, USUAL - done % USUAL)

    read: list[int] = []
    model = _model(budget, read)
    prompt = np.arange(tokens, dtype=np.int32) % 32
    state = DeepseekV41ModelState.__new__(DeepseekV41ModelState)
    state.vllm_config = config
    state.max_num_tokens = budget
    state.disk_engram_models = (model,)
    state._prefill_tokens = {"r0": prompt}
    state._host_engram_hash = None
    state._prefetched_engram_ids = None
    state._live_requests = {"r0"} if alone else {"r0", "r1"}

    done = cached
    state._prefetch_chunk0_engram(prompt, done)
    if sizes.long:  # the step's budget is more than a chunk
        assert read == [scheduled(done)]
    while done < tokens:
        rows = scheduled(done)
        read.clear()
        batch = SimpleNamespace(
            has_prefill=True,
            req_ids=["r0"],
            is_prefilling_np=np.array([True]),
            num_scheduled_tokens=np.array([rows]),
            num_computed_prefill_tokens_np=np.array([done]),
            num_draft_tokens_per_req=None,
        )
        prefetch = state._make_engram_prefetch(model, batch)
        done += rows
        follows = state._long_chunk_follows(done, tokens - done)
        if done == tokens:
            assert prefetch is None and not follows
        else:
            prefetch()
            assert read == [scheduled(done)] * 2  # both layers with a table
            assert state._prefetched_engram_ids[0][1] == scheduled(done)
            assert follows == (scheduled(done) > USUAL)  # the slots make room for its rows
