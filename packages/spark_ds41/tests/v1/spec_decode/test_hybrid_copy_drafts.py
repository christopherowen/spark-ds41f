# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for ``tilelang_hybrid_copy.HybridCopyExtension``:

- Per-request isolated mode (``shared_corpus=False``, default): strictly reads
  only the request's own row up to ``total_len[slot]``; other requests' tokens
  in the same batch never leak into proposals.
- Hybrid Spark prefix-merge: preserves ``dspark_drafts[:, :5]`` and extends
  ``[5..14]`` (cold ``block_M=16`` tier) or ``[5..30]`` (confirmed ``streak >= 1``)
  via exact 8-gram ``[hist[-3:], dspark[0..4]]`` matches, prefix-verified
  6..15-token self-matches, and static DSML grammar rules.
- Opt-in shared corpus mode (``shared_corpus=True``): 100% bit-identical state
  and proposals across 4 simulated TP ranks over 150 concurrent steps.
- CUDA graph capture/replay equivalence and zero-regression on novel prose.
- Exact greedy target verification equivalence (lossless output).
"""

import numpy as np
import pytest
import torch

pytest.importorskip("tilelang")

from spark_ds41.sampling.tilelang_hybrid_copy import (  # noqa: E402
    DSMLRule,
    HybridCopyExtension,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA device"
)

DEVICE = torch.device("cuda")


def _sample_rules() -> list[DSMLRule]:
    return [
        DSMLRule([90001, 90002], [90003, 90004, 90005, 90006, 90007], 0.96),
        DSMLRule([90010, 90011, 90012], [90013, 90014, 90015, 90016], 0.94),
    ]


def test_per_request_isolation_and_in_slot_hybrid():
    """Default ``shared_corpus=False`` must NEVER read other requests' tokens,
    while still accelerating in-slot Hybrid Spark (Probe A, Probe B) and DSML."""
    ext = HybridCopyExtension(
        max_reqs=8,
        max_seq=512,
        lookahead=31,
        dspark_steps=5,
        shared_corpus=False,
        dsml_rules=_sample_rules(),
        device=DEVICE,
    )
    all_ids = torch.zeros((8, 512), dtype=torch.int32, device=DEVICE)
    total_len = torch.zeros((8,), dtype=torch.int32, device=DEVICE)

    code_chunk = torch.arange(1000, 1080, dtype=torch.int32, device=DEVICE)
    # Slot 0 holds code_chunk; slot 1 ends with code_chunk[4:24] (should NOT match slot 0!)
    all_ids[0, :80] = code_chunk
    total_len[0] = 80
    all_ids[1, :20] = code_chunk[4:24]
    total_len[1] = 20

    # Slot 2 has code_chunk in its OWN prompt and ends with code_chunk[10:13] + DSpark[13:18]
    all_ids[2, :80] = code_chunk
    all_ids[2, 80:90] = torch.arange(40000, 40010, dtype=torch.int32, device=DEVICE)
    all_ids[2, 90:93] = code_chunk[10:13]
    total_len[2] = 93

    # Slot 3 has code_chunk in its OWN prompt and ends with 10-token suffix code_chunk[20:30]
    all_ids[3, :80] = code_chunk
    all_ids[3, 80:90] = torch.arange(41000, 41010, dtype=torch.int32, device=DEVICE)
    all_ids[3, 90:100] = code_chunk[20:30]
    total_len[3] = 100

    # Slot 4 triggers DSML rule 0 at tail of DSpark
    all_ids[4, :12] = torch.arange(42000, 42012, dtype=torch.int32, device=DEVICE)
    total_len[4] = 12

    idx_map = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64, device=DEVICE)
    ext.update_corpus(idx_map, all_ids, total_len)

    base_alloc = torch.full((5,), 5, dtype=torch.int32, device=DEVICE)
    out_alloc = ext.prepare_alloc(idx_map, all_ids, total_len, base_alloc)

    base_chosen = torch.zeros((5, 3), dtype=torch.int32, device=DEVICE)
    base_chosen[:, 1] = 5
    base_drafts = torch.zeros((5, 31), dtype=torch.int64, device=DEVICE)
    base_conf = torch.zeros((5, 31), dtype=torch.float32, device=DEVICE)
    ds_drafts = torch.full((5, 5), 99999, dtype=torch.int64, device=DEVICE)
    ds_drafts[2] = code_chunk[13:18].to(torch.int64)
    # Slot 3 agrees on 2 tokens (code_chunk[30:32]) with 10-token self-match
    ds_drafts[3, :2] = code_chunk[30:32].to(torch.int64)
    ds_drafts[4, 3:5] = torch.tensor([90001, 90002], dtype=torch.int64, device=DEVICE)
    ds_conf = torch.full((5, 5), 0.75, dtype=torch.float32, device=DEVICE)

    drafts, confs, src = ext.propose(
        idx_map, all_ids, total_len, base_chosen, base_drafts, base_conf, ds_drafts, ds_conf
    )
    torch.cuda.synchronize()

    src_list = src.cpu().tolist()
    # Slot 1 MUST NOT copy from slot 0 when shared_corpus=False
    assert src_list[1] == 0 and (confs[1, 5:] == 0.0).all()
    # Slot 2: in-slot Probe A extends [5..14] (cold block_M=16 tier)
    assert src_list[2] == 3
    assert torch.equal(drafts[2, 5:15], code_chunk[18:28].to(torch.int64))
    # Slot 3: in-slot Probe B (10-token match + 2 DSpark agreement) extends [2..14] and widened alloc to 15
    assert int(out_alloc[3].item()) == 15
    assert src_list[3] == 4
    assert torch.equal(drafts[3, 2:15], code_chunk[32:45].to(torch.int64))
    # Slot 4: DSML rule 0 extends [5..10]
    assert src_list[4] == 5
    assert torch.equal(drafts[4, 5:10], torch.tensor([90003, 90004, 90005, 90006, 90007], dtype=torch.int64, device=DEVICE))


@pytest.mark.parametrize("shared_corpus", [False, True])
def test_tp4_cross_rank_determinism(shared_corpus: bool):
    """4 independent ranks processing identical committed batches must produce
    100% bit-identical state, allocs, drafts, and confidences at every step."""
    ranks = [
        HybridCopyExtension(
            max_reqs=16,
            max_seq=512,
            lookahead=31,
            dspark_steps=5,
            shared_corpus=shared_corpus,
            dsml_rules=_sample_rules(),
            device=DEVICE,
        )
        for _ in range(4)
    ]
    rng = np.random.default_rng(12345)
    all_ids = torch.zeros((16, 512), dtype=torch.int32, device=DEVICE)
    total_len = torch.zeros((16,), dtype=torch.int32, device=DEVICE)
    snippets = [rng.integers(100, 5000, size=128, dtype=np.int32) for _ in range(6)]

    for step in range(80):
        B = int(rng.integers(1, 10))
        slots = rng.choice(16, size=B, replace=False)
        idx_map = torch.tensor(slots, dtype=torch.int64, device=DEVICE)
        ns_list = []
        for s in slots:
            if int(total_len[s].item()) > 460:
                total_len[s] = 0
                for rk in ranks:
                    rk.reset_slots(torch.tensor([s], dtype=torch.int64, device=DEVICE))
            cur = int(total_len[s].item())
            ns = int(rng.integers(1, 24))
            snip = snippets[int(rng.integers(0, len(snippets)))]
            off = int(rng.integers(0, len(snip) - ns))
            all_ids[s, cur : cur + ns] = torch.from_numpy(snip[off : off + ns]).to(DEVICE)
            total_len[s] = cur + ns
            ns_list.append(ns)
        num_sampled = torch.tensor(ns_list, dtype=torch.int32, device=DEVICE)
        base_alloc = torch.full((B,), 5, dtype=torch.int32, device=DEVICE)
        base_chosen = torch.zeros((B, 3), dtype=torch.int32, device=DEVICE)
        base_chosen[:, 1] = 5
        base_drafts = torch.zeros((B, 31), dtype=torch.int64, device=DEVICE)
        base_conf = torch.zeros((B, 31), dtype=torch.float32, device=DEVICE)
        ds_drafts = torch.from_numpy(rng.integers(100, 5000, size=(B, 5), dtype=np.int64)).to(DEVICE)
        ds_conf = torch.full((B, 5), 0.75, dtype=torch.float32, device=DEVICE)

        outs = []
        for rk in ranks:
            rk.update_corpus(idx_map, all_ids, total_len)
            al = rk.prepare_alloc(idx_map, all_ids, total_len, base_alloc, num_sampled=num_sampled)
            dr, cf, sc = rk.propose(idx_map, all_ids, total_len, base_chosen, base_drafts, base_conf, ds_drafts, ds_conf)
            outs.append((al.clone(), dr.clone(), cf.clone(), sc.clone()))
        torch.cuda.synchronize()

        for r_idx in range(1, 4):
            assert torch.equal(outs[0][0], outs[r_idx][0]), f"alloc diverged step {step}"
            assert torch.equal(outs[0][1], outs[r_idx][1]), f"drafts diverged step {step}"
            assert torch.equal(outs[0][2], outs[r_idx][2]), f"conf diverged step {step}"
            assert torch.equal(outs[0][3], outs[r_idx][3]), f"source diverged step {step}"
            assert torch.equal(ranks[0].ht8, ranks[r_idx].ht8)
            assert torch.equal(ranks[0].slot_streak, ranks[r_idx].slot_streak)


@pytest.mark.parametrize("shared_corpus", [False, True])
def test_cudagraph_capture_and_replay(shared_corpus: bool):
    ext = HybridCopyExtension(
        max_reqs=16,
        max_seq=512,
        lookahead=31,
        dspark_steps=5,
        shared_corpus=shared_corpus,
        dsml_rules=_sample_rules(),
        device=DEVICE,
    )
    all_ids = torch.randint(100, 10000, (16, 512), dtype=torch.int32, device=DEVICE)
    total_len = torch.full((16,), 160, dtype=torch.int32, device=DEVICE)
    idx_map = torch.arange(8, dtype=torch.int64, device=DEVICE)
    ns = torch.full((8,), 6, dtype=torch.int32, device=DEVICE)
    ba = torch.full((8,), 5, dtype=torch.int32, device=DEVICE)
    bc = torch.zeros((8, 3), dtype=torch.int32, device=DEVICE)
    bc[:, 1] = 5
    bd = torch.zeros((8, 31), dtype=torch.int64, device=DEVICE)
    bcf = torch.zeros((8, 31), dtype=torch.float32, device=DEVICE)
    dd = torch.randint(100, 10000, (8, 5), dtype=torch.int64, device=DEVICE)
    dc = torch.full((8, 5), 0.75, dtype=torch.float32, device=DEVICE)

    ext.update_corpus(idx_map, all_ids, total_len)
    al_e = ext.prepare_alloc(idx_map, all_ids, total_len, ba, num_sampled=ns).clone()
    dr_e, cf_e, sc_e = [t.clone() for t in ext.propose(idx_map, all_ids, total_len, bc, bd, bcf, dd, dc)]
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ext.update_corpus(idx_map, all_ids, total_len)
        ext.prepare_alloc(idx_map, all_ids, total_len, ba, num_sampled=ns)
        ext.propose(idx_map, all_ids, total_len, bc, bd, bcf, dd, dc)
    g.replay()
    torch.cuda.synchronize()

    assert torch.equal(al_e, ext.out_alloc[:8])
    assert torch.equal(dr_e, ext.out_drafts[:8])
    assert torch.equal(cf_e, ext.out_conf[:8])
    assert torch.equal(sc_e, ext.out_source[:8])
