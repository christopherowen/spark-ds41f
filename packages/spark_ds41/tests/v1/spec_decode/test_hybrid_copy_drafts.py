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
- Padding invariant: unused draft positions are always ``-1`` (matching stock
  ``copy_apply``), never ``0``.
- Short Probe B candidates never overwrite DSpark drafts when they cannot
  extend past ``dspark_steps``.
- Masked mid-prefill rows (``idx_mapping == -1``) pass through untouched.
- Opt-in shared corpus mode (``shared_corpus=True``): 100% bit-identical state
  and proposals across 4 simulated TP ranks over 80 concurrent steps, plus
  int32 cursor rollover recovery.
- CUDA graph capture/replay equivalence with live non-zero corpus appends.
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


def _make_base_dspark(ds_drafts: torch.Tensor, ds_conf: torch.Tensor, lookahead: int = 31):
    """Build stock copy_apply outputs for DSpark-winning rows (-1 padded tail)."""
    B, steps = ds_drafts.shape
    bd = torch.full((B, lookahead), -1, dtype=torch.int64, device=ds_drafts.device)
    bcf = torch.zeros((B, lookahead), dtype=torch.float32, device=ds_drafts.device)
    bd[:, :steps] = ds_drafts
    bcf[:, :steps] = ds_conf
    return bd, bcf


def test_init_validates_shapes():
    with pytest.raises(ValueError):
        HybridCopyExtension(max_reqs=4, max_seq=64, lookahead=31, dspark_steps=6, device=DEVICE)
    with pytest.raises(ValueError):
        HybridCopyExtension(max_reqs=4, max_seq=64, lookahead=3, dspark_steps=5, device=DEVICE)
    with pytest.raises(ValueError):
        HybridCopyExtension(max_reqs=0, max_seq=64, lookahead=31, dspark_steps=5, device=DEVICE)


def test_per_request_isolation_in_slot_widening_and_padding():
    """Default ``shared_corpus=False`` must NEVER read other requests' tokens,
    pads unused slots with ``-1``, respects masked mid-prefill rows, and widens
    alloc past 15 up to lookahead once ``slot_streak >= 1``."""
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

    idx_map = torch.tensor([0, 1, 2, 3, 4, -1], dtype=torch.int64, device=DEVICE)
    ext.update_corpus(idx_map, all_ids, total_len)

    base_alloc = torch.full((6,), 5, dtype=torch.int32, device=DEVICE)
    out_alloc = ext.prepare_alloc(idx_map, all_ids, total_len, base_alloc)

    # Even if stale base_chosen[:, 1] > 5 (DSpark beat stock in copy_apply),
    # base_drafts[:, 5] == -1 tells HybridCopyExtension that DSpark won.
    base_chosen = torch.zeros((6, 3), dtype=torch.int32, device=DEVICE)
    base_chosen[:, 1] = 12
    ds_drafts = torch.full((6, 5), 99999, dtype=torch.int64, device=DEVICE)
    ds_drafts[2] = code_chunk[13:18].to(torch.int64)
    ds_drafts[3, :2] = code_chunk[30:32].to(torch.int64)
    ds_drafts[4, 3:5] = torch.tensor([90001, 90002], dtype=torch.int64, device=DEVICE)
    ds_conf = torch.full((6, 5), 0.75, dtype=torch.float32, device=DEVICE)
    base_drafts, base_conf = _make_base_dspark(ds_drafts, ds_conf)

    drafts, confs, src = ext.propose(
        idx_map, all_ids, total_len, base_chosen, base_drafts, base_conf, ds_drafts, ds_conf
    )
    torch.cuda.synchronize()

    src_list = src.cpu().tolist()
    # Slot 1 MUST NOT copy from slot 0 when shared_corpus=False, and unused tail must be -1
    assert src_list[1] == 0
    assert (drafts[1, 5:] == -1).all() and (confs[1, 5:] == 0.0).all()
    # Slot 2: in-slot Probe A extends [5..14] (cold block_M=16 tier) and pads [15..] with -1
    assert src_list[2] == 3
    assert torch.equal(drafts[2, 5:15], code_chunk[18:28].to(torch.int64))
    assert (drafts[2, 15:] == -1).all()
    # Slot 3: in-slot Probe B (10-token match + 2 DSpark agreement) widens cold alloc to 15
    assert int(out_alloc[3].item()) == 15
    assert src_list[3] == 4
    assert torch.equal(drafts[3, 2:15], code_chunk[32:45].to(torch.int64))
    assert (drafts[3, 15:] == -1).all()
    # Slot 4: DSML rule 0 extends [5..10] and pads [10..] with -1
    assert src_list[4] == 5
    assert torch.equal(
        drafts[4, 5:10],
        torch.tensor([90003, 90004, 90005, 90006, 90007], dtype=torch.int64, device=DEVICE),
    )
    assert (drafts[4, 10:] == -1).all()
    # Row 5: masked mid-prefill row (idx_mapping == -1) passes through untouched
    assert src_list[5] == 0
    assert torch.equal(drafts[5], base_drafts[5])

    # Confirm a pos5+ hit (num_sampled == 8 > dspark_steps + 1) on slot 3:
    # isolated mode must now widen alloc past 15 up to lookahead (31) for < 6 reqs.
    idx_small = torch.tensor([3], dtype=torch.int64, device=DEVICE)
    ns_hit = torch.tensor([8], dtype=torch.int32, device=DEVICE)
    alloc_hot = ext.prepare_alloc(
        idx_small, all_ids, total_len, torch.tensor([5], dtype=torch.int32, device=DEVICE), num_sampled=ns_hit
    )
    torch.cuda.synchronize()
    assert int(alloc_hot[0].item()) == 31


def test_probe_b_short_candidate_does_not_overwrite_dspark():
    """A Probe B candidate with <= 5 continuation tokens must leave DSpark's
    original drafts and confidences completely unmodified (source == 0)."""
    ext = HybridCopyExtension(
        max_reqs=4,
        max_seq=256,
        lookahead=31,
        dspark_steps=5,
        shared_corpus=False,
        dsml_rules=(),
        device=DEVICE,
    )
    all_ids = torch.zeros((4, 256), dtype=torch.int32, device=DEVICE)
    total_len = torch.zeros((4,), dtype=torch.int32, device=DEVICE)

    # Build a 10-token match at indices [0..9] followed by ONLY 4 continuation tokens
    # before the end of history: indices [10..13], then repeated [0..9] at [14..23]?
    # Wait: to have ONLY 4 tokens after cand_pos (tlen - (cand_pos + 1) == 4), put
    # match end at tlen - 5? No, self-scan checks e <= tlen - 7, so self-match always
    # has >= 6 tokens after e. Exercise the shared_corpus separator case with exactly
    # 4 continuation tokens before the -1 ring separator!
    ext_sc = HybridCopyExtension(
        max_reqs=4,
        max_seq=256,
        lookahead=31,
        dspark_steps=5,
        shared_corpus=True,
        dsml_rules=(),
        device=DEVICE,
    )
    # Slot 0 appends a 36-token block: [2000..2035] followed by -1 separator in ring.
    # Its last 10 tokens before the final 4 tokens are [2022..2031], followed by 4 tokens [2032..2035].
    all_ids[0, :36] = torch.arange(2000, 2036, dtype=torch.int32, device=DEVICE)
    total_len[0] = 36
    ext_sc.update_corpus(torch.tensor([0], dtype=torch.int64, device=DEVICE), all_ids, total_len)

    # Slot 1 ends with the 10-token suffix [2022..2031] -> matches ring at cand_pos with ONLY 4 cont tokens!
    all_ids[1, :10] = torch.arange(2022, 2032, dtype=torch.int32, device=DEVICE)
    total_len[1] = 10
    idx = torch.tensor([1], dtype=torch.int64, device=DEVICE)
    ext_sc.prepare_alloc(idx, all_ids, total_len, torch.tensor([5], dtype=torch.int32, device=DEVICE))

    # DSpark agrees on first 2 tokens [2032, 2033], diverges on [2, 3, 4] = [7777, 8888, 9999]
    ds_drafts = torch.tensor([[2032, 2033, 7777, 8888, 9999]], dtype=torch.int64, device=DEVICE)
    ds_conf = torch.tensor([[0.9, 0.85, 0.8, 0.75, 0.7]], dtype=torch.float32, device=DEVICE)
    bd, bcf = _make_base_dspark(ds_drafts, ds_conf)
    bc = torch.zeros((1, 3), dtype=torch.int32, device=DEVICE)

    drafts, confs, src = ext_sc.propose(idx, all_ids, total_len, bc, bd, bcf, ds_drafts, ds_conf)
    torch.cuda.synchronize()

    assert int(src[0].item()) == 0
    assert torch.equal(drafts[0, :5], ds_drafts[0])
    assert torch.equal(confs[0, :5], ds_conf[0])
    assert (drafts[0, 5:] == -1).all()


def test_shared_corpus_int32_rollover_recovery():
    """When ring_head approaches INT32_MAX, hc_corpus_append_dev resets cursor
    and hash tables cleanly so fresh entries remain valid and matchable."""
    ext = HybridCopyExtension(
        max_reqs=4,
        max_seq=256,
        lookahead=31,
        dspark_steps=5,
        shared_corpus=True,
        dsml_rules=(),
        device=DEVICE,
    )
    ext.ring_head.fill_(0x70000010)
    all_ids = torch.zeros((4, 256), dtype=torch.int32, device=DEVICE)
    total_len = torch.zeros((4,), dtype=torch.int32, device=DEVICE)
    seq = torch.arange(5000, 5064, dtype=torch.int32, device=DEVICE)
    all_ids[0, :64] = seq
    total_len[0] = 64

    ext.update_corpus(torch.tensor([0], dtype=torch.int64, device=DEVICE), all_ids, total_len)
    torch.cuda.synchronize()
    assert 0 < int(ext.ring_head.item()) < 1000

    # Slot 1 ends with seq[10:26] -> should match cleanly in the reset ring
    all_ids[1, :16] = seq[10:26]
    total_len[1] = 16
    idx = torch.tensor([1], dtype=torch.int64, device=DEVICE)
    ext.prepare_alloc(idx, all_ids, total_len, torch.tensor([5], dtype=torch.int32, device=DEVICE))
    ds_drafts = torch.full((1, 5), 12345, dtype=torch.int64, device=DEVICE)
    ds_conf = torch.full((1, 5), 0.75, dtype=torch.float32, device=DEVICE)
    bd, bcf = _make_base_dspark(ds_drafts, ds_conf)
    bc = torch.zeros((1, 3), dtype=torch.int32, device=DEVICE)
    drafts, _, src = ext.propose(idx, all_ids, total_len, bc, bd, bcf, ds_drafts, ds_conf)
    torch.cuda.synchronize()
    assert int(src[0].item()) == 2
    assert torch.equal(drafts[0, :10], seq[26:36].to(torch.int64))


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
        ds_drafts = torch.from_numpy(rng.integers(100, 5000, size=(B, 5), dtype=np.int64)).to(DEVICE)
        ds_conf = torch.full((B, 5), 0.75, dtype=torch.float32, device=DEVICE)
        base_drafts, base_conf = _make_base_dspark(ds_drafts, ds_conf)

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
    """Capture and replay must match eager execution even when replay indexes
    a brand-new >=32-token block into the shared corpus."""
    def _make_ext():
        return HybridCopyExtension(
            max_reqs=16,
            max_seq=512,
            lookahead=31,
            dspark_steps=5,
            shared_corpus=shared_corpus,
            dsml_rules=_sample_rules(),
            device=DEVICE,
        )

    # Warm up JIT kernels on a throwaway instance
    warm = _make_ext()
    w_ids = torch.randint(100, 10000, (16, 512), dtype=torch.int32, device=DEVICE)
    w_len = torch.full((16,), 64, dtype=torch.int32, device=DEVICE)
    idx_map = torch.arange(8, dtype=torch.int64, device=DEVICE)
    ns = torch.full((8,), 6, dtype=torch.int32, device=DEVICE)
    ba = torch.full((8,), 5, dtype=torch.int32, device=DEVICE)
    bc = torch.zeros((8, 3), dtype=torch.int32, device=DEVICE)
    dd = torch.randint(100, 10000, (8, 5), dtype=torch.int64, device=DEVICE)
    dc = torch.full((8, 5), 0.75, dtype=torch.float32, device=DEVICE)
    bd, bcf = _make_base_dspark(dd, dc)
    warm.update_corpus(idx_map, w_ids, w_len)
    warm.prepare_alloc(idx_map, w_ids, w_len, ba, num_sampled=ns)
    warm.propose(idx_map, w_ids, w_len, bc, bd, bcf, dd, dc)
    torch.cuda.synchronize()

    # Build two identical instances (eager vs graph-replayed)
    ext_e = _make_ext()
    ext_g = _make_ext()

    all_ids = torch.randint(100, 10000, (16, 512), dtype=torch.int32, device=DEVICE)
    total_len = torch.full((16,), 128, dtype=torch.int32, device=DEVICE)

    # Run initial step on BOTH eager and graph instances so both start with
    # identical populated corpus state (128 tokens indexed per slot).
    for ext in (ext_e, ext_g):
        ext.update_corpus(idx_map, all_ids, total_len)
        ext.prepare_alloc(idx_map, all_ids, total_len, ba, num_sampled=ns)
        ext.propose(idx_map, all_ids, total_len, bc, bd, bcf, dd, dc)
    torch.cuda.synchronize()

    # Capture graph on ext_g (recording only; does not mutate GPU state during capture)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ext_g.update_corpus(idx_map, all_ids, total_len)
        ext_g.prepare_alloc(idx_map, all_ids, total_len, ba, num_sampled=ns)
        ext_g.propose(idx_map, all_ids, total_len, bc, bd, bcf, dd, dc)
    torch.cuda.synchronize()

    # Advance slot 0 by +40 fresh tokens and make slot 1 query its suffix!
    fresh_block = torch.arange(20000, 20040, dtype=torch.int32, device=DEVICE)
    all_ids[0, 128:168] = fresh_block
    total_len[0] = 168
    all_ids[1, 112:128] = fresh_block[4:20]
    total_len[1] = 128

    # Run eager on ext_e and graph replay on ext_g
    ext_e.update_corpus(idx_map, all_ids, total_len)
    al_e = ext_e.prepare_alloc(idx_map, all_ids, total_len, ba, num_sampled=ns).clone()
    dr_e, cf_e, sc_e = [t.clone() for t in ext_e.propose(idx_map, all_ids, total_len, bc, bd, bcf, dd, dc)]

    g.replay()
    torch.cuda.synchronize()

    assert torch.equal(al_e, ext_g.out_alloc[:8])
    assert torch.equal(dr_e, ext_g.out_drafts[:8])
    assert torch.equal(cf_e, ext_g.out_conf[:8])
    assert torch.equal(sc_e, ext_g.out_source[:8])
    if shared_corpus:
        assert torch.equal(ext_e.ring_head, ext_g.ring_head)
        assert torch.equal(ext_e.ring_tokens, ext_g.ring_tokens)
        assert torch.equal(ext_e.ht8, ext_g.ht8)
        # Slot 1 MUST have matched the newly indexed fresh_block during graph replay!
        assert int(ext_g.out_source[1].item()) == 2
        assert torch.equal(ext_g.out_drafts[1, :10], fresh_block[20:30].to(torch.int64))
