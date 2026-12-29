# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 TileLang attention kernels against torch references.

Caches use vLLM's page layout, including allocator padding past each page's
records, so the kernels are checked against the strides they see in serving.
The sparse MLA stores WO-A's input: its output rotated back and through
``act_quant`` (``wo_input``), checked bit for bit on its own.
"""

import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from vllm.platforms import current_platform

if not (
    current_platform.is_cuda() and current_platform.is_device_capability_family(120)
):
    pytest.skip("TileLang V4.1 kernels target SM120/SM121", allow_module_level=True)

tilelang = pytest.importorskip("tilelang")

import tilelang.language as T  # noqa: E402

from tests.kernels.deepseek_v41_contracts import (  # noqa: E402
    assert_other_rows_equal,
    assert_rows_nan,
    assert_same_nonfinite,
    mxfp8_values,
    rope_table,
    wo_input_reference,
)
from spark_ds41.tilelang.indexer import (  # noqa: E402
    CANDIDATE_BLOCK,
    CANDIDATE_BLOCKS,
    INDEX_DIM,
    INDEX_HEADS,
    INDEX_TOPK,
    IndexerTopK,
    IndexerV41Plan,
    indexer_score_blockmax_v41,
    norm_rope_write_index_keys,
    page_bytes,
    quantize_mxfp4,
    write_index_keys,
)
from spark_ds41.tilelang.sparse_mla import (  # noqa: E402
    HEAD_DIM,
    IDX_GROUP,
    ROPE_DIM,
    SWA_GROUP,
    SparseMlaV41Plan,
    wo_input,
    drafted_step_rows,
)

DEVICE = "cuda"
SF_BLOCK = 32
PAD = 256  # allocator padding past each page's records
LAYERS = 3  # BLHNC: each block holds every layer's page, so a layer's rows stride
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _gen(seed):
    return torch.Generator(device=DEVICE).manual_seed(seed)


def _page_buffer(pages, page_bytes, fill=0xAB):
    """One layer's view of a BLHNC buffer: padded pages, rows strided over layers.

    The other layers' pages and the padding hold ``fill``.
    """
    buffer = torch.full(
        (pages, LAYERS, page_bytes + PAD), fill, dtype=torch.uint8, device=DEVICE
    )
    view = buffer[:, 1]
    assert view.stride(0) == LAYERS * (page_bytes + PAD)
    return view


def _paged(records, page_size):
    """Lay ``[slots, record_bytes]`` records out as one layer's cache pages."""
    slots, record_bytes = records.shape
    pages = slots // page_size
    pool = _page_buffer(pages, page_size * record_bytes)
    pool[:, : page_size * record_bytes] = records.view(pages, -1)
    return pool


def _e2m1_codes(normalized):
    lut = torch.tensor(E2M1, device=normalized.device)
    codes = (normalized.abs().clamp(max=6.0).unsqueeze(-1) - lut).abs().argmin(-1)
    return codes.to(torch.uint8) | (torch.signbit(normalized).to(torch.uint8) << 3)


def _e2m1_values(codes):
    lut = torch.tensor(E2M1, device=codes.device)
    return torch.where((codes & 8) != 0, -lut[codes & 7], lut[codes & 7])


# --------------------------------------------------------------------------
# Indexer
# --------------------------------------------------------------------------


def _e2m1_rne(x):
    """``cvt.rn.satfinite.e2m1``: nearest code, ties to even, saturating at 6."""
    m = x.abs()
    code = sum(
        (m > t if strict else m >= t).to(torch.uint8)
        for t, strict in (
            (0.25, True),
            (0.75, False),
            (1.25, True),
            (1.75, False),
            (2.5, True),
            (3.5, False),
            (5.0, True),
        )
    )
    return code | (torch.signbit(x).to(torch.uint8) << 3)


def _quantize_mxfp4(x):
    """Reference MXFP4 quantizer: UE8M0 ``pow2_ceil(amax * fp32(1/6))``, RNE values."""
    groups = x.float().reshape(*x.shape[:-1], INDEX_DIM // SF_BLOCK, SF_BLOCK)
    amax = groups.abs().amax(-1).clamp_min(6.0 * 2.0**-126)
    bits = (amax * torch.tensor(1.0 / 6.0, dtype=torch.float32)).view(torch.int32)
    sf = (bits >> 23) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    scale = torch.exp2(127.0 - sf.float())
    codes = _e2m1_rne((groups * scale.unsqueeze(-1)).reshape(x.shape))
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    return packed.contiguous(), sf.to(torch.uint8).contiguous()


def _decode_mxfp4(packed, scales):
    u = packed.long()
    codes = torch.stack([u & 15, u >> 4], -1).reshape(*packed.shape[:-1], INDEX_DIM)
    scale = torch.exp2(scales.float() - 127.0).repeat_interleave(SF_BLOCK, -1)
    return _e2m1_values(codes) * scale


def _index_inputs(rows, context, page_size, seed=0):
    """Exactly representable MXFP4 operands, so scores compare bit for bit."""
    gen = _gen(seed)
    logical_pages = (context + page_size - 1) // page_size
    pool_pages = logical_pages * rows + 3
    lut = torch.tensor(E2M1 + tuple(-v for v in E2M1), device=DEVICE)

    def operand(shape):
        values = lut[
            torch.randint(0, 16, (*shape, INDEX_DIM), generator=gen, device=DEVICE)
        ]
        exps = torch.randint(
            -3, 4, (*shape, INDEX_DIM // SF_BLOCK), generator=gen, device=DEVICE
        )
        return values * torch.exp2(exps.float()).repeat_interleave(SF_BLOCK, -1)

    q_packed, q_scales = _quantize_mxfp4(operand((rows, INDEX_HEADS)))
    k_packed, k_scales = _quantize_mxfp4(operand((pool_pages * page_size,)))
    pool = _page_buffer(pool_pages, page_bytes(page_size))
    pool[:, : page_size * 64].copy_(k_packed.view(pool_pages, -1))
    pool[:, page_size * 64 : page_size * 68].copy_(k_scales.view(pool_pages, -1))
    weights = (
        torch.randn((rows, INDEX_HEADS), generator=gen, device=DEVICE) / 64
    ).bfloat16()
    page_table = torch.stack(
        [
            torch.randperm(pool_pages, generator=gen, device=DEVICE)[:logical_pages]
            for _ in range(rows)
        ]
    ).to(torch.int32)
    lengths = torch.randint(
        context // 2,
        context + 1,
        (rows,),
        generator=gen,
        device=DEVICE,
        dtype=torch.int32,
    )
    active = torch.tensor([context], dtype=torch.int32, device=DEVICE)
    return dict(
        q_packed=q_packed,
        q_scales=q_scales,
        weights=weights,
        pool=pool,
        page_table=page_table,
        lengths=lengths,
        active=active,
        q_values=_decode_mxfp4(q_packed, q_scales),
        k_values=_decode_mxfp4(k_packed, k_scales),
    )


def _mxfp4_inputs(n, seed):
    gen = _gen(seed)
    x = torch.randn((n, INDEX_DIM), generator=gen, device=DEVICE) * 3
    # Exact midpoints after scaling exercise the ties-to-even rule.
    x[:4] = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0], device=DEVICE
    ).repeat(16)[:INDEX_DIM]
    x[4] = -x[0]
    x[5] = 0
    x[6, :32] = -0.0
    return x.bfloat16()


def test_mxfp4_quantize(n=3000):
    x = _mxfp4_inputs(n, 11)
    q = torch.empty((n, 64), dtype=torch.uint8, device=DEVICE)
    scales = torch.empty((n, 4), dtype=torch.uint8, device=DEVICE)
    quantize_mxfp4(x, q, scales)
    ref_q, ref_scales = _quantize_mxfp4(x)
    assert torch.equal(scales, ref_scales)
    assert torch.equal(q, ref_q)


@pytest.mark.parametrize("rows", [1, 7, 37, 128])
def test_mxfp4_quantize_with_rope(rows):
    """Fused index-query RoPE + MXFP4 quantize produces the exact bytes of running
    ``rope_`` then ``quantize_mxfp4``, without mutating the BF16 input."""
    from spark_ds41.tilelang.rope import rope_

    gen = _gen(rows + 30)
    iq = _mxfp4_inputs(rows * INDEX_HEADS, rows + 31).view(
        rows, INDEX_HEADS, INDEX_DIM
    )
    iq_orig = iq.clone()
    iq_ref = iq.clone()
    positions = torch.randint(0, 4096, (rows,), generator=gen, device=DEVICE)
    table = rope_table()
    rope_(iq_ref, positions, table, 1, False)
    ref_q = torch.empty((rows, INDEX_HEADS, 64), dtype=torch.uint8, device=DEVICE)
    ref_scales = torch.empty((rows, INDEX_HEADS, 4), dtype=torch.uint8, device=DEVICE)
    quantize_mxfp4(iq_ref, ref_q, ref_scales)

    q = torch.empty_like(ref_q)
    scales = torch.empty_like(ref_scales)
    quantize_mxfp4(iq, q, scales, positions=positions, cos_sin=table)
    assert torch.equal(iq.view(torch.int16), iq_orig.view(torch.int16))
    assert torch.equal(scales, ref_scales)
    assert torch.equal(q, ref_q)


def test_write_index_keys(page_size=64, pages=5):
    n = pages * page_size // 2
    x = _mxfp4_inputs(n, 12)
    gen = _gen(13)
    slots = torch.randperm(pages * page_size, generator=gen, device=DEVICE)[:n]
    slots[:3] = -1  # padding rows write nothing
    pool = _page_buffer(pages, page_bytes(page_size))
    expected = pool.clone()
    write_index_keys(x, pool, slots, page_size)
    ref_q, ref_scales = _quantize_mxfp4(x)
    keep = slots >= 0
    page, token = slots[keep] // page_size, slots[keep] % page_size
    data = expected[:, : page_size * 64].reshape(pages, page_size, 64)
    scale_rows = expected[:, page_size * 64 : page_size * 68].reshape(
        pages, page_size, 4
    )
    data[page, token] = ref_q[keep]
    scale_rows[page, token] = ref_scales[keep]
    expected[:, : page_size * 64] = data.reshape(pages, -1)
    expected[:, page_size * 64 : page_size * 68] = scale_rows.reshape(pages, -1)
    assert torch.equal(pool, expected)
    # Neither the other layers' pages nor the padding were written.
    assert bool((pool._base[:, [0, 2]] == 0xAB).all())


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("slot_dtype", [torch.int64, torch.int32])
def test_norm_rope_write_index_keys(ratio, slot_dtype, page_size=64, pages=5):
    from spark_ds41.tilelang import pdl
    from spark_ds41.tilelang.rope import rope_

    n = pages * page_size // 2
    x = _mxfp4_inputs(n, 14)
    gen = _gen(15)
    weight = torch.randn((INDEX_DIM,), generator=gen, device=DEVICE).bfloat16()
    eps = 1e-6
    positions = torch.randint(
        0, 512, (n,), generator=gen, device=DEVICE, dtype=torch.int64
    )
    table = rope_table(512)
    slots = torch.randperm(pages * page_size, generator=gen, device=DEVICE)[:n].to(
        slot_dtype
    )
    slots[:3] = -1
    pool = _page_buffer(pages, page_bytes(page_size))
    expected = pool.clone()
    norm_rope_write_index_keys(
        x, weight, eps, positions, table, pool, slots, page_size, ratio
    )
    ref = torch.empty_like(x)
    pdl.norm_forward(x, weight, eps, out=ref)
    rope_(ref, positions, table, ratio, False)
    write_index_keys(ref, expected, slots, page_size)
    assert torch.equal(pool, expected)
    assert bool((pool._base[:, [0, 2]] == 0xAB).all())


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("slot_dtype", [torch.int64, torch.int32])
def test_norm_rope_write_index_keys_fuses_splitk_shards(
    ratio, slot_dtype, page_size=64, pages=3
):
    """Passing ``[4, rows, 128]`` FP32 split-K partials to
    ``norm_rope_write_index_keys`` reduces the 4 shards in registers in shard order
    and writes the exact same paged MXFP4 records as ``splitk_reduce`` followed by
    2D ``norm_rope_write_index_keys``."""
    n = 37
    gen = _gen(19 + ratio)
    partials = torch.randn(
        (4, n, INDEX_DIM), generator=gen, device=DEVICE, dtype=torch.float32
    )
    reduced = (partials[0] + partials[1] + partials[2] + partials[3]).to(
        torch.bfloat16
    )
    weight = torch.randn((INDEX_DIM,), generator=gen, device=DEVICE).bfloat16()
    eps = 1e-6
    positions = torch.randint(
        0, 512, (n,), generator=gen, device=DEVICE, dtype=torch.int64
    )
    table = rope_table(512)
    slots = torch.randperm(pages * page_size, generator=gen, device=DEVICE)[:n].to(
        slot_dtype
    )
    slots[:2] = -1
    pool_fused = _page_buffer(pages, page_bytes(page_size))
    pool_sep = pool_fused.clone()

    norm_rope_write_index_keys(
        partials, weight, eps, positions, table, pool_fused, slots, page_size, ratio
    )
    norm_rope_write_index_keys(
        reduced, weight, eps, positions, table, pool_sep, slots, page_size, ratio
    )
    assert torch.equal(pool_fused, pool_sep)


def _ref_scores(inp, page_size, extent, positions_of):
    """Staged BF16 score: BF16 dot, ReLU, BF16 weighted product, ordered head sum."""
    rows = inp["q_values"].shape[0]
    scores = []
    for r in range(rows):
        positions = positions_of(r)
        safe = positions.clamp_min(0).long()
        slots = (
            inp["page_table"][r].long()[safe // page_size] * page_size
            + safe % page_size
        )
        dots = (inp["k_values"][slots].double() @ inp["q_values"][r].double().T).float()
        contrib = dots.bfloat16().float().clamp_min(0) * inp["weights"][r].float()
        contrib = contrib.bfloat16().float()
        total = torch.zeros(len(positions), device=DEVICE)
        for h in range(INDEX_HEADS):
            total = total + contrib[:, h]
        total = torch.where(positions >= 0, total, float("-inf")).bfloat16()
        scores.append(total[: extent[r]])
    return scores


def _ref_topk(scores, extent, topk, group=1, gather=None):
    """Larger scores first, then lower positions; ascending, ``-1`` padded. Grouped
    selections return block ids and their count of positions below the extent;
    ``gather`` (candidate rows) maps entries to positions."""
    rows = scores.shape[0]
    out = torch.full((rows, topk), -1, dtype=torch.int32, device=DEVICE)
    counts = torch.zeros(rows, dtype=torch.int32, device=DEVICE)
    for r in range(rows):
        n = int(extent[r])
        values = scores[r, :n].float()
        if group > 1:
            blocks = (n + group - 1) // group
            padded = torch.full((blocks * group,), float("-inf"), device=DEVICE)
            padded[:n] = values
            values = padded.view(blocks, group).amax(1)
            if blocks:
                values[(n - 1) // group] = float("inf")
        order = torch.sort(values, descending=True, stable=True).indices
        chosen = order[values[order] > float("-inf")][:topk].sort().values
        if group > 1:
            pos = chosen[:, None] * group + torch.arange(group, device=DEVICE)
            counts[r] = int((pos < n).sum())
        elif gather is not None:
            chosen = gather[r, chosen]
        out[r, : chosen.numel()] = chosen.to(torch.int32)
    return out, counts


def _expanded(ids, counts, group=CANDIDATE_BLOCK):
    """Each block's ``group`` positions below its row's count, ``-1`` elsewhere (and
    for a masked block): the candidate positions a block-id list stands for."""
    rows, blocks = ids.shape
    j = torch.arange(blocks * group, device=DEVICE)
    block = ids[:, j // group]
    pos = block * group + j % group
    live = (j[None] < counts[:, None]) & (block >= 0)
    return torch.where(live, pos, -1).to(torch.int32)


def _release_expansion(ids, extent, group=CANDIDATE_BLOCK):
    """The release's position list of selected blocks: every block's ``group``
    positions, ``-1`` from the extent on, then ``-1`` padding (26382f5cf)."""
    rows, blocks = ids.shape
    out = torch.full((rows, blocks * group), -1, dtype=torch.int32, device=DEVICE)
    for r in range(rows):
        chosen = ids[r][ids[r] >= 0].long()
        pos = (chosen[:, None] * group + torch.arange(group, device=DEVICE)).flatten()
        out[r, : pos.numel()] = torch.where(pos < extent[r], pos, -1).to(torch.int32)
    return out


def _dense_extent(inp, width):
    return inp["lengths"].clamp(0, int(inp["active"][0])).clamp(max=width).tolist()


@pytest.mark.parametrize("context", [4096, 9000])
def test_indexer_dense(context, page_size=64, rows=4):
    inp = _index_inputs(rows, context, page_size)
    width = (context + page_size - 1) // page_size * page_size
    plan = IndexerV41Plan(width, page_size)
    out, scores = plan.run(
        *(
            inp[k]
            for k in (
                "q_packed",
                "q_scales",
                "weights",
                "pool",
                "page_table",
                "lengths",
                "active",
            )
        )
    )
    extent = _dense_extent(inp, width)
    ref = _ref_scores(
        inp, page_size, extent, lambda r: torch.arange(extent[r], device=DEVICE)
    )
    for r in range(rows):
        assert torch.equal(scores[r, : extent[r]], ref[r]), f"row {r} scores differ"
    expected, _ = _ref_topk(scores, extent, INDEX_TOPK)
    assert torch.equal(out, expected)


def test_indexer_nonfinite_query_scale(page_size=64, rows=4, context=4096):
    """An infinite index query quantizes to the UE8M0 scale ``0xFF``, which makes its
    head's dot NaN. DeepSeek's indexer takes ``relu_`` of the score and keeps the
    NaN; ``max(dot, 0)`` would drop the head silently. The other rows keep their
    bits."""
    inp = _index_inputs(rows, context, page_size)
    width = (context + page_size - 1) // page_size * page_size
    plan = IndexerV41Plan(width, page_size)
    names = (
        "q_packed",
        "q_scales",
        "weights",
        "pool",
        "page_table",
        "lengths",
        "active",
    )
    extent = _dense_extent(inp, width)
    _, scores = plan.run(*(inp[k] for k in names))
    clean = [scores[i, : extent[i]].clone() for i in range(rows)]
    r, h = 1, 3
    inp["q_scales"][r, h, 0] = 0xFF
    inp["q_packed"][r, h, 0] = 0  # a zero code: 0 x inf is NaN in any order
    inp["q_values"] = _decode_mxfp4(inp["q_packed"], inp["q_scales"])
    _, scores = plan.run(*(inp[k] for k in names))
    ref = _ref_scores(
        inp, page_size, extent, lambda i: torch.arange(extent[i], device=DEVICE)
    )
    assert ref[r].isnan().all()
    assert_same_nonfinite(scores[r, : extent[r]], ref[r], f"row {r}: ")
    for i in range(rows):
        if i != r:
            assert torch.equal(scores[i, : extent[i]], clean[i]), i


def test_indexer_candidates(page_size=64, rows=4, context=8192):
    """Reindex rows read block-id candidate lists, as the source layer publishes
    them: candidate ``j`` is position ``ids[j // 8] * 8 + j % 8``, the last block
    holding the row's last position (here only partly). A masked block's candidates
    score ``-inf``; an empty row selects nothing."""
    inp = _index_inputs(rows, context, page_size)
    width = CANDIDATE_BLOCKS * CANDIDATE_BLOCK
    gen = _gen(7)
    candidates = torch.full(
        (rows, CANDIDATE_BLOCKS), -1, dtype=torch.int32, device=DEVICE
    )
    candidate_lengths = torch.zeros(rows, dtype=torch.int32, device=DEVICE)
    for r in range(rows - 1):  # the last row stays empty
        visible = int(inp["lengths"][r]) - 3  # the last block partly visible
        last = (visible - 1) // CANDIDATE_BLOCK
        n = int(torch.randint(64, last + 1, (1,), generator=gen, device=DEVICE))
        chosen = torch.randperm(last, generator=gen, device=DEVICE)[: n - 1]
        ids = torch.cat([chosen.sort().values, torch.tensor([last], device=DEVICE)])
        candidates[r, :n] = ids.to(torch.int32)
        last_visible = visible - last * CANDIDATE_BLOCK  # 1 to 8 positions
        candidate_lengths[r] = (n - 1) * CANDIDATE_BLOCK + last_visible
    candidates[0, 1] = -1  # a masked block: its candidates score -inf
    plan = IndexerV41Plan(width, page_size, candidates=True)
    args = (
        inp[k]
        for k in (
            "q_packed",
            "q_scales",
            "weights",
            "pool",
            "page_table",
            "lengths",
            "active",
        )
    )
    out, scores = plan.run(*args, candidates, candidate_lengths)
    extent = candidate_lengths.clamp(0, width).tolist()
    positions = _expanded(candidates, candidate_lengths)
    ref = _ref_scores(inp, page_size, extent, lambda r: positions[r, : extent[r]])
    for r in range(rows):
        assert torch.equal(scores[r, : extent[r]], ref[r]), f"row {r} scores differ"
    expected, _ = _ref_topk(scores, extent, INDEX_TOPK, gather=positions)
    assert torch.equal(out, expected)
    assert bool((out[rows - 1] == -1).all())


def test_indexer_candidates_nonfinite_query_scale(page_size=64, rows=4, context=8192):
    """The reindex (candidate) score kernel keeps a NaN head as DeepSeek's ``relu_``
    does: a row whose index query has an infinite scale scores NaN at every unmasked
    candidate, a masked block still scores ``-inf``, and every other row keeps its bits."""
    inp = _index_inputs(rows, context, page_size)
    width = CANDIDATE_BLOCKS * CANDIDATE_BLOCK
    gen = _gen(7)
    candidates = torch.full((rows, CANDIDATE_BLOCKS), -1, dtype=torch.int32, device=DEVICE)
    candidate_lengths = torch.zeros(rows, dtype=torch.int32, device=DEVICE)
    for r in range(rows):
        visible = int(inp["lengths"][r]) - 3
        last = (visible - 1) // CANDIDATE_BLOCK
        n = int(torch.randint(64, last + 1, (1,), generator=gen, device=DEVICE))
        chosen = torch.randperm(last, generator=gen, device=DEVICE)[: n - 1]
        ids = torch.cat([chosen.sort().values, torch.tensor([last], device=DEVICE)])
        candidates[r, :n] = ids.to(torch.int32)
        candidate_lengths[r] = (n - 1) * CANDIDATE_BLOCK + visible - last * CANDIDATE_BLOCK
    candidates[1, 2] = -1  # a masked block in the NaN row keeps -inf
    plan = IndexerV41Plan(width, page_size, candidates=True)
    names = ("q_packed", "q_scales", "weights", "pool", "page_table", "lengths", "active")
    extent = candidate_lengths.clamp(0, width).tolist()
    _, scores = plan.run(*(inp[k] for k in names), candidates, candidate_lengths)
    clean = [scores[i, : extent[i]].clone() for i in range(rows)]
    r, h = 1, 3
    inp["q_scales"][r, h, 0] = 0xFF
    inp["q_packed"][r, h, 0] = 0  # a zero code: 0 x inf is NaN in any order
    inp["q_values"] = _decode_mxfp4(inp["q_packed"], inp["q_scales"])
    _, scores = plan.run(*(inp[k] for k in names), candidates, candidate_lengths)
    positions = _expanded(candidates, candidate_lengths)
    ref = _ref_scores(inp, page_size, extent, lambda i: positions[i, : extent[i]])
    masked = slice(2 * CANDIDATE_BLOCK, 3 * CANDIDATE_BLOCK)
    assert bool(torch.isneginf(scores[r, masked]).all())
    live = torch.ones(extent[r], dtype=torch.bool, device=DEVICE)
    live[masked] = False
    assert bool(ref[r][live].isnan().all())
    assert_same_nonfinite(scores[r, : extent[r]][live], ref[r][live], f"row {r}: ")
    for i in range(rows):
        if i != r:
            assert torch.equal(scores[i, : extent[i]], clean[i]), i


def _compute_sanitizer() -> str | None:
    path = os.environ.get("COMPUTE_SANITIZER") or shutil.which("compute-sanitizer")
    if path is None and os.path.exists("/usr/local/cuda/bin/compute-sanitizer"):
        path = "/usr/local/cuda/bin/compute-sanitizer"
    return path


def test_indexer_reads_only_visible_rows():
    """No key or scale past a row's visible positions is read, as DeepSeek's reference
    reads ``index_k[:, : end_pos // ratio]``: compute-sanitizer's initcheck scores a
    cache written only at the visible positions, dense and by candidates, and reports
    any read of the rest (deepseek_v41_indexer_reads.py)."""
    sanitizer = _compute_sanitizer()
    if sanitizer is None:
        pytest.skip("compute-sanitizer not found (COMPUTE_SANITIZER names it)")
    script = Path(__file__).with_name("deepseek_v41_indexer_reads.py")
    run = subprocess.run(
        [sanitizer, "--tool", "initcheck", "--error-exitcode", "1",
         sys.executable, str(script)],
        env={**os.environ, "PYTORCH_NO_CUDA_MEMORY_CACHING": "1"},
        capture_output=True,
        text=True,
        timeout=3600,
    )  # fmt: skip
    report = run.stdout + run.stderr
    assert run.returncode == 0 and "ERROR SUMMARY: 0 errors" in report, report[-6000:]


@pytest.mark.parametrize("page_size", [128, 256])
def test_indexer_scores_ignore_rows_past_the_extent(page_size, rows=4, context=9000):
    """NaN bytes in every slot past a row's extent (a UE8M0 scale of 0xFF) leave every
    stored score bit-identical: no row past the extent reaches a result."""
    inp = _index_inputs(rows, context, page_size)
    inp["lengths"][:] = torch.tensor([37, 1061, 4133, 8999], device=DEVICE)
    width = (context + page_size - 1) // page_size * page_size
    # Disjoint pages, so one row's poisoned tail is no other row's visible key.
    logical = width // page_size
    inp["page_table"] = (
        torch.randperm(inp["pool"].shape[0], generator=_gen(5), device=DEVICE)
        [: rows * logical]
        .view(rows, logical)
        .to(torch.int32)
    )
    plan = IndexerV41Plan(width, page_size)
    names = (
        "q_packed",
        "q_scales",
        "weights",
        "pool",
        "page_table",
        "lengths",
        "active",
    )
    extent = _dense_extent(inp, width)
    _, scores = plan.run(*(inp[k] for k in names))
    clean = [scores[r, : extent[r]].clone() for r in range(rows)]
    for r in range(rows):
        for position in range(extent[r], width):
            page = int(inp["page_table"][r, position // page_size])
            offset = position % page_size
            inp["pool"][page, offset * 64 : offset * 64 + 64] = 0xFF
            words = page_size * 64 + offset * 4
            inp["pool"][page, words : words + 4] = 0xFF
    _, poisoned = plan.run(*(inp[k] for k in names))
    for r in range(rows):
        assert torch.equal(poisoned[r, : extent[r]], clean[r]), r


@pytest.mark.parametrize("row_group", [4, 6])
@pytest.mark.parametrize("width", [65_536, 524_288, 1_048_576])
@pytest.mark.parametrize("request_rows, requests", [(6, 1), (6, 2), (6, 8), (16, 3), (31, 1)])
def test_block_scorer_on_decode_steps(
    row_group, width, request_rows, requests, page_size=128, context=5000
):
    """The scorer with block maxima, on steps whose requests each have pages of their own,
    1, 2, 3, ... live rows and padding of length 0, give the reference's scores and the
    maximum of every 32 positions. The second request begins with the first one's pages,
    and one row has an infinite query scale."""
    rows = request_rows * requests
    inp = _index_inputs(rows, context, page_size)
    at = torch.arange(rows, device=DEVICE)
    request, row = at // request_rows, at % request_rows
    inp["page_table"] = inp["page_table"][request * request_rows].contiguous()
    if requests > 1:
        second = request == 1
        inp["page_table"][second, :9] = inp["page_table"][0, :9]
    live = 1 + (request * 5 + request_rows - 1) % request_rows
    longest = inp["lengths"][request * request_rows]
    kept = longest - (live - 1 - row).clamp(min=0) // 2
    inp["lengths"] = torch.where(row < live, kept, 0).to(torch.int32)
    broken = rows - request_rows  # the last request's first row
    inp["q_scales"][broken, 3, 0] = 0xFF
    inp["q_packed"][broken, 3, 0] = 0
    inp["q_values"] = _decode_mxfp4(inp["q_packed"], inp["q_scales"])
    pages = inp["page_table"].shape[1]
    table = torch.zeros((rows, width // page_size), dtype=torch.int32, device=DEVICE)
    table[:, :pages] = inp["page_table"]
    scores = torch.empty((rows, width), dtype=torch.bfloat16, device=DEVICE)
    maxima = torch.empty((rows, width // 32), dtype=torch.bfloat16, device=DEVICE)
    nbytes = page_bytes(page_size)
    indexer_score_blockmax_v41(width, page_size, row_group=row_group)(
        inp["q_packed"].view(torch.int8),
        inp["q_scales"].view(torch.uint32).reshape(rows, -1),
        inp["weights"],
        inp["pool"].view(torch.int8)[:, :nbytes],
        inp["pool"].view(torch.uint32)[:, : nbytes // 4],
        table,
        inp["lengths"],
        inp["active"],
        scores,
        maxima,
    )
    extent = _dense_extent(inp, width)
    ref = _ref_scores(
        inp, page_size, extent, lambda r: torch.arange(extent[r], device=DEVICE)
    )
    assert sum(n > 0 for n in extent) == int((row < live).sum())
    for r in range(rows):
        if r == broken:
            assert_same_nonfinite(scores[r, : extent[r]], ref[r], f"row {r}: ")
            continue
        assert torch.equal(scores[r, : extent[r]], ref[r]), f"row {r} scores differ"
        best = [part.max() for part in ref[r].split(32)] if extent[r] else []
        if best:
            assert torch.equal(maxima[r, : len(best)], torch.stack(best)), f"row {r}"


def test_indexer_publishes_candidates(page_size=64, rows=2, context=20000):
    inp = _index_inputs(rows, context, page_size)
    width = (context + page_size - 1) // page_size * page_size
    plan = IndexerV41Plan(width, page_size, candidate_blocks=True)
    candidate_out = torch.full(
        (rows, CANDIDATE_BLOCKS), -7, dtype=torch.int32, device=DEVICE
    )
    counts = torch.full((rows,), -7, dtype=torch.int32, device=DEVICE)
    args = (
        inp[k]
        for k in (
            "q_packed",
            "q_scales",
            "weights",
            "pool",
            "page_table",
            "lengths",
            "active",
        )
    )
    out, scores = plan.run(
        *args, candidate_out=candidate_out, candidate_out_lengths=counts
    )
    extent = _dense_extent(inp, width)
    expected, _ = _ref_topk(scores, extent, INDEX_TOPK)
    assert torch.equal(out, expected)
    blocks, block_counts = _ref_topk(scores, extent, CANDIDATE_BLOCKS, CANDIDATE_BLOCK)
    assert torch.equal(candidate_out, blocks)
    assert torch.equal(counts, block_counts)


@pytest.mark.parametrize(("width", "publishes"), [(524_288, False), (1_048_576, True)])
@pytest.mark.parametrize(
    "requests",
    [
        [(6, 1)],
        [(6, 6)],
        [(6, 4), (6, 6)],
        [(6, 2)] * 4,
        [(6, 6)] * 8,
        [(6, 3)] * 16,
        [(24, 24)] * 2,
        [(31, 31)],
        [(6, 0), (6, 6), (12, 9), (24, 17)],
    ],
    ids=lambda requests: "+".join(f"{live}of{rows}" for rows, live in requests),
)
def test_decode_steps_select_the_same_over_all_positions(
    requests, width, publishes, page_size=128, context=20000
):
    """Decode steps score all positions, prompt chunks block maxima. Every row of a step
    selects the same by either, also beside dead rows and in a text shorter than a page."""
    rows = sum(launched for launched, _ in requests)
    first, live, at = [], [], 0
    for launched, kept in requests:
        first += [at] * launched
        live += [True] * kept + [False] * (launched - kept)
        at += launched
    first = torch.tensor(first, device=DEVICE)
    live = torch.tensor(live, device=DEVICE)
    inp = _index_inputs(rows, context, page_size)
    lengths = inp["lengths"].clone()
    if len(requests) > 2:
        lengths[first == first[-1]] = 100
    inp["page_table"] = inp["page_table"][first].contiguous()
    inp["lengths"] = torch.where(live, lengths[first], 0).to(torch.int32)
    keys = ("q_packed", "q_scales", "weights", "pool", "page_table", "lengths", "active")
    got = []
    for blocks in (False, True):
        plan = IndexerV41Plan(width, page_size, candidate_blocks=publishes)
        assert not any(plan._should_use_blockmax(n) for n in (1, 6, 7, 12, 48, 96))
        assert all(plan._should_use_blockmax(n) for n in (97, 128, 2048))
        plan._should_use_blockmax = lambda _rows, blocks=blocks: blocks
        out = {"out": torch.full((rows, INDEX_TOPK), -7, dtype=torch.int32, device=DEVICE)}
        if publishes:
            out["candidate_out"] = torch.full(
                (rows, CANDIDATE_BLOCKS), -7, dtype=torch.int32, device=DEVICE
            )
            out["candidate_out_lengths"] = torch.full(
                (rows,), -7, dtype=torch.int32, device=DEVICE
            )
        plan.run(*(inp[k] for k in keys), **out)
        got.append(out)
    whole, pruned = got
    for row, length in enumerate(inp["lengths"].tolist()):
        kept = min(length, INDEX_TOPK)
        assert torch.equal(whole["out"][row, :kept], pruned["out"][row, :kept]), row
        if publishes and length:
            assert torch.equal(
                whole["candidate_out"][row], pruned["candidate_out"][row]
            ), row
    if publishes:
        assert torch.equal(
            whole["candidate_out_lengths"], pruned["candidate_out_lengths"]
        )


def test_indexer_peak_scratch_covers_every_smaller_launch(page_size=128):
    """What is reserved for the largest launch holds each smaller one, by either route."""

    def size(specs):
        return sum(math.prod(shape) * dtype.itemsize for shape, dtype in specs)

    for width, publishes in ((524_288, False), (1_048_576, True)):
        plan = IndexerV41Plan(width, page_size, candidate_blocks=publishes)
        for most in (6, 16, 31, 48, 96, 97, 128, 256):
            peak = max(size(specs) for specs in plan.peak_scratch_specs(most))
            assert all(size(plan.scratch_specs(n)) <= peak for n in range(1, most + 1))


def _poison_past_live(page_table, lengths, page_size, seed=11):
    """``page_table`` with every column past each row's live pages (those holding its
    first ``lengths`` positions, all the TileLang metadata writes) set to page ids no
    pool holds, negative ones among them."""
    live = (lengths.long().clamp_min(0) + page_size - 1) // page_size
    cols = torch.arange(page_table.shape[1], device=DEVICE)
    past = cols[None, :] >= live[:, None]
    assert past.any(), "no column to poison"
    garbage = torch.randint(
        -(2**31),
        2**31 - 1,
        page_table.shape,
        generator=_gen(seed),
        device=DEVICE,
        dtype=torch.int32,
    )
    return torch.where(past, garbage, page_table)


@pytest.mark.parametrize("candidates", [False, True])
def test_indexer_reads_only_live_pages(candidates, page_size=64, rows=4, context=9000):
    """The TileLang metadata writes a row's index page table only over the pages of
    its first ``lengths`` positions (``tilelang.metadata.pages``). The indexer looks
    up no other column: with every other column poisoned, the scores and the
    selections keep their bits."""
    inp = _index_inputs(rows, context, page_size)
    inp["lengths"] = torch.tensor(
        [1, 700, 3001, context], dtype=torch.int32, device=DEVICE
    )
    keys = (
        "q_packed",
        "q_scales",
        "weights",
        "pool",
        "page_table",
        "lengths",
        "active",
    )
    extra: tuple = ()
    if candidates:
        # Block ids as the candidate source writes them: ascending, the block holding
        # the row's last position always kept (partly visible), -1 padding past them.
        width = CANDIDATE_BLOCKS * CANDIDATE_BLOCK
        gen = _gen(7)
        candidates_in = torch.full(
            (rows, CANDIDATE_BLOCKS), -1, dtype=torch.int32, device=DEVICE
        )
        counts = []
        for r, n in enumerate((1, 75, 256, 512)):
            visible = int(inp["lengths"][r])
            last = (visible - 1) // CANDIDATE_BLOCK
            chosen = torch.randperm(last, generator=gen, device=DEVICE)[: n - 1]
            ids = torch.cat([chosen.sort().values, torch.tensor([last], device=DEVICE)])
            candidates_in[r, :n] = ids.to(torch.int32)
            counts.append((n - 1) * CANDIDATE_BLOCK + visible - last * CANDIDATE_BLOCK)
        candidates_in[2, 5] = -1  # a masked block looks up column 0
        candidate_lengths = torch.tensor(counts, dtype=torch.int32, device=DEVICE)
        extra = (candidates_in, candidate_lengths)
        extent = counts
    else:
        width = (context + page_size - 1) // page_size * page_size
        extent = _dense_extent(inp, width)
    plan = IndexerV41Plan(width, page_size, candidates=candidates)
    clean_out, clean_scores = plan.run(*(inp[k] for k in keys), *extra)
    inp["page_table"] = _poison_past_live(inp["page_table"], inp["lengths"], page_size)
    out, scores = plan.run(*(inp[k] for k in keys), *extra)
    for r in range(rows):
        assert torch.equal(scores[r, : extent[r]], clean_scores[r, : extent[r]]), (
            f"row {r} looked up a page past its live pages"
        )
    assert torch.equal(out, clean_out)


def test_candidate_chain_matches_the_release_positions(page_size=64, context=20000):
    """The source layer's block ids stand for exactly the release's position list
    (blocks expanded, ``-1`` from the extent on), so the reindex layer that reads
    them scores and selects the release's positions bit for bit: rows with more
    visible blocks than are kept, a partly visible last block, few blocks, none."""
    rows = 4
    inp = _index_inputs(rows, context, page_size)
    inp["lengths"] = torch.tensor(
        [context, context - 3, 1003, 0], dtype=torch.int32, device=DEVICE
    )
    width = (context + page_size - 1) // page_size * page_size
    source = IndexerV41Plan(width, page_size, candidate_blocks=True)
    names = ("q_packed", "q_scales", "weights", "pool", "page_table", "lengths")
    ids = torch.full((rows, CANDIDATE_BLOCKS), -7, dtype=torch.int32, device=DEVICE)
    counts = torch.full((rows,), -7, dtype=torch.int32, device=DEVICE)
    _, scores = source.run(
        *(inp[k] for k in names),
        inp["active"],
        candidate_out=ids,
        candidate_out_lengths=counts,
    )
    extent = _dense_extent(inp, width)
    expected_ids, expected_counts = _ref_topk(
        scores, extent, CANDIDATE_BLOCKS, CANDIDATE_BLOCK
    )
    assert torch.equal(ids, expected_ids) and torch.equal(counts, expected_counts)
    positions = _release_expansion(ids, extent)
    # No position list of the release has a hole before its count.
    assert torch.equal(_expanded(ids, counts), positions)

    reindex = IndexerV41Plan(
        CANDIDATE_BLOCKS * CANDIDATE_BLOCK, page_size, candidates=True
    )
    out, re_scores = reindex.run(*(inp[k] for k in names), inp["active"], ids, counts)
    re_extent = counts.tolist()
    ref = _ref_scores(inp, page_size, re_extent, lambda r: positions[r, : re_extent[r]])
    for r in range(rows):
        assert torch.equal(re_scores[r, : re_extent[r]], ref[r]), f"row {r} scores"
    expected, _ = _ref_topk(re_scores, re_extent, INDEX_TOPK, gather=positions)
    assert torch.equal(out, expected)


def _tie_scores(rows, width, seed=3):
    # Few distinct values force large ties at every selection threshold.
    gen = _gen(seed)
    return (
        torch.randint(0, 6, (rows, width), generator=gen, device=DEVICE).float() * 0.25
    ).bfloat16()


@pytest.mark.parametrize(
    "width, topk, group",
    [
        (4000, INDEX_TOPK, 1),  # one pass
        (20000, INDEX_TOPK, 1),  # segments, one merge
        (300000, INDEX_TOPK, 1),  # segments, one merge
        (600000, INDEX_TOPK, 1),  # segments, two merge levels
        (
            4000 * CANDIDATE_BLOCK + 8,
            CANDIDATE_BLOCKS,
            CANDIDATE_BLOCK,
        ),  # blocks, one pass
        (200000, CANDIDATE_BLOCKS, CANDIDATE_BLOCK),  # blocks, one merge
        (1048576, CANDIDATE_BLOCKS, CANDIDATE_BLOCK),  # blocks, one merge (8->1)
    ],
)
def test_topk_routes(width, topk, group, rows=4):
    scores = _tie_scores(rows, width)
    scores[0, 100:] = float("-inf")  # fewer selectable entries than topk
    lengths = torch.tensor(
        [width, width - 17, 1000, 0], dtype=torch.int32, device=DEVICE
    )
    active = torch.tensor([width], dtype=torch.int32, device=DEVICE)
    op = IndexerTopK(width, topk, group)
    indices = torch.full((rows, topk), -7, dtype=torch.int32, device=DEVICE)
    values = torch.empty((rows, topk), dtype=torch.bfloat16, device=DEVICE)
    counts = (
        torch.full((rows,), -7, dtype=torch.int32, device=DEVICE) if group > 1 else None
    )
    op.run(scores, lengths, active, indices, values, counts=counts)
    expected, expected_counts = _ref_topk(scores, lengths.tolist(), topk, group)
    assert torch.equal(indices, expected), (
        f"{op.segments} segments, {len(op.levels)} merges"
    )
    if counts is not None:
        assert torch.equal(counts, expected_counts)


@pytest.mark.parametrize(
    "width, topk, group",
    [
        (4096, INDEX_TOPK, 1),  # one pass
        (32768, INDEX_TOPK, 1),  # one merge
        (300000, INDEX_TOPK, 1),  # one merge
        (600000, INDEX_TOPK, 1),  # two merge levels
        (32768, CANDIDATE_BLOCKS, CANDIDATE_BLOCK),  # grouped, one pass
        (200000, CANDIDATE_BLOCKS, CANDIDATE_BLOCK),  # grouped, one merge
    ],
)
def test_topk_single_live_and_empty_fastpaths(width, topk, group):
    """Rows with extent 0, single live segment (<= 16384 * group), and single live
    first-level merge group (<= 524288 * group) produce exact indices, values, and counts."""
    raw_lengths = [
        0,
        1,
        17,
        min(511 * group, width),
        min(4096 * group, width),
        min(4096 * group + 1, width),
        min(16384 * group, width),
        min(16384 * group + 1, width),
        min(16 * 4096 * group, width),
        min(32 * 16384 * group, width),
    ]
    rows = len(raw_lengths)
    scores = _tie_scores(rows, width, seed=19)
    scores[2, 5:] = float("-inf")
    lengths = torch.tensor(raw_lengths, dtype=torch.int32, device=DEVICE)
    active = torch.tensor([width], dtype=torch.int32, device=DEVICE)
    op = IndexerTopK(width, topk, group)
    indices = torch.full((rows, topk), -7, dtype=torch.int32, device=DEVICE)
    values = torch.full((rows, topk), 42.0, dtype=torch.bfloat16, device=DEVICE)
    counts = (
        torch.full((rows,), -7, dtype=torch.int32, device=DEVICE) if group > 1 else None
    )
    op.run(scores, lengths, active, indices, values, counts=counts)
    expected, expected_counts = _ref_topk(scores, raw_lengths, topk, group)
    assert torch.equal(indices, expected)
    for r in range(rows):
        valid = indices[r] >= 0
        assert (values[r, ~valid] == float("-inf")).all()
        if group == 1 and valid.any():
            assert torch.equal(values[r, valid], scores[r, indices[r, valid].long()])
    if counts is not None:
        assert torch.equal(counts, expected_counts)


@pytest.mark.parametrize(
    "width, candidates",
    [
        (CANDIDATE_BLOCKS * CANDIDATE_BLOCK, False),  # one pass (short prefill)
        (CANDIDATE_BLOCKS * CANDIDATE_BLOCK, True),  # one pass (reindex rows)
        (524288, False),  # one merge over 2..32 live lists
    ],
)
def test_topk_partial_extent_compaction(width, candidates):
    """Extents that fill a segment or a merge group only partly, at counts that are
    not multiples of the CTA's threads, keep the score-then-position order exactly:
    compaction spreads the live keys over every thread and counts the ties kept
    before a thread as min(ties needed, ties before it)."""
    raw_lengths = [513, 1000, 2047, 2048, 3073, 4095, 5000, 8191, 12345, 16383]
    if width > CANDIDATE_BLOCKS * CANDIDATE_BLOCK:
        raw_lengths += [2 * 16384 + 5, 7 * 16384 - 3, 31 * 16384 + 700, 32 * 16384]
    rows = len(raw_lengths)
    scores = _tie_scores(rows, width, seed=23)
    lengths = torch.tensor(raw_lengths, dtype=torch.int32, device=DEVICE)
    indices = torch.full((rows, INDEX_TOPK), -7, dtype=torch.int32, device=DEVICE)
    values = torch.empty((rows, INDEX_TOPK), dtype=torch.bfloat16, device=DEVICE)
    op = IndexerTopK(width, INDEX_TOPK, 1, candidates)
    if candidates:
        gen = _gen(29)
        ids = torch.stack(
            [
                torch.randperm(4 * CANDIDATE_BLOCKS, generator=gen, device=DEVICE)[
                    :CANDIDATE_BLOCKS
                ]
                .sort()
                .values
                for _ in range(rows)
            ]
        ).to(torch.int32)
        j = torch.arange(width, device=DEVICE)
        positions = ids[:, j // CANDIDATE_BLOCK] * CANDIDATE_BLOCK + j % CANDIDATE_BLOCK
        op.run(scores, lengths, None, indices, values, gather=ids)
        expected, _ = _ref_topk(scores, raw_lengths, INDEX_TOPK, gather=positions)
    else:
        active = torch.tensor([width], dtype=torch.int32, device=DEVICE)
        op.run(scores, lengths, active, indices, values)
        expected, _ = _ref_topk(scores, raw_lengths, INDEX_TOPK)
    assert torch.equal(indices, expected)



# --------------------------------------------------------------------------
# Sparse MLA
# --------------------------------------------------------------------------


def _pack_swa(kv):
    n = kv.shape[0]
    groups = kv.float().reshape(n, HEAD_DIM // SWA_GROUP, SWA_GROUP)
    exponent = torch.ceil(
        torch.log2(groups.abs().amax(-1).clamp_min(1e-4) / 448.0)
    ).clamp(-126, 127)
    payload = (
        (groups / torch.exp2(exponent).unsqueeze(-1))
        .clamp(-448, 448)
        .to(torch.float8_e4m3fn)
    )
    scales = (exponent + 127).to(torch.uint8)
    return torch.cat(
        [payload.view(torch.uint8).reshape(n, HEAD_DIM), scales], -1
    ).contiguous()


def _pack_idx(kv):
    n = kv.shape[0]
    groups = kv.float().reshape(n, HEAD_DIM // IDX_GROUP, IDX_GROUP)
    scales = (
        (groups.abs().amax(-1).clamp_min(6 * 2**-9) / 6.0)
        .clamp(max=448)
        .to(torch.float8_e4m3fn)
    )
    codes = _e2m1_codes(groups / scales.float().unsqueeze(-1)).reshape(n, HEAD_DIM)
    payload = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return torch.cat([payload, scales.view(torch.uint8)], -1).contiguous()


def _decode_swa(records):
    payload = records[:, :HEAD_DIM].contiguous().view(torch.float8_e4m3fn).float()
    scales = torch.exp2(records[:, HEAD_DIM:].float() - 127.0)
    return (
        payload.reshape(-1, HEAD_DIM // SWA_GROUP, SWA_GROUP) * scales.unsqueeze(-1)
    ).reshape(-1, HEAD_DIM)


def _decode_idx(records):
    packed = records[:, : HEAD_DIM // 2].long()
    codes = torch.stack([packed & 15, packed >> 4], -1).reshape(-1, HEAD_DIM)
    scales = records[:, HEAD_DIM // 2 :].contiguous().view(torch.float8_e4m3fn).float()
    values = _e2m1_values(codes).reshape(-1, HEAD_DIM // IDX_GROUP, IDX_GROUP)
    return (values * scales.unsqueeze(-1)).reshape(-1, HEAD_DIM)


def _ref_mla(q, swa, swa_idx, swa_len, sinks, idx=None, idx_slots=None, idx_len=None):
    rows, heads, _ = q.shape
    out = torch.empty((rows, heads, HEAD_DIM), dtype=torch.float32, device=DEVICE)
    for r in range(rows):
        s = swa_idx[r, : int(swa_len[r])]
        kv = [_decode_swa(swa[s[s >= 0].long()])]
        if idx is not None:
            i = idx_slots[r, : int(idx_len[r])]
            kv.append(_decode_idx(idx[i[i >= 0].long()]))
        kv = torch.cat(kv)
        scores = q[r].float() @ kv.T * HEAD_DIM**-0.5
        top = torch.maximum(scores.max(-1).values if kv.shape[0] else sinks, sinks)
        weights = torch.exp(scores - top[:, None])
        out[r] = weights @ kv / (weights.sum(-1) + torch.exp(sinks - top))[:, None]
    return out.bfloat16()


def _mla_case(idx_width, heads, rows, swa_width=128, swa_page=128, idx_page=128):
    """Random queries, sinks, packed caches and selection lists for ``rows`` rows."""
    gen = _gen(1)
    swa_pages, idx_pages, idx_context = 24, 40, 4096
    q = torch.randn((rows, heads, HEAD_DIM), generator=gen, device=DEVICE).bfloat16()
    sinks = torch.randn((heads,), generator=gen, device=DEVICE)
    swa = _pack_swa(
        torch.randn((swa_pages * swa_page, HEAD_DIM), generator=gen, device=DEVICE)
    )

    def lists(width, extent, min_len):
        lengths = torch.randint(
            min_len, width + 1, (rows,), generator=gen, device=DEVICE, dtype=torch.int32
        )
        chosen = torch.stack(
            [
                torch.randperm(extent, generator=gen, device=DEVICE)[:width]
                for _ in range(rows)
            ]
        )
        keep = torch.arange(width, device=DEVICE) < lengths[:, None]
        return torch.where(keep, chosen, -1).to(torch.int32).contiguous(), lengths

    swa_idx, swa_len = lists(swa_width, swa_pages * swa_page, 1)
    plan = SparseMlaV41Plan(
        heads, swa_width, idx_width, idx_page, swa_page_size=swa_page,
        max_rows=rows, decode_max_rows=rows, split_max_rows=rows,
    )  # fmt: skip
    case = dict(
        plan=plan, q=q, sinks=sinks, swa=swa, swa_idx=swa_idx, swa_len=swa_len,
        swa_page=swa_page, idx_page=idx_page, idx=None,
    )  # fmt: skip
    if idx_width:
        idx = _pack_idx(
            torch.randn((idx_pages * idx_page, HEAD_DIM), generator=gen, device=DEVICE)
        )
        idx_logical, idx_len = lists(idx_width, idx_context, 0)
        table = torch.stack(
            [
                torch.randperm(idx_pages, generator=gen, device=DEVICE)[
                    : idx_context // idx_page
                ]
                for _ in range(rows)
            ]
        ).to(torch.int32)
        case.update(idx=idx, idx_logical=idx_logical, idx_len=idx_len, table=table)
    case.update(
        positions=torch.randint(0, 4096, (rows,), generator=_gen(2), device=DEVICE),
        rope=rope_table(),
    )
    return case


def _idx_slots(case, logical):
    page = case["idx_page"]
    pages = case["table"].long().gather(1, logical.long().clamp_min(0) // page)
    return torch.where(logical >= 0, pages * page + logical.long() % page, -1)


def _mla_run(case, swa_pool=None, idx_pool=None, swa_idx=None, idx_logical=None):
    """Every route's output, from the case's caches unless pools are given."""
    plan, rows = case["plan"], case["q"].shape[0]
    indexed = {}
    if case["idx"] is not None:
        indexed = dict(
            idx_cache=_paged(case["idx"], case["idx_page"])
            if idx_pool is None
            else idx_pool,
            idx_indices=case["idx_logical"] if idx_logical is None else idx_logical,
            idx_lengths=case["idx_len"],
            idx_page_table=case["table"],
        )
    pool = _paged(case["swa"], case["swa_page"]) if swa_pool is None else swa_pool
    outs = {}
    for kernel in plan.kernels:
        out = torch.empty(
            (rows, case["q"].shape[1], HEAD_DIM), dtype=torch.bfloat16, device=DEVICE
        )
        plan.run(
            case["q"],
            pool,
            case["swa_idx"] if swa_idx is None else swa_idx,
            case["swa_len"],
            case["sinks"],
            case["positions"],
            case["rope"],
            out,
            kernel=kernel,
            **indexed,
        )
        outs[kernel] = out
    return outs


def _mla_ref(case, swa=None):
    ref_indexed = {}
    if case["idx"] is not None:
        ref_indexed = dict(
            idx=case["idx"],
            idx_slots=_idx_slots(case, case["idx_logical"]),
            idx_len=case["idx_len"],
        )
    swa = case["swa"] if swa is None else swa
    out = _ref_mla(
        case["q"], swa, case["swa_idx"], case["swa_len"], case["sinks"], **ref_indexed
    )
    return wo_input_reference(out, case["positions"], case["rope"])


@pytest.mark.parametrize("idx_width", [0, 512])
# Heads per rank: TP4 (16), TP3 (24 of 72 padded), TP1 (64).
@pytest.mark.parametrize("heads", [16, 24, 64])
def test_sparse_mla(idx_width, heads, rows=6):
    """Every route's WO-A input, near the reference's: within one E4M3 step (an
    attention output a rounding away from the reference's can land on the next MXFP8
    value), exactly act_quant's values (requantizing changes nothing), the same bits
    on every route."""
    case = _mla_case(idx_width, heads, rows)
    outs = _mla_run(case)
    ref = _mla_ref(case)
    torch.testing.assert_close(
        outs["extend"].float(), ref.float(), rtol=0.13, atol=2e-2
    )
    flat = outs["extend"].view(rows, -1)
    assert torch.equal(mxfp8_values(flat).bfloat16(), flat)
    for kernel, out in outs.items():
        assert torch.equal(out, outs["extend"]), f"{kernel} differs from extend"


# Heads per node on eight, four and two nodes.
@pytest.mark.parametrize("heads", [8, 16, 32])
@pytest.mark.parametrize("idx_width", [0, 512])
def test_sparse_mla_bits_do_not_depend_on_heads_per_node(idx_width, heads, rows=6):
    """Split prefill runs all 64 heads of its rows on one node; every other step runs
    each node's own heads. One prompt can take either path, so both must give the
    same bits, on the plan each node count gets by default."""
    case = _mla_case(idx_width, 64, rows)
    full = _mla_run(case)["extend"]
    plan = SparseMlaV41Plan(
        heads, case["swa_idx"].shape[1], idx_width, case["idx_page"],
        swa_page_size=case["swa_page"], max_rows=rows,
    )  # fmt: skip
    for first in range(0, 64, heads):
        part = slice(first, first + heads)
        node = {
            **case,
            "plan": plan,
            "q": case["q"][:, part].contiguous(),
            "sinks": case["sinks"][part].contiguous(),
        }
        for kernel, out in _mla_run(node).items():
            want = full[:, part].contiguous().view(torch.int16)
            differ = int((out.view(torch.int16) != want).sum())
            assert differ == 0, (
                f"{kernel}, heads {first}..{first + heads - 1}: {differ} of "
                f"{want.numel()} values differ from the 64-head kernel"
            )


def _selected(slots, lengths):
    """The slots any row selects within its length."""
    keep = torch.arange(slots.shape[1], device=DEVICE) < lengths[:, None].long()
    return torch.unique(slots[keep & (slots >= 0)].long())


def _poisoned_pool(records, page_size):
    """``_paged`` with the padding and the other layers' pages all ``0xFF``."""
    slots, record_bytes = records.shape
    pages = slots // page_size
    pool = _page_buffer(pages, page_size * record_bytes, fill=0xFF)
    pool[:, : page_size * record_bytes] = records.view(pages, -1)
    return pool


@pytest.mark.parametrize("idx_width", [0, 512])
def test_sparse_mla_reads_only_selected_records(idx_width, heads=16, rows=6):
    """DeepSeek's ``sparse_attn`` loads zeros for slots it does not select. Here every
    record no row selects is poisoned (``0xFF`` bytes: NaN payloads and the largest
    scale), page 0, the padding and the other layers' pages included, and each list
    points past its length at poisoned records: every route keeps the clean bits.
    A masked record that reached the arithmetic would turn its row NaN, since a zero
    weight times NaN is NaN."""
    case = _mla_case(idx_width, heads, rows)
    # Masked slots clamp to record 0, so no row may select it.
    case["swa_idx"][case["swa_idx"] == 0] = -1
    if idx_width:
        case["idx_logical"][_idx_slots(case, case["idx_logical"]) == 0] = -1
    clean = _mla_run(case)

    def poison(records, used):
        records = records.clone()
        unused = torch.ones(records.shape[0], dtype=torch.bool, device=DEVICE)
        unused[used] = False
        assert unused[0]
        records[unused] = 0xFF
        return records, unused.nonzero().flatten()

    swa, swa_unused = poison(case["swa"], _selected(case["swa_idx"], case["swa_len"]))
    swa_idx = case["swa_idx"].clone()
    past = torch.arange(swa_idx.shape[1], device=DEVICE) >= case["swa_len"][:, None]
    swa_idx[past] = int(swa_unused[-1])
    kwargs = dict(swa_pool=_poisoned_pool(swa, case["swa_page"]), swa_idx=swa_idx)
    if idx_width:
        used = _selected(_idx_slots(case, case["idx_logical"]), case["idx_len"])
        idx, idx_unused = poison(case["idx"], used)
        logical = case["idx_logical"].clone()
        everything = torch.arange(
            case["table"].shape[1] * case["idx_page"], device=DEVICE
        )
        physical = _idx_slots(case, everything.expand(rows, -1))
        for r in range(rows):
            # A logical position of this row whose record is poisoned.
            spare = everything[torch.isin(physical[r], idx_unused[1:])][-1]
            logical[r, int(case["idx_len"][r]) :] = int(spare)
        kwargs.update(
            idx_pool=_poisoned_pool(idx, case["idx_page"]), idx_logical=logical
        )
    for kernel, out in _mla_run(case, **kwargs).items():
        assert torch.equal(out, clean[kernel]), f"{kernel} read an unselected record"


@pytest.mark.parametrize("heads", [16, 24])
def test_sparse_mla_reads_only_live_pages(heads, rows=6):
    """The TileLang metadata writes a row's indexed page table only over the pages of
    its visible entries (``tilelang.metadata.decode_metadata``), which hold every
    position the row selects. The sparse MLA looks up no other column for a lane it
    keeps: with every other column poisoned and each list pointing past its length
    into them, every route keeps the clean bits."""
    case = _mla_case(512, heads, rows)
    page, width = case["idx_page"], case["idx_logical"].shape[1]
    gen = _gen(13)
    visible = [1, 130, 700, 1500, 2600, 4096][:rows]
    logical = torch.full_like(case["idx_logical"], -1)
    lengths = torch.zeros_like(case["idx_len"])
    for r, seen in enumerate(visible):
        n = min(seen, width, 1 + r * 97)
        logical[r, :n] = torch.randperm(seen, generator=gen, device=DEVICE)[:n].to(
            torch.int32
        )
        lengths[r] = n
    case.update(idx_logical=logical, idx_len=lengths)
    clean = _mla_run(case)
    seen = torch.tensor(visible, dtype=torch.int32, device=DEVICE)
    case["table"] = _poison_past_live(case["table"], seen, page)
    # Lanes past each list's length look up the first poisoned column (a row whose
    # pages are all live keeps its -1 lanes).
    live = (seen.long() + page - 1) // page
    lanes = torch.arange(width, device=DEVICE)[None, :]
    past = lanes >= lengths[:, None]
    dead = (live[:, None] * page + lanes % page).to(torch.int32)
    poisoned = torch.where(
        past & (live[:, None] < case["table"].shape[1]), dead, logical
    )
    for kernel, out in _mla_run(case, idx_logical=poisoned).items():
        assert torch.equal(out, clean[kernel]), f"{kernel} looked up a dead page"


def test_sparse_mla_selected_nan_reaches_its_rows(heads=16, rows=6):
    """A NaN in a selected key makes every head of each row that selects it NaN, as
    in the reference's softmax, and leaves the other rows' bits alone."""
    case = _mla_case(0, heads, rows)
    clean = _mla_run(case)
    slot = int(case["swa_idx"][0, 0])
    swa = case["swa"].clone()
    swa[slot, 0] = 0x7F  # E4M3 NaN
    keep = (
        torch.arange(case["swa_idx"].shape[1], device=DEVICE) < case["swa_len"][:, None]
    )
    hit = ((case["swa_idx"] == slot) & keep).any(1).nonzero().flatten().tolist()
    assert 0 in hit
    ref = _mla_ref(case, swa)
    for kernel, out in _mla_run(case, swa_pool=_paged(swa, case["swa_page"])).items():
        assert_same_nonfinite(out, ref, f"{kernel}: ")
        assert_rows_nan(out, hit, f"{kernel}: ")
        assert_other_rows_equal(out, clean[kernel], hit, f"{kernel}: ")


# Heads per rank: TP4 (16), TP3 (24 of 72 padded).
@pytest.mark.parametrize("heads", [16, 24])
@pytest.mark.parametrize("keys", [1, 2, 3, 8])
def test_sparse_mla_routes_short_rows(heads, keys, rows=1024, swa_width=128, page=128):
    """A prompt's first rows attend to a few keys. On the SWA-only layer (one segment)
    extend's fold starts from the constant state; every route must round alike (FOLD)."""
    gen = _gen(keys)
    swa_pages = 24
    q = torch.randn((rows, heads, HEAD_DIM), generator=gen, device=DEVICE).bfloat16()
    sinks = torch.randn((heads,), generator=gen, device=DEVICE)
    swa = _pack_swa(
        torch.randn((swa_pages * page, HEAD_DIM), generator=gen, device=DEVICE)
    )
    swa_idx = torch.full((rows, swa_width), -1, dtype=torch.int32, device=DEVICE)
    swa_idx[:, :keys] = torch.randint(
        0, swa_pages * page, (rows, keys), generator=gen, device=DEVICE, dtype=torch.int32
    )
    swa_len = torch.full((rows,), keys, dtype=torch.int32, device=DEVICE)
    plan = SparseMlaV41Plan(
        heads, swa_width, 0, page, swa_page_size=page,
        max_rows=rows, decode_max_rows=rows, split_max_rows=rows,
    )  # fmt: skip
    pool = _paged(swa, page)
    positions = torch.randint(0, 4096, (rows,), generator=gen, device=DEVICE)
    table = rope_table()
    outs = {}
    for kernel in plan.kernels:
        out = torch.empty((rows, heads, HEAD_DIM), dtype=torch.bfloat16, device=DEVICE)
        plan.run(q, pool, swa_idx, swa_len, sinks, positions, table, out, kernel=kernel)
        outs[kernel] = out
    for kernel, out in outs.items():
        differ = int((out.view(torch.int16) != outs["extend"].view(torch.int16)).sum())
        assert differ == 0, f"{kernel} differs from extend in {differ} elements"


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
def _wo_input_kernel(heads: int, block_heads: int, threads: int):
    """``wo_input`` alone on ``[rows, heads, 512]`` BF16 rows, ``block_heads`` heads per
    CTA, compiled as the sparse MLA kernels are (fast math)."""
    rows, positions_max = T.dynamic("rows, positions_max")
    blocks = block_heads * HEAD_DIM // 32

    @T.prim_func
    def kernel(
        Src: T.Tensor([rows, heads, HEAD_DIM], T.bfloat16),
        Positions: T.Tensor([rows], T.int64),
        CosSin: T.Tensor([positions_max, ROPE_DIM], T.float32),
        Out: T.Tensor([rows, heads, HEAD_DIM], T.bfloat16),
    ):
        with T.Kernel(heads // block_heads, rows, threads=threads) as (hb, row):
            S = T.alloc_shared([block_heads, HEAD_DIM], T.bfloat16)
            X = T.alloc_fragment([blocks, 32], T.float32)
            amax = T.alloc_fragment([blocks], T.float32)
            inv = T.alloc_fragment([blocks], T.float32)
            scale = T.alloc_fragment([blocks], T.float32)
            h0 = hb * block_heads
            T.copy(Src[row, h0 : h0 + block_heads, :], S)
            wo_input(S, block_heads, Positions[row], CosSin, X, amax, inv, scale)
            T.copy(S, Out[row, h0 : h0 + block_heads, :])

    return kernel


# The extend kernel's head blocks (16 heads / 128 threads, 32 heads / 256 threads)
# and the decode merge's (one head, 128 threads).
@pytest.mark.parametrize(("block_heads", "threads"), [(16, 128), (32, 256), (1, 128)])
def test_wo_input_is_the_reference_rotation_and_act_quant(block_heads, threads):
    """The sparse MLA's output store gives WO-A's input bit for bit as the reference
    prepares it: the inverse rotation in BF16, then per_token_cast's values
    (byte-identical to act_quant), blocks below the amax floor and a wide range of
    magnitudes included."""
    rows, heads = 37, 64
    gen = _gen(21)
    o = torch.randn((rows, heads, HEAD_DIM), generator=gen, device=DEVICE)
    exponents = torch.randint(
        -24, 8, (rows, heads, HEAD_DIM // 32, 1), generator=gen, device=DEVICE
    )
    o *= torch.exp2(exponents).repeat_interleave(32, -1).view(rows, heads, HEAD_DIM)
    o = o.bfloat16()
    o[::7, ::5] *= 1e-7  # blocks below the amax floor
    positions = torch.randint(0, 4096, (rows,), generator=gen, device=DEVICE)
    table = rope_table()
    out = torch.empty_like(o)
    _wo_input_kernel(heads, block_heads, threads)(o, positions, table, out)
    want = wo_input_reference(o, positions, table)
    differ = int((out.view(torch.int16) != want.view(torch.int16)).sum())
    assert differ == 0, f"{differ} of {out.numel()} values differ from the reference"


def test_sparse_mla_plan_routes_right_sizes_head_block_and_decode_waves(monkeypatch):
    """16-head ranks (TP3 rank 2 and TP4) use a 16-head, 128-thread block in extend
    and decode instead of padding to 32 heads / 256 threads, and multi-segment layers
    keep segment-split decode until unsplit extend fills one wave of SMs."""
    from types import SimpleNamespace

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(multi_processor_count=48),
    )
    r16 = SparseMlaV41Plan.routes(16, 128, 512, 128, swa_page_size=128, max_rows=2048)
    assert r16.segments == 5
    assert r16.split_max_rows == 9
    assert r16.decode_max_rows == 32
    assert r16.kernels["extend"][2]["block_H"] == 16
    assert r16.kernels["extend"][2]["threads"] == 128
    assert r16.kernels["decode"][2]["block_H"] == 16
    assert r16.kernels["decode"][2]["threads"] == 128
    assert r16.kernels["decode"][2].get("skip_inactive", True) is True
    assert r16.kernels["split"][2]["block_H"] == 16
    assert r16.kernels["split"][2]["threads"] == 128
    assert r16.kernels["split"][2].get("skip_inactive", True) is True

    r24 = SparseMlaV41Plan.routes(24, 128, 512, 128, swa_page_size=128, max_rows=2048)
    assert r24.segments == 5
    assert r24.split_max_rows == 0
    assert r24.decode_max_rows == 24
    assert "split" not in r24.kernels
    assert r24.kernels["extend"][2]["block_H"] == 32
    assert r24.kernels["extend"][2]["threads"] == 256
    assert r24.kernels["decode"][2]["block_H"] == 32
    assert r24.kernels["decode"][2]["threads"] == 256
    assert r24.kernels["decode"][2].get("skip_inactive", True) is True

    r24_explicit = SparseMlaV41Plan.routes(
        24,
        128,
        512,
        128,
        swa_page_size=128,
        max_rows=2048,
        decode_max_rows=28,
        split_max_rows=4,
    )
    assert r24_explicit.split_max_rows == 4
    assert r24_explicit.decode_max_rows == 28
    assert r24_explicit.kernels["split"][2]["block_H"] == 16
    assert r24_explicit.kernels["split"][2]["threads"] == 128
    assert r24_explicit.kernels["split"][2].get("skip_inactive", True) is True

    swa24 = SparseMlaV41Plan.routes(24, 128, 0, 128, swa_page_size=128, max_rows=2048)
    assert swa24.segments == 1
    assert swa24.split_max_rows == 0
    assert swa24.decode_max_rows == 0
    assert list(swa24.kernels) == ["extend"]

    # TP1 (64 heads) and TP2 (32 heads) at the served 512 indexed keys, five segments.
    for heads, decode, compact in ((64, 8, 12), (32, 18, 24)):
        routes = SparseMlaV41Plan.routes(heads, 128, 512, 128, swa_page_size=128, max_rows=2048)
        assert routes.segments == 5
        assert (routes.split_max_rows, routes.decode_max_rows, routes.extend_compact_max_rows) == (4, decode, compact)

    # Steps without a copied draft split up to more rows, and only while the flag is set.
    for heads, drafted, usual in ((64, (12,), "extend_compact"), (32, (24,), "extend_compact"), (24, (30, 36), "extend"), (16, (), None)):
        routes = SparseMlaV41Plan.routes(heads, 128, 512, 128, swa_page_size=128, max_rows=2048)
        assert routes.drafted_rows == drafted
        plan = SparseMlaV41Plan.__new__(SparseMlaV41Plan)
        plan.__dict__.update(vars(routes))
        kernels = {rows: plan.kernel_for(rows) for rows in range(1, 65)}
        assert all(kernels[rows] == usual for rows in drafted)
        with monkeypatch.context() as patch:
            patch.setattr(SparseMlaV41Plan, "drafted_step", True)
            assert {rows: plan.kernel_for(rows) for rows in range(1, 65)} == kernels | {rows: "decode" for rows in drafted}
        if drafted:
            assert plan.scratch_specs(max(drafted), "decode")[0][0][0] == max(drafted)
    assert SparseMlaV41Plan.routes(24, 192, 0, 256, swa_page_size=128, max_rows=2048).drafted_rows == ()  # the drafter's window
    assert [drafted_step_rows(ranks) for ranks in (1, 2, 3, 4)] == [(12,), (24,), (30, 36), ()]

    # TP1 (64 heads) and TP2 (32 heads) on full 17-segment layers (swa=128, idx=2048).
    r64 = SparseMlaV41Plan.routes(64, 128, 2048, 64, swa_page_size=1, max_rows=2048)
    assert r64.segments == 17
    assert r64.split_max_rows == 6
    assert r64.decode_max_rows == 6
    assert r64.extend_compact_max_rows == 12
    assert r64.kernels["split"][2]["block_H"] == 16
    assert r64.kernels["split"][2]["compact_smem"] is True
    assert r64.kernels["extend_compact"][2]["block_H"] == 16
    assert r64.kernels["extend_compact"][2]["threads"] == 128
    assert r64.kernels["extend_compact"][2]["compact_smem"] is True

    r32 = SparseMlaV41Plan.routes(32, 128, 2048, 64, swa_page_size=1, max_rows=2048)
    assert r32.segments == 17
    assert r32.split_max_rows == 12
    assert r32.decode_max_rows == 12
    assert r32.extend_compact_max_rows == 24
    assert r32.kernels["split"][2]["block_H"] == 16
    assert r32.kernels["split"][2]["threads"] == 128
    assert r32.kernels["split"][2]["compact_smem"] is True
    assert r32.kernels["extend_compact"][2]["block_H"] == 16
    assert r32.kernels["extend_compact"][2]["threads"] == 128
    assert r32.kernels["extend_compact"][2]["compact_smem"] is True


@pytest.mark.parametrize("idx_width", [0, 512])
def test_sparse_mla_plans_share_one_arithmetic(monkeypatch, idx_width):
    """``block_I`` and ``segment_chunks`` decide how attention rounds, so every node
    count's plan, and split prefill's 64-head plan, must use the same kernel with the
    same values."""
    from types import SimpleNamespace

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(multi_processor_count=48),
    )
    options = dict(swa_page_size=128, max_rows=2048, emit_mxfp8=True)
    plans = {
        heads: SparseMlaV41Plan.routes(heads, 128, idx_width, 128, **options)
        for heads in (8, 16, 24, 32, 64)
    }
    plans["split prefill"] = SparseMlaV41Plan.routes(
        64, 128, idx_width, 128, decode_max_rows=0, split_max_rows=0,
        apply_q_rope=True, **options,
    )  # fmt: skip
    arithmetic = {
        (name, kernel): (function, kwargs["block_I"], kwargs["segment_chunks"])
        for name, plan in plans.items()
        for kernel, (function, _args, kwargs) in plan.kernels.items()
    }
    want = arithmetic[16, "extend"]
    assert {k: v for k, v in arithmetic.items() if v != want} == {}
    # Eight heads run padded in the 16-head block, so they change kernels at its rows.
    assert plans[8].segments == plans[16].segments
    assert plans[8].decode_max_rows == plans[16].decode_max_rows
    assert plans[8].split_max_rows == plans[16].split_max_rows


@pytest.mark.parametrize("heads", [16, 24])
def test_sparse_mla_short_indexed_segments_match_across_routes(heads, rows=6):
    """Ragged indexed lengths spanning 0..300 exercise 1..4 active segments per row
    in extend (active_segs), decode (skip_inactive=True), and split
    (skip_inactive=True); all three routes must match bit for bit."""
    case = _mla_case(512, heads, rows)
    case["idx_len"] = torch.tensor(
        [0, 17, 64, 128, 129, 300][:rows], dtype=torch.int32, device=DEVICE
    )
    outs = _mla_run(case)
    ref = _mla_ref(case)
    torch.testing.assert_close(
        outs["extend"].float(), ref.float(), rtol=0.13, atol=2e-2
    )
    for kernel, out in outs.items():
        assert torch.equal(out, outs["extend"]), f"{kernel} differs from extend"


def test_sparse_mla_tp3_default_cutoff_matches_forced_routes():
    """Default 24-head TP3 plan caps decode at 2 waves without split, and matches
    forced extend bit-for-bit on both sides of the decode_max_rows cutoff."""
    sms = torch.cuda.get_device_properties(DEVICE).multi_processor_count
    expected_cutoff = max(1, round(24 * sms / 48))
    if expected_cutoff < 1:
        pytest.skip(f"needs at least 3 SMs, got {sms}")

    rows_ext = expected_cutoff + 1
    rows_dec = min(6, expected_cutoff)
    plan = SparseMlaV41Plan(24, 128, 512, 128, swa_page_size=128, max_rows=rows_ext + 3)
    assert plan.split_max_rows == 0
    assert plan.decode_max_rows == expected_cutoff
    assert "split" not in plan.kernels
    assert plan.kernel_for(expected_cutoff) == "decode"
    assert plan.kernel_for(rows_ext) == "extend"

    case = _mla_case(512, 24, rows_ext)
    case["idx_len"][0] = 0
    swa_pool = _paged(case["swa"], case["swa_page"])
    idx_pool = _paged(case["idx"], case["idx_page"])

    out_auto_ext = torch.empty((rows_ext, 24, HEAD_DIM), dtype=torch.bfloat16, device=DEVICE)
    out_forced_ext = torch.empty_like(out_auto_ext)
    ext_kwargs = dict(
        idx_cache=idx_pool,
        idx_indices=case["idx_logical"],
        idx_lengths=case["idx_len"],
        idx_page_table=case["table"],
    )
    plan.run(
        case["q"], swa_pool, case["swa_idx"], case["swa_len"],
        case["sinks"], case["positions"], case["rope"], out_auto_ext, **ext_kwargs,
    )
    plan.run(
        case["q"], swa_pool, case["swa_idx"], case["swa_len"],
        case["sinks"], case["positions"], case["rope"], out_forced_ext, kernel="extend", **ext_kwargs,
    )
    assert torch.equal(out_auto_ext, out_forced_ext)

    out_auto_dec = torch.empty((rows_dec, 24, HEAD_DIM), dtype=torch.bfloat16, device=DEVICE)
    out_dec_ext = torch.empty_like(out_auto_dec)
    dec_kwargs = dict(
        idx_cache=idx_pool,
        idx_indices=case["idx_logical"][:rows_dec],
        idx_lengths=case["idx_len"][:rows_dec],
        idx_page_table=case["table"][:rows_dec],
    )
    plan.run(
        case["q"][:rows_dec], swa_pool, case["swa_idx"][:rows_dec], case["swa_len"][:rows_dec],
        case["sinks"], case["positions"][:rows_dec], case["rope"], out_auto_dec, **dec_kwargs,
    )
    plan.run(
        case["q"][:rows_dec], swa_pool, case["swa_idx"][:rows_dec], case["swa_len"][:rows_dec],
        case["sinks"], case["positions"][:rows_dec], case["rope"], out_dec_ext, kernel="extend", **dec_kwargs,
    )
    assert torch.equal(out_auto_dec, out_dec_ext)


def test_indexer_score_vectorizes_kpool_loads_and_coschedules_dense_rows():
    """Dense and candidate score kernels load 64-byte E2M1 key rows via 16-byte uint4
    loads with a single PageTable lookup per position, and dense mode co-schedules
    persistent CTA columns across rows in the grid."""
    from spark_ds41.tilelang.indexer import indexer_score_v41

    dense_src = indexer_score_v41(32768, 256, candidates=False).get_kernel_source()
    dense_hdr, dense_body = dense_src.split("__global__", 1)
    assert "__tl_load_k_shared_dense(" in dense_hdr
    assert "__tl_score_rows_dense_fast<4>(" in dense_body
    assert "((rows + 3) >> 2)" in dense_body
    assert "((rows + 1) >> 1)" in dense_body
    assert "__tl_score_rows_dense_fast<2>(" in dense_body
    assert "contrib_bf16" in dense_hdr
    assert "((sub * 64 + p_row) * 40" in dense_hdr
    assert "__tl_score_row_candidates_fast(" not in dense_body
    assert "__tl_reduce_store_scores_candidates(" not in dense_body

    cand_src = indexer_score_v41(16384, 256, candidates=True).get_kernel_source()
    cand_hdr, cand_body = cand_src.split("__global__", 1)
    assert "cp_async_gs_conditional<16>" in cand_body
    assert "__shfl_xor_sync" in cand_body
    assert "__shfl_sync" in cand_body
    assert "__syncthreads()" not in cand_body
    assert "__tl_load_k_shared_candidates(" not in cand_hdr
    assert "__tl_reduce_store_scores_candidates(" not in cand_hdr
    assert "__tl_score_row_candidates_fast(" not in cand_body
    assert "__tl_score_rows_dense_fast<" not in cand_body


@pytest.mark.parametrize("rows", [1, 2, 3, 5, 6, 8, 64, 65])
def test_indexer_dense_paired_row_tile_reuse(rows, context=2048, page_size=64):
    """Dense score kernels bit-exactly match the reference across <2> decode batches,
    <4> prefill batches with an odd remainder row, and shared consecutive page tables."""
    inp = _index_inputs(rows, context, page_size, seed=100 + rows)
    for pair_base in range(0, rows - 1, 2):
        inp["page_table"][pair_base + 1].copy_(inp["page_table"][pair_base])
        inp["lengths"][pair_base + 1] = inp["lengths"][pair_base]
    width = (context + page_size - 1) // page_size * page_size
    plan = IndexerV41Plan(width, page_size)
    _, scores = plan.run(
        *(
            inp[k]
            for k in (
                "q_packed",
                "q_scales",
                "weights",
                "pool",
                "page_table",
                "lengths",
                "active",
            )
        )
    )
    extent = _dense_extent(inp, width)
    ref = _ref_scores(
        inp, page_size, extent, lambda r: torch.arange(extent[r], device=DEVICE)
    )
    for r in range(rows):
        assert torch.equal(scores[r, : extent[r]], ref[r]), f"row {r} scores differ"


def test_sparse_mla_bf16x2_dequant_exact_and_codegen():
    """Exhaustive verification that E2M1 x E4M3 and E4M3 x UE8M0 products in BF16
    are bit-identical to FP32-rounded-to-BF16 across all non-NaN inputs, and that
    sparse_mla_fwd_v41 lowers dequant_swa and dequant_idx to packed BF16x2 casts
    and HMUL2.BF16_V2 (tl::mul2) without FP32 conversion detours."""
    e2m1_vals = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=DEVICE,
    )
    e4m3_bytes = torch.tensor(
        [b for b in range(256) if b not in (0x7F, 0xFF)],
        dtype=torch.uint8,
        device=DEVICE,
    )
    e4m3_f32 = e4m3_bytes.view(torch.float8_e4m3fn).float()

    idx_f32_to_bf16 = (e2m1_vals[:, None] * e4m3_f32[None, :]).bfloat16()
    idx_bf16 = e2m1_vals.bfloat16()[:, None] * e4m3_f32.bfloat16()[None, :]
    assert torch.equal(idx_f32_to_bf16.view(torch.uint16), idx_bf16.view(torch.uint16))

    ue8m0_exp = torch.arange(0, 254, dtype=torch.int32, device=DEVICE)
    ue8m0_f32 = (ue8m0_exp << 23).view(torch.float32)
    ue8m0_bf16 = (ue8m0_exp.to(torch.int16) << 7).view(torch.bfloat16)
    swa_f32_to_bf16 = (e4m3_f32[:, None] * ue8m0_f32[None, :]).bfloat16()
    swa_bf16 = e4m3_f32.bfloat16()[:, None] * ue8m0_bf16[None, :]
    assert torch.equal(swa_f32_to_bf16.view(torch.uint16), swa_bf16.view(torch.uint16))

    plan = SparseMlaV41Plan(
        16, 128, 512, 128, swa_page_size=128, max_rows=6, decode_max_rows=6, split_max_rows=6
    )
    cu = plan.kernels["split"].get_kernel_source()
    assert "__tl_cvt_e4m3x2_to_bfloat162" in cu
    assert "__tl_cvt_fp4x2_to_bfloat162" in cu
    assert "tl::mul2" in cu
    assert "__tl_cvt_fp4x2_to_float2" not in cu


def test_tilelang_templates_are_fixed_once_and_whole(tmp_path):
    from spark_ds41.tilelang import sparse_mla

    fp4, fp8 = tmp_path / "cuda_fp4.h", tmp_path / "cuda_fp8.h"
    fp4.write_text(f"// before\n{sparse_mla._FP4_TO_BF16}\n// after\n")
    fp8.write_text(f"// before\n{sparse_mla._FP8_TO_BF16_BY_HALF}// after\n")
    sparse_mla._fix_tilelang_templates(tmp_path)
    assert fp4.read_text() == (
        f"// before\n{sparse_mla._FP4_TO_BF16_DIRECT}\n// after\n"
    )
    assert fp8.read_text() == "// before\n// after\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == [fp4.name, fp8.name]

    # Every later process leaves the files alone, so none changes under a compile.
    files = [(path.stat().st_ino, path.stat().st_mtime_ns) for path in (fp4, fp8)]
    sparse_mla._fix_tilelang_templates(tmp_path)
    assert files == [(p.stat().st_ino, p.stat().st_mtime_ns) for p in (fp4, fp8)]

    # Importing the module did the same to the TileLang the kernels compile with.
    installed = Path(tilelang.__file__).resolve().parent / "src/tl_templates/cuda"
    assert sparse_mla._FP4_TO_BF16_DIRECT in (installed / fp4.name).read_text()
    assert sparse_mla._FP8_TO_BF16_BY_HALF not in (installed / fp8.name).read_text()
