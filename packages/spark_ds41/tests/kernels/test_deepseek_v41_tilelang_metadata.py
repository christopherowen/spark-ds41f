# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 TileLang sparse-MLA metadata against torch references of its
contracts, exactly: every row a launch writes, and the rows it must leave alone.

The page tables equal the references over each row's live pages (those of its
visible entries); their other columns keep what the buffer held."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

if not (
    current_platform.is_cuda() and current_platform.is_device_capability_family(120)
):
    pytest.skip("TileLang V4.1 kernels target SM120/SM121", allow_module_level=True)

pytest.importorskip("tilelang")

from spark_ds41.tilelang import metadata  # noqa: E402

DEVICE = "cuda"
R, CAP, COLS = 16, 1024, 40
BLOCK = 128  # tokens' rows a program covers


def _step(lengths, seed, padding=5):
    g = torch.Generator().manual_seed(seed)
    starts = [0]
    for n in lengths:
        starts.append(starts[-1] + n)
    nr, nt = len(lengths), starts[-1] + padding
    qsl = torch.full((R + 1,), starts[-1], dtype=torch.int32)
    qsl[: nr + 1] = torch.tensor(starts, dtype=torch.int32)
    seq = torch.zeros(R, dtype=torch.int32)
    seq[:nr] = torch.tensor([n + int(torch.randint(0, 900, (1,), generator=g))
                             for n in lengths], dtype=torch.int32)  # fmt: skip
    seq[1 % max(nr, 1)] = 0 if nr > 1 else seq[0]  # a negative first position
    table = torch.randint(0, 500, (R, COLS + 8), generator=g, dtype=torch.int32)
    table[:, 3] = 0  # holes
    slots = torch.randint(-1, 10**6, (CAP,), generator=g)
    tensors = dict(qsl=qsl, seq=seq, table=table[:, :COLS], slots=slots)
    return {k: v.to(DEVICE) for k, v in tensors.items()}, nr, nt


STEPS = [[1], [6] * 16, [3, 0, 5, 1, 2, 6], [700], [200, 1, 300]]


# --- Torch references of the contracts, in int64 on the host -----------------


def _host(*tensors):
    return [t.cpu().long() for t in tensors]


def _ref_requests(s, nr, nt):
    """Each of the R + 1 request starts (``nt`` past the last request), each
    request's first position (-1 past the last), and (tokens, requests)."""
    qsl, seq = _host(s["qsl"], s["seq"])
    starts = torch.where(torch.arange(R + 1) <= nr, qsl, nt)
    live = torch.arange(R) < nr
    ends = torch.where(live, qsl[1:], nt)
    positions = torch.where(live, seq - (ends - starts[:R]), -1)
    return starts, positions, torch.tensor([nt, nr])


def _ref_tokens(s, nr, nt, page, ratio, circular):
    """Each token row of the first ``max(1, ceil(nt / BLOCK))`` blocks: its position
    and request (-1 when it belongs to none, its position is negative or, outside
    a ring, the worker gave it no slot), the cache slot it writes (-1 when it
    emits nothing: the page is a hole or past the table, the ratio's group is not
    complete, or, in a ring, an earlier row of a long prefill would race later
    writers) and its visible length ((position + 1) / ratio, 0 when invalid). Rows
    past those blocks are left alone (None)."""
    qsl, seq, table, input_slots = _host(s["qsl"], s["seq"], s["table"], s["slots"])
    cover = min(CAP, max(1, -(-nt // BLOCK)) * BLOCK)
    t = torch.arange(cover)
    # The first request whose rows end past t: as many as end at or before it.
    req = torch.searchsorted(qsl[1 : nr + 1].contiguous(), t, right=True)
    valid = (t < nt) & (req < nr)
    r = req.clamp(max=R - 1)
    start, end = qsl[r], qsl[r + 1]
    pos = seq[r] - (end - start) + t - start
    valid &= pos >= 0
    if not circular:
        valid &= torch.where(t < nt, input_slots[t], -1) >= 0
    logical = torch.where(valid, pos, 0) // ratio
    column = torch.zeros_like(logical) if circular else logical // page
    valid &= column < table.shape[1]
    block = torch.where(valid, table[r, column.clamp(max=table.shape[1] - 1)], 0)
    valid &= block > 0
    emit = valid & ((torch.where(valid, pos, 0) + 1) % ratio == 0)
    if circular:
        emit &= t >= end - page
    return (
        torch.where(valid, pos, -1),
        torch.where(valid, req, -1),
        torch.where(emit, block * page + logical % page, -1),
        torch.where(valid, (pos + 1) // ratio, 0),
    )


def _ref_chunk(pos, reqs, table, visible, qsl, request_positions, offset, rows,
               width, page, window, draft, replay_start, draft_block=0):  # fmt: skip
    """Rows ``offset:offset + rows``: each row's window of physical SWA slots (-1 in
    holes and past its length), its length (clamped to ``width``; 0 when its
    request or position is invalid) and its indexed length (visible, at most 512).
    A draft row's window is its request's: prefix plus the request's rows, or its
    first ``draft_block`` rows when the row is one of them. With
    ``replay_start``, every window starts no earlier than its request's."""
    pos, reqs, table, visible, qsl, request_positions = _host(
        pos, reqs, table, visible, qsl, request_positions
    )
    row = torch.arange(rows) + offset
    req, p = reqs[row], pos[row]
    valid = (req >= 0) & (p >= 0)
    r = torch.where(valid, req, 0)
    if draft:
        first, end = qsl[r] * valid, qsl[r + 1] * valid
        if draft_block:
            in_block = row - first < draft_block
            end = torch.where(in_block, torch.minimum(end, first + draft_block), end)
        prefix = request_positions[r] * valid
        start = (prefix - window).clamp(min=0)
    else:
        start = (p + 1 - window).clamp(min=0)
    if replay_start is not None:
        start = torch.maximum(start, replay_start.cpu().long()[r] * valid)
    length = prefix + end - first - start if draft else p + 1 - start
    length = torch.where(valid, length.clamp(0, width), 0)
    col = torch.arange(width)
    logical = start[:, None] + col
    live = valid[:, None] & (logical >= 0) & (col < length[:, None])
    column = torch.where(live, logical // page, 0)
    assert int(column.max()) < table.shape[1]  # no read past a table row
    page_id = torch.where(live, table[r[:, None], column], -1)
    swa = torch.where(live & (page_id > 0), page_id * page + logical % page, -1)
    top = torch.where(valid, visible[row].clamp(0, 512), 0)
    return swa, length, top


def _ref_pages(reqs, table, offset, rows, width, read_width):
    """Rows ``offset:offset + rows``: each row's request's page table, ``width``
    columns, -1 in holes (vLLM's block zero), past ``read_width`` and for rows
    without a request."""
    reqs, table = _host(reqs, table)
    req = reqs[torch.arange(rows) + offset]
    col = torch.arange(width)
    live = (req >= 0)[:, None] & (col < read_width)
    page = torch.where(
        live, table[req.clamp(min=0)[:, None], col.clamp(max=table.shape[1] - 1)], -1
    )
    return torch.where(page > 0, page, -1)


def _rows_equal(actual, expected, rows, sentinel=7):
    """``actual``'s first rows equal the reference, and the rest are untouched."""
    actual = actual.cpu().long()
    assert torch.equal(actual[:rows], expected)
    assert bool((actual[rows:] == sentinel).all())


def _live_columns(reqs, visible, offset, rows, page, read_width, width):
    """Each of ``rows`` rows' live page-table columns: the pages of its visible
    entries, at most the table's width, none for a row without a request."""
    reqs, visible = _host(reqs, visible)
    row = torch.arange(rows) + offset
    live = (visible[row].clamp(min=0) + page - 1) // page
    live = live.clamp(max=min(read_width, width))
    return torch.where(reqs[row] >= 0, live, 0)


def _live_equal(actual, expected, live, rows, sentinel=7):
    """``actual`` equals the reference on each of its first rows' ``live``
    columns, and every other element is untouched."""
    actual = actual.cpu().long()
    inside = torch.zeros_like(actual, dtype=torch.bool)
    inside[:rows] = torch.arange(actual.shape[1])[None, :] < live[:, None]
    assert torch.equal(actual[:rows][inside[:rows]], expected[inside[:rows]])
    assert bool((actual[~inside] == sentinel).all())


TOKEN_CASES = [(64, 1, False), (64, 4, False), (32, 2, False), (8, 2, True)]


@pytest.mark.parametrize("lengths", STEPS)
@pytest.mark.parametrize("page, ratio, circular", TOKEN_CASES)
def test_builder(lengths, page, ratio, circular):
    """One launch writes the request and the token metadata: the request
    outputs whole, the token rows of the readable domain, and nothing past it."""
    s, nr, nt = _step(lengths, seed=page + ratio + len(lengths))
    out_starts = torch.full((R + 1,), 7, dtype=torch.int32, device=DEVICE)
    request_pos = torch.full((R,), 7, dtype=torch.int64, device=DEVICE)
    counts = torch.full((2,), 7, dtype=torch.int32, device=DEVICE)
    pos = torch.full((CAP,), 7, dtype=torch.int64, device=DEVICE)
    reqs = torch.full((CAP,), 7, dtype=torch.int32, device=DEVICE)
    slots = torch.full((CAP,), 7, dtype=torch.int64, device=DEVICE)
    visible = torch.full((CAP,), 7, dtype=torch.int32, device=DEVICE)
    metadata.builder(
        s["qsl"], s["seq"], s["table"], s["slots"], out_starts, request_pos, counts,
        pos, reqs, slots, visible, nr, nt, page=page, ratio=ratio, circular=circular,
    )  # fmt: skip
    requests = (out_starts, request_pos, counts)
    for actual, expected in zip(requests, _ref_requests(s, nr, nt)):
        assert torch.equal(actual.cpu().long(), expected)
    expected = _ref_tokens(s, nr, nt, page, ratio, circular)
    cover = expected[0].shape[0]
    for actual, reference in zip((pos, reqs, slots, visible), expected):
        _rows_equal(actual, reference, cover)


def _token_metadata(s, nr, nt, page):
    out_starts = torch.empty(R + 1, dtype=torch.int32, device=DEVICE)
    request_pos = torch.empty(R, dtype=torch.int64, device=DEVICE)
    counts = torch.empty(2, dtype=torch.int32, device=DEVICE)
    pos = torch.empty(CAP, dtype=torch.int64, device=DEVICE)
    reqs = torch.empty(CAP, dtype=torch.int32, device=DEVICE)
    slots = torch.empty(CAP, dtype=torch.int64, device=DEVICE)
    visible = torch.empty(CAP, dtype=torch.int32, device=DEVICE)
    metadata.builder(
        s["qsl"], s["seq"], s["table"], s["slots"], out_starts, request_pos, counts,
        pos, reqs, slots, visible, nr, nt, page=page, ratio=1, circular=False,
    )  # fmt: skip
    return pos, reqs, visible


@pytest.mark.parametrize("lengths", STEPS)
@pytest.mark.parametrize(
    "draft, replay", [(False, False), (False, True), (True, False), (True, True)]
)
@pytest.mark.parametrize("width", [128, 136])
def test_chunk(lengths, draft, replay, width):
    page, window = 64, 128
    s, nr, nt = _step(lengths, seed=width + 3 * draft + replay)
    pos, reqs, visible = _token_metadata(s, nr, nt, page)
    request_positions = torch.randint(-5, 900, (R,), device=DEVICE)
    replay_start = torch.randint(0, 900, (R,), device=DEVICE) if replay else None
    rows, offset = min(nt, 600), 3 if nt > 10 else 0
    rows = min(rows, nt - offset)
    swa = torch.full((CAP, width), 7, dtype=torch.int32, device=DEVICE)
    lengths_out = torch.full((CAP,), 7, dtype=torch.int32, device=DEVICE)
    top = torch.full((CAP,), 7, dtype=torch.int32, device=DEVICE)
    metadata.chunk(
        pos, reqs, s["table"], swa, lengths_out, top, visible, s["qsl"],
        request_positions, offset, rows, page=page, window=window, draft=draft,
        replay_start=replay_start,
    )  # fmt: skip
    expected = _ref_chunk(
        pos, reqs, s["table"], visible, s["qsl"], request_positions, offset, rows,
        width, page, window, draft, replay_start,
    )  # fmt: skip
    for actual, reference in zip((swa, lengths_out, top), expected):
        _rows_equal(actual, reference, rows)


@pytest.mark.parametrize("lengths", [[7], [7] * 4, [5] * 16, [3, 0, 7, 5, 6]])
@pytest.mark.parametrize("replay", [False, True])
def test_first_drafts_do_not_see_the_ones_past_the_trained_block(lengths, replay):
    page, window, width, block = 64, 128, 136, 5
    s, nr, nt = _step(lengths, seed=sum(lengths) + replay)
    pos, reqs, visible = _token_metadata(s, nr, nt, page)
    request_positions = torch.randint(-5, 900, (R,), device=DEVICE)
    replay_start = torch.randint(0, 900, (R,), device=DEVICE) if replay else None

    def window_rows(draft_block, offset):
        rows = nt - offset
        out = [
            torch.full(shape, 7, dtype=torch.int32, device=DEVICE)
            for shape in ((CAP, width), (CAP,), (CAP,))
        ]
        metadata.chunk(
            pos, reqs, s["table"], *out, visible, s["qsl"], request_positions, offset,
            rows, page=page, window=window, draft=True, replay_start=replay_start,
            draft_block=draft_block,
        )  # fmt: skip
        expected = _ref_chunk(
            pos, reqs, s["table"], visible, s["qsl"], request_positions, offset, rows,
            width, page, window, True, replay_start, draft_block,
        )  # fmt: skip
        for actual, reference in zip(out, expected):
            _rows_equal(actual, reference, rows)
        return out

    window_rows(block, 3 if nt > 10 else 0)
    masked, plain = window_rows(block, 0), window_rows(0, 0)
    if max(lengths) <= block:
        assert all(torch.equal(a, b) for a, b in zip(masked, plain))


def test_the_trained_block_is_the_narrow_draft_depth():
    from spark_ds41.model.attention import TRAINED_DRAFT_BLOCK
    from spark_ds41.spec_decode.dspark import _DYNAMIC_BASE_DRAFT_STEPS

    assert TRAINED_DRAFT_BLOCK == _DYNAMIC_BASE_DRAFT_STEPS


@pytest.mark.parametrize("lengths", STEPS)
@pytest.mark.parametrize("width, read_width", [(128, COLS), (256, 30), (40, 40)])
@pytest.mark.parametrize("page", [64, 128])
def test_pages(lengths, width, read_width, page):
    s, nr, nt = _step(lengths, seed=width + read_width)
    _, reqs, visible = _token_metadata(s, nr, nt, 64)
    rows, offset = min(nt, 500), 2 if nt > 4 else 0
    rows = min(rows, nt - offset)
    out = torch.full((CAP, width), 7, dtype=torch.int32, device=DEVICE)
    metadata.pages(reqs, visible, s["table"], out, offset, rows, read_width, page=page)
    expected = _ref_pages(reqs, s["table"], offset, rows, width, read_width)
    live = _live_columns(reqs, visible, offset, rows, page, read_width, width)
    _live_equal(out, expected, live, rows)


@pytest.mark.parametrize("lengths", STEPS)
@pytest.mark.parametrize(
    "draft, replay", [(False, False), (False, True), (True, False), (True, True)]
)
@pytest.mark.parametrize("main_page", [64, 128])
def test_decode_metadata_equals_chunk_and_pages(lengths, draft, replay, main_page):
    page, window, width, main_width = 64, 128, 128, 256
    s, nr, nt = _step(lengths, seed=7 + 3 * draft + replay)
    pos, reqs, visible = _token_metadata(s, nr, nt, page)
    # The main rows' requests differ from the window rows' (the step's rows in
    # reverse); every row has a written request or -1, as a builder leaves them.
    main_reqs = torch.full_like(reqs, -1)
    main_reqs[:nt] = torch.flip(reqs[:nt], (0,))
    request_positions = torch.randint(-5, 900, (R,), device=DEVICE)
    replay_start = torch.randint(0, 900, (R,), device=DEVICE) if replay else None
    rows, offset = min(nt, 600), 3 if nt > 10 else 0
    rows = min(rows, nt - offset)
    swa = torch.full((CAP, width), 7, dtype=torch.int32, device=DEVICE)
    lengths_out = torch.full((CAP,), 7, dtype=torch.int32, device=DEVICE)
    top = torch.full((CAP,), 7, dtype=torch.int32, device=DEVICE)
    main_pages = torch.full((CAP, main_width), 7, dtype=torch.int32, device=DEVICE)
    metadata.decode_metadata(
        pos, reqs, s["table"], swa, lengths_out, top, visible, s["qsl"],
        request_positions, main_reqs, s["table"], main_pages, offset, rows,
        s["table"].shape[1], page=page, window=window, draft=draft,
        main_page=main_page, replay_start=replay_start,
    )  # fmt: skip
    expected = _ref_chunk(
        pos, reqs, s["table"], visible, s["qsl"], request_positions, offset, rows,
        width, page, window, draft, replay_start,
    )  # fmt: skip
    for actual, reference in zip((swa, lengths_out, top), expected):
        _rows_equal(actual, reference, rows)
    read_width = s["table"].shape[1]
    pages = _ref_pages(main_reqs, s["table"], offset, rows, main_width, read_width)
    live = _live_columns(
        main_reqs, visible, offset, rows, main_page, read_width, main_width
    )
    _live_equal(main_pages, pages, live, rows)


@pytest.mark.parametrize(
    "main_width, read_width", [(1100, 1100), (4096, 4096), (4096, 2500)]
)
@pytest.mark.parametrize("main_page", [64, 256])
def test_decode_metadata_wide_tables(main_width, read_width, main_page):
    """Rows whose live pages span several of the page part's column groups, up to the
    4,096 columns of a 1M context's table (the other tests' tables fit in one)."""
    page, window, width, rows = 64, 128, 128, 64
    g = torch.Generator().manual_seed(main_width + read_width + main_page)
    reqs = torch.randint(-1, R, (rows,), generator=g, dtype=torch.int32)
    # Visible entries from none to past the table's width: full, partial and empty
    # groups, and rows without a request.
    visible = torch.randint(
        -3, (read_width + 2) * main_page, (rows,), generator=g, dtype=torch.int32
    )
    reqs[0], visible[0] = 0, (read_width + 2) * main_page  # past the table's width
    pos = torch.randint(0, 2000, (rows,), generator=g)
    table = torch.randint(
        0, 1 << 20, (R, read_width + 8), generator=g, dtype=torch.int32
    )
    table[:, 3] = 0  # holes
    qsl = torch.arange(R + 1, dtype=torch.int32)
    request_positions = torch.randint(-5, 900, (R,), generator=g)
    reqs, visible, pos, qsl, request_positions = (
        t.to(DEVICE) for t in (reqs, visible, pos, qsl, request_positions)
    )
    table = table.to(DEVICE)[:, :read_width]
    swa = torch.full((rows, width), 7, dtype=torch.int32, device=DEVICE)
    lengths_out = torch.full((rows,), 7, dtype=torch.int32, device=DEVICE)
    top = torch.full((rows,), 7, dtype=torch.int32, device=DEVICE)
    main_pages = torch.full((rows, main_width), 7, dtype=torch.int32, device=DEVICE)
    metadata.decode_metadata(
        pos, reqs, table, swa, lengths_out, top, visible, qsl, request_positions,
        reqs, table, main_pages, 0, rows, read_width, page=page, window=window,
        draft=False, main_page=main_page,
    )  # fmt: skip
    expected = _ref_chunk(
        pos, reqs, table, visible, qsl, request_positions, 0, rows, width, page,
        window, False, None,
    )  # fmt: skip
    for actual, reference in zip((swa, lengths_out, top), expected):
        _rows_equal(actual, reference, rows)
    pages = _ref_pages(reqs, table, 0, rows, main_width, read_width)
    live = _live_columns(reqs, visible, 0, rows, main_page, read_width, main_width)
    assert int(live.max()) > metadata._GROUP * 128, "no row spans two column groups"
    _live_equal(main_pages, pages, live, rows)


@torch.inference_mode()
def test_metadata_refresh_preserves_padded_graph_domain_and_addresses():
    from spark_ds41.model.sparse_mla import DeepseekV41MetadataBuilder

    device = torch.device("cuda", torch.accelerator.current_device_index())
    builder = DeepseekV41MetadataBuilder.__new__(DeepseekV41MetadataBuilder)
    builder.tokens, builder.requests = 4096, 4
    builder.page, builder.ratio, builder.circular = 128, 1, False
    builder.reorder_batch_threshold = 6
    builder.starts = torch.empty(5, dtype=torch.int32, device=device)
    builder.request_positions = torch.empty(4, dtype=torch.int64, device=device)
    builder.counts = torch.empty(2, dtype=torch.int32, device=device)
    for name, dtype in (
        ("positions", torch.int64),
        ("reqs", torch.int32),
        ("slots", torch.int64),
        ("lengths", torch.int32),
    ):
        setattr(builder, name, torch.empty(builder.tokens, dtype=dtype, device=device))
    addresses = [
        getattr(builder, name).data_ptr()
        for name in ("positions", "reqs", "slots", "lengths")
    ]
    base_page = 2**31 // builder.page + 17
    table = torch.zeros((2, 16), dtype=torch.int32, device=device)
    table[0] = torch.arange(base_page, base_page + 16, dtype=torch.int32, device=device)
    for live, padded in ((257, 320), (5, 10), (129, 160), (0, 5)):
        seq = torch.tensor([1024, 0], dtype=torch.int32, device=device)
        slots = torch.full((padded,), -1, dtype=torch.int64, device=device)
        slots[:live] = 1
        starts = torch.tensor([0, live, live], dtype=torch.int32)
        common = SimpleNamespace(
            block_table_tensor=table,
            query_start_loc=starts.to(device),
            query_start_loc_cpu=starts,
            seq_lens=seq,
            slot_mapping=slots,
            num_reqs=2,
            num_actual_tokens=padded,
            max_query_len=live,
            max_seq_len=2048,
        )
        builder.build(0, common)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            metadata = builder.build(0, common)
        seq[0] += 7
        graph.replay()
        torch.accelerator.synchronize()
        expected = torch.arange(1031 - live, 1031, dtype=torch.int64, device=device)
        torch.testing.assert_close(metadata.positions[:live], expected, rtol=0, atol=0)
        torch.testing.assert_close(
            metadata.slot_mapping[:live],
            base_page * builder.page + expected,
            rtol=0,
            atol=0,
        )
        assert bool((metadata.req_id_per_token[:live] == 0).all())
        for tensor in (
            metadata.positions,
            metadata.req_id_per_token,
            metadata.slot_mapping,
        ):
            assert bool((tensor[live:padded] == -1).all())
        assert bool((metadata.cache_lengths[live:padded] == 0).all())
        assert metadata.live_counts.tolist() == [padded, 2]
        assert addresses == [
            getattr(builder, name).data_ptr()
            for name in ("positions", "reqs", "slots", "lengths")
        ]


def test_decode_metadata_and_mask_lengths_skip_padding_rows():
    """When ``is_padding`` marks dead/padding rows, ``mask_lengths``, ``chunk``,
    and ``decode_metadata`` zero those rows' lengths and skip their page writes
    while matching non-padded rows bit for bit."""
    device = DEVICE
    rows, width, page, window = 6, 128, 128, 128
    pad = torch.tensor([0, 0, 1, 0, 1, 1], dtype=torch.bool, device=device)
    lens = torch.tensor([1024, 512, 512, 256, 256, 256], dtype=torch.int32, device=device)
    masked = metadata.mask_lengths(lens, pad, rows)
    assert masked.tolist() == [1024, 512, 0, 256, 0, 0]

    pos = torch.tensor([300, 301, 302, 303, 304, 305], dtype=torch.int64, device=device)
    reqs = torch.zeros((rows,), dtype=torch.int32, device=device)
    table = torch.arange(1, 33, dtype=torch.int32, device=device).unsqueeze(0).clone()
    starts = torch.tensor([0, 6], dtype=torch.int32, device=device)
    req_pos = torch.tensor([300], dtype=torch.int64, device=device)
    vis = torch.tensor([512] * rows, dtype=torch.int32, device=device)
    swa0 = torch.full((rows, width), -9, dtype=torch.int32, device=device)
    l0 = torch.empty(rows, dtype=torch.int32, device=device)
    top0 = torch.empty(rows, dtype=torch.int32, device=device)
    swa1, l1, top1 = swa0.clone(), l0.clone(), top0.clone()
    mp0 = torch.full((rows, 64), -9, dtype=torch.int32, device=device)
    mp1 = mp0.clone()

    metadata.decode_metadata(
        pos, reqs, table, swa0, l0, top0, vis, starts, req_pos, reqs, table, mp0,
        0, rows, 8, page=page, window=window, draft=False, main_page=128,
    )
    metadata.decode_metadata(
        pos, reqs, table, swa1, l1, top1, vis, starts, req_pos, reqs, table, mp1,
        0, rows, 8, page=page, window=window, draft=False, main_page=128,
        is_padding=pad,
    )
    torch.accelerator.synchronize()
    for r in (0, 1, 3):
        assert l1[r] == l0[r] and top1[r] == top0[r]
        assert torch.equal(swa1[r, : l1[r]], swa0[r, : l0[r]])
        assert torch.equal(mp1[r, :4], mp0[r, :4])
    for r in (2, 4, 5):
        assert l1[r].item() == 0 and top1[r].item() == 0
        assert bool((mp1[r] == -9).all())

    metadata.chunk(
        pos, reqs, table, swa0, l0, top0, vis, starts, req_pos,
        0, rows, page=page, window=window, draft=False,
    )
    metadata.chunk(
        pos, reqs, table, swa1, l1, top1, vis, starts, req_pos,
        0, rows, page=page, window=window, draft=False, is_padding=pad,
    )
    torch.accelerator.synchronize()
    for r in (0, 1, 3):
        assert l1[r] == l0[r] and top1[r] == top0[r]
        assert torch.equal(swa1[r, : l1[r]], swa0[r, : l0[r]])
    for r in (2, 4, 5):
        assert l1[r].item() == 0 and top1[r].item() == 0

    # `pages` accepts a full-capacity `reqs` alongside a step-sized `masked` length
    # tensor (e.g. CAP=1024 vs rows=6), matching live rows and leaving padded rows untouched.
    reqs_long = torch.zeros((CAP,), dtype=torch.int32, device=device)
    page_out0 = torch.full((rows, 16), -9, dtype=torch.int32, device=device)
    page_out1 = page_out0.clone()
    metadata.pages(reqs_long, lens, table, page_out0, 0, rows, 8, page=page)
    metadata.pages(reqs_long, masked, table, page_out1, 0, rows, 8, page=page)
    page_sub = torch.full((rows - 2, 16), -9, dtype=torch.int32, device=device)
    metadata.pages(reqs_long, masked, table, page_sub, 2, rows - 2, 8, page=page)
    torch.accelerator.synchronize()
    live = _live_columns(reqs_long, masked, 0, rows, page, 8, 16)
    _live_equal(page_out1, page_out0.cpu().long(), live, rows, sentinel=-9)
    for r in (2, 4, 5):
        assert bool((page_out1[r] == -9).all())
    assert torch.equal(page_sub, page_out1[2:])
