# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The TileLang attention layer's staging, binding and context KV writes."""

from types import SimpleNamespace

import pytest
import torch


def _tilelang_layer(layer_id):
    """A TileLang attention layer with the geometry its bind reads (no weights)."""
    from spark_ds41.tilelang.attention import (
        DeepseekV41TileLangAttention,
    )

    module = DeepseekV41TileLangAttention.__new__(DeepseekV41TileLangAttention)
    torch.nn.Module.__init__(module)
    module.prefix = f"model.layers.{layer_id}.attn"
    module.layer_id, module.candidate_source_layer = layer_id, 3
    module.capacity, module.swa_width, module.compress_ratio = 300, 128, 1
    module._main_page = module._index_page = 64
    module._main_width = module._index_width = 16
    module.is_ced_decoder, module.is_index_source = False, True
    module.is_kv_source = True
    module.topk_indices_buffer = None
    module.indexer = SimpleNamespace(heads=32)
    module.compressor = None
    module.config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        speculative_config=None,
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=24),
    )
    module.rotary_emb = SimpleNamespace(cos_sin_cache=torch.zeros(16, 64))
    module._ready = False
    return module


def test_attention_starts_unbound_before_tilelang_declaration():
    # The layer declares TileLang kernels only and stays unready until bound.
    module = _tilelang_layer(layer_id=3)
    assert not module._ready


@pytest.mark.parametrize(
    "layer_id,staging",
    [
        (2, ["topk_indices_buffer", "_index_pages", "_active", "_short_index_pages"]),
        (
            3,
            [
                "topk_indices_buffer",
                "_index_pages",
                "_active",
                "_candidates",
                "_candidate_lens",
            ],
        ),
    ],
)
def test_tilelang_binding_prepares_the_attention_staging(
    monkeypatch, layer_id, staging
):
    # The layer's kernel binding allocates the staging, before memory profiling.
    module = _tilelang_layer(layer_id)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    module._build_tilelang_plans = lambda: "plans"
    module._attention_geometry()  # declare_kernels() runs it before binding
    with torch.inference_mode():  # the worker prepares kernels inside it
        module._bind_plans()
    assert module._ready and module._tilelang_plans == "plans"
    assert [name for name, _, _ in module._staging_specs] == staging
    for name, shape, dtype in module._staging_specs:
        tensor = getattr(module, name)
        assert tuple(tensor.shape) == shape and tensor.dtype == dtype
        assert not tensor.is_inference()  # updated in place while serving
    assert module._active.tolist() == [16 * 64]


@pytest.mark.parametrize(
    "num_verification_tokens,decode_capacity",
    [
        (5, 4 * 11),  # parallel drafting's two spans
        (16, 4 * 17),  # copy drafts: every request at the reorder threshold
    ],
)
def test_decode_arena_holds_every_request_at_the_reorder_threshold(
    num_verification_tokens, decode_capacity
):
    # A step of short requests (16 of 13-14 tokens under copy drafts' threshold
    # of 17) is all decode rows; its metadata must not be cut to fewer rows.
    module = _tilelang_layer(layer_id=3)
    module.config.speculative_config = SimpleNamespace(
        num_speculative_tokens=5,
        parallel_drafting=True,
        num_verification_tokens=num_verification_tokens,
    )
    module._attention_geometry()
    assert module._decode_capacity == decode_capacity
    swa_spec = module._attention_workspace_specs["decode"][0]
    assert swa_spec == ((decode_capacity, module.swa_width), torch.int32)


def test_context_kv_write_uses_the_tilelang_writer(monkeypatch):
    from spark_ds41.tilelang import cache_writer, rope

    module = _tilelang_layer(layer_id=3)
    writes = []
    monkeypatch.setattr(rope, "rope_", lambda *args: None)
    monkeypatch.setattr(
        cache_writer, "write_cache", lambda *args, **kwargs: writes.append(kwargs)
    )
    module.swa_cache_layer = SimpleNamespace(
        kv_cache=torch.empty(2, 8, dtype=torch.uint8), block_size=64
    )
    module._ready = True
    kv = torch.zeros(1, 512, dtype=torch.bfloat16)
    slots = torch.zeros(1, dtype=torch.int64)
    module.insert_context_kv(kv, slots, slots)
    assert writes == [dict(page_size=64, cache_kind="swa")]


def test_global_preparation_populates_caches_before_forward():
    import contextlib

    from spark_ds41.model import attention

    device = "cuda" if torch.cuda.is_available() else "cpu"
    source = torch.arange(16, dtype=torch.float32, device=device).view(4, 4)
    positions = torch.arange(4, device=device, dtype=torch.int64)
    backing = torch.zeros((8, 4), device=device)

    class CacheConsumer(torch.nn.Module):
        prepare_global_kv = attention.DeepseekV4Attention.prepare_global_kv
        forward = attention.DeepseekV4Attention.forward

        def __init__(self):
            super().__init__()
            self.prefix = "ced_cache_consumer"
            self.compressor = SimpleNamespace(state_cache=None)
            self.kv_cache = backing[:4]
            self.indexer = SimpleNamespace(
                k_cache=SimpleNamespace(kv_cache=backing[4:])
            )

        def _prepare_global_kv(self, positions, hidden, *, sp_rows=None):
            self.kv_cache.copy_(hidden * 2)
            self.indexer.k_cache.kv_cache.copy_(hidden * 3)

        def _forward(self, positions, hidden):
            return self.kv_cache + self.indexer.k_cache.kv_cache

    layer = CacheConsumer()

    def run(hidden):
        layer.prepare_global_kv(positions, hidden)
        return layer(positions, hidden)

    for factor in (1, -2):
        hidden = source * factor
        output = run(hidden)
        torch.testing.assert_close(output, hidden * 5)
        torch.testing.assert_close(backing, torch.cat((hidden * 2, hidden * 3)))


def test_front_is_one_kernel_across_row_counts(monkeypatch):
    """With cache pages, the front after the fused projection is ``attention_front``'s
    one launch across decode and prefill row counts, at the SWA slots and page size,
    and Q-B gets its cast; memory profiling (no cache pages) and breakable graphs run
    the separate kernels."""
    import contextlib

    from spark_ds41.model import attention
    from spark_ds41.tilelang import front

    module = _tilelang_layer(layer_id=3)
    module.q_lora_rank = 1280
    module.q_norm = SimpleNamespace(weight=torch.ones(1280), variance_epsilon=1e-6)
    module.kv_norm = SimpleNamespace(weight=torch.ones(512), variance_epsilon=1e-6)
    module.swa_cache_layer = SimpleNamespace(
        prefix="swa", kv_cache=torch.empty(2, 8, dtype=torch.uint8), block_size=128
    )
    launches = []
    monkeypatch.setattr(front, "attention_front", lambda *args: launches.append(args))
    slots = torch.arange(600, dtype=torch.int64)
    metadata = {"swa": SimpleNamespace(slot_mapping=slots)}
    monkeypatch.setattr(
        attention,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata=metadata),
    )
    for rows in (6, 65, 512):
        positions = torch.zeros(rows, dtype=torch.int64)
        qr, kv, cast = module._front(torch.zeros(rows, 1792), positions)
        args = launches[-1]
        assert args[7].tolist() == list(range(rows)) and args[8] == 128
        assert args[9] is qr and args[12] is kv
        assert cast.rows is qr and args[10] is cast.values and args[11] is cast.scales
        assert qr.shape == (rows, 1280) and kv.shape == (rows, 512)
    assert module._front(torch.zeros(0, 1792), torch.zeros(0, dtype=torch.int64)) is None
    metadata = None
    assert module._front(torch.zeros(6, 1792), torch.zeros(6, dtype=torch.int64)) is None
    assert len(launches) == 3


def test_index_query_reuses_q_cast_and_fuses_rope_quantize(monkeypatch):
    """``_index_query`` feeds ``indexer.wq_b`` from ``q_cast`` (no second ``cast_mxfp8``)
    and passes ``positions[first:last]`` straight into ``_quantize_index_query`` without
    a separate ``_rope`` call."""
    from spark_ds41.model import kernels
    from spark_ds41.tilelang.linear import MXFP8Rows

    module = _tilelang_layer(layer_id=3)
    seen_provided = []
    quant_calls = []

    def fake_wqb(x):
        seen_provided.append(x.shape)
        return torch.zeros((x.shape[0], 32 * 128), dtype=torch.bfloat16)

    module.indexer = SimpleNamespace(
        heads=32,
        wq_b=fake_wqb,
        weights_proj=lambda h: torch.ones((h.shape[0], 32), dtype=torch.bfloat16),
    )
    monkeypatch.setattr(
        kernels,
        "cast_mxfp8",
        lambda *args: (_ for _ in ()).throw(AssertionError("unexpected cast_mxfp8")),
    )
    module._rope = lambda *args: (_ for _ in ()).throw(
        AssertionError("unexpected separate _rope")
    )
    module._quantize_index_query = (
        lambda mode, iq, data, scale, positions=None: quant_calls.append(
            (mode, tuple(iq.shape), positions.tolist())
        )
    )
    qr = torch.zeros((12, 1280), dtype=torch.bfloat16)
    q_cast = MXFP8Rows(
        qr,
        torch.zeros((64, 1280), dtype=torch.float8_e4m3fn),
        torch.zeros((64, 40), dtype=torch.uint8),
    )
    positions = torch.arange(100, 112, dtype=torch.int64)
    hidden = torch.zeros((12, 5120), dtype=torch.bfloat16)
    swa = SimpleNamespace(is_decode=False)
    module._index_query(qr, positions, hidden, None, 4, 9, swa, q_cast)
    assert seen_provided == [(5, 1280)]
    assert quant_calls == [("prefill", (5, 32, 128), [104, 105, 106, 107, 108])]


def test_index_query_fuses_wqb_rope_mxfp4_decode(monkeypatch):
    """At decode row counts (``rows <= tilelang_decode_rows``), ``_index_query`` runs
    ``project_block32_rope_mxfp4_decode`` directly into ``(iq_data, iq_scale)`` without
    allocating ``iq`` or launching ``_quantize_index_query``."""
    from spark_ds41.tilelang import linear as tl_linear
    from spark_ds41.tilelang.linear import MXFP8Rows

    module = _tilelang_layer(layer_id=3)
    fused_calls = []

    def fake_wqb(x):
        raise AssertionError("unfused wq_b should not be called on decode rows")

    fake_wqb.tilelang_decode_rows = 64
    fake_wqb.tilelang_decode_rope_mxfp4 = {16: object(), 32: object(), 64: object()}
    module.indexer = SimpleNamespace(
        heads=32,
        wq_b=fake_wqb,
        weights_proj=lambda h: torch.ones((h.shape[0], 32), dtype=torch.bfloat16),
    )

    def fake_fused(layer, qr_rows, pos_rows, cos_sin, iq_data, iq_scale):
        provided = tl_linear.provided_mxfp8(qr_rows)
        fused_calls.append(
            (
                layer is fake_wqb,
                tuple(qr_rows.shape),
                tuple(provided.values.shape),
                pos_rows.tolist(),
                tuple(iq_data.shape),
                tuple(iq_scale.shape),
            )
        )
        iq_data.fill_(7)
        iq_scale.fill_(3)

    monkeypatch.setattr(tl_linear, "project_block32_rope_mxfp4_decode", fake_fused)
    qr = torch.zeros((6, 1280), dtype=torch.bfloat16)
    q_cast = MXFP8Rows(
        qr,
        torch.zeros((64, 1280), dtype=torch.float8_e4m3fn),
        torch.zeros((64, 40), dtype=torch.uint8),
    )
    positions = torch.arange(20, 26, dtype=torch.int64)
    hidden = torch.zeros((6, 5120), dtype=torch.bfloat16)
    swa = SimpleNamespace(is_decode=True)
    iq_data, iq_scale, weights = module._index_query(
        qr, positions, hidden, None, 0, 6, swa, q_cast
    )
    assert fused_calls == [
        (True, (6, 1280), (64, 1280), [20, 21, 22, 23, 24, 25], (6, 32, 64), (6, 32, 4))
    ]
    assert int(iq_data.min()) == 7 and int(iq_scale.min()) == 3
    assert weights.shape == (6, 32)


def test_prepare_global_kv_fuses_index_key_and_latent_writes(monkeypatch):
    import contextlib

    from spark_ds41.model import attention
    from spark_ds41.tilelang import attention as tl_attention
    from spark_ds41.tilelang import cache_writer

    module = _tilelang_layer(layer_id=0)
    module._ready = True
    module._owner = lambda: module
    module.kv_cache = torch.empty(2, 8, dtype=torch.uint8)
    latent = torch.zeros(4, 512, dtype=torch.bfloat16)
    slots = torch.arange(4, dtype=torch.int64)
    module.compressor = lambda hidden, main, state: (latent, slots)
    module.compressor.state_cache = None
    raw_key = torch.zeros(4, 128, dtype=torch.bfloat16)
    module.indexer = SimpleNamespace(
        heads=32,
        wk=lambda x: raw_key,
        k_norm=SimpleNamespace(weight=torch.ones(128), variance_epsilon=1e-6),
        k_cache=SimpleNamespace(
            prefix="k_cache", kv_cache=torch.empty(2, 8, dtype=torch.uint8)
        ),
    )
    idx_slots = torch.arange(10, 14, dtype=torch.int64)
    metadata = {
        module.prefix: SimpleNamespace(),
        "k_cache": SimpleNamespace(slot_mapping=idx_slots),
    }
    monkeypatch.setattr(
        attention,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata=metadata),
    )
    key_writes, cache_writes = [], []
    monkeypatch.setattr(
        tl_attention,
        "norm_rope_write_index_keys",
        lambda *args: key_writes.append(args),
    )
    monkeypatch.setattr(
        cache_writer,
        "write_cache",
        lambda *args, **kwargs: cache_writes.append((args, kwargs)),
    )
    positions = torch.arange(4, dtype=torch.int64)
    module._prepare_global_kv(positions, torch.zeros(4, 5120, dtype=torch.bfloat16))
    assert len(key_writes) == 1
    assert key_writes[0][0] is raw_key and key_writes[0][3] is positions
    assert key_writes[0][6].tolist() == [10, 11, 12, 13]
    assert len(cache_writes) == 1
    assert cache_writes[0][0][0] is latent
    assert cache_writes[0][1]["positions"] is positions
    assert cache_writes[0][1]["cache_kind"] == "indexed"


def test_attention_forward_releases_intermediates_before_o_proj(monkeypatch):
    """``_forward`` releases ``qr_kv``, ``q_cast``, ``qr``, ``q``, ``kv`` and
    ``_index_query``'s ``iq`` before ``_o_proj`` allocates the output projection."""
    import weakref

    from spark_ds41.model import attention, kernels
    from spark_ds41.tilelang.linear import MXFP8Rows

    module = _tilelang_layer(layer_id=3)
    module._ready = True
    module.q_lora_rank = 16
    module.n_local_heads = 2
    module._l2pf_wo = None
    module._l2pf_comp = None
    module.swa_cache_layer = SimpleNamespace(prefix="swa")
    refs = {}

    def track(name, tensor):
        refs[name] = weakref.ref(tensor)
        return tensor

    module.fused_wqa_wkv = lambda h: (track("qr_kv", torch.ones(4, 528)), None)
    module._front = lambda qr_kv, pos: None
    module.q_norm = lambda x: track("qr", x.clone())
    module.kv_norm = lambda x: track("kv", x.clone())
    monkeypatch.setattr(
        kernels,
        "cast_mxfp8",
        lambda rows: MXFP8Rows(
            rows,
            track("q_cast", torch.ones(4, 16, dtype=torch.uint8)),
            torch.ones(4, 4, dtype=torch.uint8),
        ),
    )
    module.wq_b = lambda qr: track("q", torch.ones(4, 2 * 512))
    module._rope = lambda x, pos, role: x
    module._cache_context_kv = lambda kv, pos: None
    module.indexer = SimpleNamespace(
        heads=4,
        wq_b=lambda qr: track("iq", torch.ones(4, 4 * 128)),
        weights_proj=lambda h: (
            # iq must already be released when weights_proj runs
            assert_dead("iq"),
            torch.ones(4, 4),
        )[1],
    )
    module._quantize_index_query = (
        lambda mode, iq, data, scale, positions=None: None
    )

    def assert_dead(*names):
        for name in names:
            assert refs[name]() is None, f"{name} is still alive"

    def check_forward_mqa(q, kv, pos, output, *, index_query=None, defer_wo_prefetch=False):
        assert_dead("qr_kv", "q_cast", "qr", "iq", "hidden")
        if isinstance(output, tuple):
            output[0].zero_()
            output[1].zero_()
        else:
            output.zero_()

    def check_o_proj(output, sp_rows=None):
        assert_dead("qr_kv", "q_cast", "qr", "iq", "hidden", "q", "kv")
        return torch.zeros(4, 32)

    module.forward_mqa = check_forward_mqa
    module._o_proj = check_o_proj
    metadata = {"swa": SimpleNamespace(is_decode=False)}
    monkeypatch.setattr(
        attention,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata=metadata),
    )
    positions = torch.arange(4)
    out = module._forward(positions, track("hidden", torch.ones(4, 32)))
    assert out.shape == (4, 32)


def test_forward_mqa_shares_index_pages_without_mixed_step_clobber(monkeypatch):
    """Single-chunk index page tables are shared across layers sharing ``im``,
    and mixed decode+prefill steps never clobber the cached decode slice."""
    import contextlib

    from spark_ds41.model import attention
    from spark_ds41.tilelang import metadata as tl_metadata

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def make_layer(layer_id):
        layer = _tilelang_layer(layer_id=layer_id)
        layer.compress_ratio = 0
        layer.candidate_source_layer = 99
        layer._attention_geometry()
        layer._short_index_shape = None
        layer.topk_indices_buffer = torch.zeros(128, 512, dtype=torch.int32)
        layer.INDEX_CHUNK = 64
        layer._index_pages = torch.full((64, 16), -1, dtype=torch.int32)
        layer._active = torch.tensor([16 * 64], dtype=torch.int32)
        layer._ready = True
        layer.swa_cache_layer = SimpleNamespace(prefix="swa")
        layer.indexer = SimpleNamespace(
            heads=4,
            k_cache=SimpleNamespace(prefix="idx"),
        )
        layer._check_attention_rows = lambda *args, **kwargs: None
        layer._attend_split = lambda *args, **kwargs: None
        return layer

    l0, l1 = make_layer(0), make_layer(1)
    im = SimpleNamespace(
        req_id_per_token=torch.arange(128, dtype=torch.int32),
        cache_lengths=torch.full((128,), 128, dtype=torch.int32),
        block_table=torch.arange(128 * 16, dtype=torch.int32).view(128, 16),
        max_seq_len=32768,
    )

    pages_calls = []

    def fake_pages(reqs, lengths, table, out, offset, rows, read_width, *, page):
        pages_calls.append((offset, rows))
        out[:rows] = table[offset : offset + rows, : out.shape[1]]

    monkeypatch.setattr(tl_metadata, "pages", fake_pages)

    seen = {0: [], 1: []}
    for lid, layer in ((0, l0), (1, l1)):
        layer._index_chunk = (
            lambda mode, count, *, page_table, _lid=lid, **kw: seen[_lid].append(
                (mode, count, page_table.clone())
            )
        )

    # Case 1: Mixed step with total rows (6) <= INDEX_CHUNK (64).
    # Decode uses _index_pages[:2] and rest uses _index_pages[2:6]; both are cached
    # on l0 and reused on l1 without clobbering.
    ctx = SimpleNamespace(
        attn_metadata={
            "swa": SimpleNamespace(is_decode=False, num_decode_tokens=2),
            "idx": im,
        }
    )
    monkeypatch.setattr(attention, "get_forward_context", lambda: ctx)
    q = torch.zeros(6, 2, 512)
    iq = (
        torch.zeros(6, 4, 64, dtype=torch.uint8),
        torch.zeros(6, 4, 4, dtype=torch.uint8),
        torch.zeros(6, 4),
        None,
        None,
    )
    l0.forward_mqa(q, None, torch.arange(6), q.clone(), index_query=iq)
    l1.forward_mqa(q, None, torch.arange(6), q.clone(), index_query=iq)
    assert pages_calls == [(0, 2), (2, 4)]
    assert torch.equal(seen[0][0][2], im.block_table[0:2])
    assert torch.equal(seen[0][1][2], im.block_table[2:6])
    assert torch.equal(seen[1][0][2], im.block_table[0:2])
    assert torch.equal(seen[1][1][2], im.block_table[2:6])

    # Case 2: Mixed step with total rows (70) > INDEX_CHUNK (64) and shared buffer.
    # Decode slice must not be cached across rest multi-chunk overwrite of _index_pages.
    pages_calls.clear()
    seen[0].clear()
    seen[1].clear()
    ctx2 = SimpleNamespace(
        attn_metadata={
            "swa": SimpleNamespace(is_decode=False, num_decode_tokens=2),
            "idx": im,
        }
    )
    monkeypatch.setattr(attention, "get_forward_context", lambda: ctx2)
    q70 = torch.zeros(70, 2, 512)
    iq70 = (
        torch.zeros(70, 4, 64, dtype=torch.uint8),
        torch.zeros(70, 4, 4, dtype=torch.uint8),
        torch.zeros(70, 4),
        None,
        None,
    )
    l0.forward_mqa(q70, None, torch.arange(70), q70.clone(), index_query=iq70)
    l1.forward_mqa(q70, None, torch.arange(70), q70.clone(), index_query=iq70)
    assert torch.equal(seen[0][0][2], im.block_table[0:2])
    assert torch.equal(seen[1][0][2], im.block_table[0:2])


def test_prepare_global_kv_fuses_compressor_indexed_kv_and_wk_partials(monkeypatch):
    """When ``self.compressor`` is a ``DeepseekCompressor`` with a full-width
    ``kv_cache`` and ``indexer.wk`` exposes ``tilelang_partials``,
    ``_prepare_global_kv`` fuses the ``indexed`` KV write into ``compressor(...)``
    and passes 3D split-K partials from ``project_bf16_partials`` to
    ``_write_index_keys`` without launching ``_write_v41_cache``."""
    import contextlib

    from spark_ds41.model import attention
    from spark_ds41.model.compressor import DeepseekCompressor
    from spark_ds41.tilelang import attention as tl_attention
    from spark_ds41.tilelang import linear as tl_linear

    module = _tilelang_layer(layer_id=0)
    module._ready = True
    module._owner = lambda: module
    module._main_page = 64
    module.kv_cache = torch.empty(2, 64 * 288, dtype=torch.uint8)
    latent = torch.zeros(4, 512, dtype=torch.bfloat16)
    slots = torch.arange(4, dtype=torch.int64)
    comp_calls = []

    comp = DeepseekCompressor.__new__(DeepseekCompressor)
    torch.nn.Module.__init__(comp)
    comp.state_cache = None
    monkeypatch.setattr(
        DeepseekCompressor,
        "forward",
        lambda self, hidden, main, state=None, **kw: (
            comp_calls.append(kw),
            (latent, slots),
        )[1],
    )
    module.compressor = comp

    partials = torch.zeros(4, 4, 128, dtype=torch.float32)
    monkeypatch.setattr(
        tl_linear,
        "project_bf16_partials",
        lambda layer, x: partials,
    )
    wk = SimpleNamespace(tilelang_partials={16: object()})
    module.indexer = SimpleNamespace(
        heads=32,
        wk=wk,
        k_norm=SimpleNamespace(weight=torch.ones(128), variance_epsilon=1e-6),
        k_cache=SimpleNamespace(
            prefix="k_cache", kv_cache=torch.empty(2, 8, dtype=torch.uint8)
        ),
    )
    idx_slots = torch.arange(10, 14, dtype=torch.int64)
    metadata = {
        module.prefix: SimpleNamespace(),
        "k_cache": SimpleNamespace(slot_mapping=idx_slots),
    }
    monkeypatch.setattr(
        attention,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata=metadata),
    )
    key_writes = []
    monkeypatch.setattr(
        tl_attention,
        "norm_rope_write_index_keys",
        lambda *args: key_writes.append(args),
    )
    monkeypatch.setattr(
        attention.DeepseekV4Attention,
        "_write_v41_cache",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("unexpected separate _write_v41_cache")
        ),
    )
    positions = torch.arange(4, dtype=torch.int64)
    module._prepare_global_kv(positions, torch.zeros(4, 5120, dtype=torch.bfloat16))
    assert len(comp_calls) == 1
    assert comp_calls[0]["kv_cache"] is module.kv_cache
    assert comp_calls[0]["token_positions"] is positions
    assert comp_calls[0]["kv_page_size"] == 64
    assert len(key_writes) == 1
    assert key_writes[0][0] is partials


@pytest.mark.parametrize("tp_size,expected_part", [(1, 1792), (3, 608), (4, 448)])
def test_padded_merged_column_parallel_linear_shards_contiguously(
    monkeypatch, tp_size, expected_part
):
    """``_PaddedMergedColumnParallelLinear`` stacks ``[wq_a (1280), wkv (512)]`` into one
    contiguous 1792-row logical matrix, pads to a multiple of ``tp_size * 32`` (1824 at
    TP3 with zero weights and 0x7F unit UE8M0 scales in the trailing 32 rows), and
    all-gathers + slices back to 1792 columns."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers import linear as linear_mod
    from spark_ds41.model.attention import _PaddedMergedColumnParallelLinear
    from spark_ds41.model.quant_config import DeepseekV41FP8Config

    quant_config = DeepseekV41FP8Config(
        is_checkpoint_fp8_serialized=True, weight_block_size=[32, 32]
    )
    k = 64
    wq_a = torch.arange(1280 * k, dtype=torch.uint8).reshape(1280, k).view(
        torch.float8_e4m3fn
    )
    wkv = torch.arange(512 * k, dtype=torch.uint8).reshape(512, k).view(
        torch.float8_e4m3fn
    )
    sq_a = (
        torch.arange(40 * 2, dtype=torch.uint8)
        .reshape(40, 2)
        .clamp(1, 250)
        .view(torch.float8_e8m0fnu)
    )
    skv = (
        torch.arange(16 * 2, dtype=torch.uint8)
        .reshape(16, 2)
        .clamp(1, 250)
        .view(torch.float8_e8m0fnu)
    )
    full_w = torch.cat([wq_a.view(torch.uint8), wkv.view(torch.uint8)], dim=0)
    full_s = torch.cat([sq_a.view(torch.uint8), skv.view(torch.uint8)], dim=0)

    ranks = []
    with set_current_vllm_config(VllmConfig()):
        for rank in range(tp_size):
            monkeypatch.setattr(
                parallel_state,
                "_TP",
                SimpleNamespace(rank_in_group=rank, world_size=tp_size),
            )
            layer = _PaddedMergedColumnParallelLinear(
                k,
                [1280, 512],
                bias=False,
                gather_output=True,
                quant_config=quant_config,
                tp_rank=rank,
                tp_size=tp_size,
                prefix=f"test.r{rank}.fused_wqa_wkv",
            )
            assert layer.output_size_per_partition == expected_part
            layer.weight.weight_loader(layer.weight, wq_a, 0)
            layer.weight.weight_loader(layer.weight, wkv, 1)
            layer.weight_scale_inv.weight_loader(layer.weight_scale_inv, sq_a, 0)
            layer.weight_scale_inv.weight_loader(layer.weight_scale_inv, skv, 1)
            ranks.append(layer)

    cat_w = torch.cat([r.shard_weight.view(torch.uint8) for r in ranks], dim=0)
    cat_s = torch.cat([r.shard_weight_scale_inv.view(torch.uint8) for r in ranks], dim=0)
    assert torch.equal(cat_w[:1792], full_w)
    assert torch.equal(cat_s[:56], full_s)
    for r in ranks:
        assert torch.equal(r.full_weight.view(torch.uint8), full_w)
        assert torch.equal(r.full_weight_scale_inv.view(torch.uint8), full_s)
        assert r.shard_weight.data_ptr() == (
            r.weight.data_ptr() + r.tp_rank * expected_part * k
        )
    if tp_size == 3:
        assert not cat_w[1792:].any()
        assert (cat_s[56:] == 0x7F).all()

    for r in ranks:
        r.quant_method = SimpleNamespace(
            apply=lambda lyr, x, bias=None: (
                x
                @ (
                    lyr.shard_weight
                    if x.shape[0] <= 64
                    else lyr.full_weight
                )
                .view(torch.uint8)
                .float()
                .T
            )
        )
    gather_calls = []
    monkeypatch.setattr(
        linear_mod,
        "tensor_model_parallel_all_gather",
        lambda local_out: (
            gather_calls.append(local_out.shape[0]),
            torch.cat(
                [
                    r.quant_method.apply(r, torch.ones(local_out.shape[0], k))
                    for r in ranks
                ],
                dim=-1,
            ),
        )[1],
    )
    out, bias = ranks[0](torch.ones(5, k))
    assert bias is None
    assert out.shape == (5, 1792)
    assert gather_calls == ([5] if tp_size > 1 else [])
    if tp_size == 3:
        assert out.stride() == (1824, 1)
    expected = torch.ones(5, k) @ full_w.float().T
    torch.testing.assert_close(out, expected, rtol=0, atol=0)

    # Prefill / wide-decode (rows > 64) runs the full view locally without all-gather.
    gather_calls.clear()
    out_prefill, _ = ranks[0](torch.ones(65, k))
    assert out_prefill.shape == (65, 1792)
    assert gather_calls == []
    torch.testing.assert_close(
        out_prefill, torch.ones(65, k) @ full_w.float().T, rtol=0, atol=0
    )


def test_sp_prefill_with_sharded_fused_wqa_wkv_gathers_mxfp8(monkeypatch):
    """When ``fused_wqa_wkv`` is column-sharded across TP (``tp_size > 1``), SP prefill
    without a compressor gathers the already-cast local ``MXFP8Rows`` and local
    ``indexer.weights_proj`` in one ``gather_mxfp8`` call, skipping ``sp_rows.gather``
    and a second ``cast_mxfp8`` on ``hidden_states``."""
    from spark_ds41.model import attention, kernels, sp_prefill
    from spark_ds41.tilelang.linear import MXFP8Rows, provided_mxfp8

    module = _tilelang_layer(layer_id=5)
    module._ready = True
    module.q_lora_rank = 16
    module.n_local_heads = 2
    module._l2pf_wo = None
    module._l2pf_comp = None
    module.swa_cache_layer = SimpleNamespace(prefix="swa")

    local_x = torch.ones((4, 32), dtype=torch.bfloat16)
    local_q = MXFP8Rows(
        rows=local_x,
        values=torch.ones((64, 32), dtype=torch.uint8),
        scales=torch.ones((64, 1), dtype=torch.uint8),
    )
    gathered_x = torch.ones((10, 32), dtype=torch.bfloat16)
    gathered_q = MXFP8Rows(
        rows=gathered_x,
        values=torch.ones((64, 32), dtype=torch.uint8),
        scales=torch.ones((64, 1), dtype=torch.uint8),
    )
    gathered_w = torch.full((10, 4), 3.0, dtype=torch.bfloat16)
    events = []

    class _FakeSPRows:
        num_tokens = 10
        start = 4
        real_rows = 4

        def gather(self, _):
            raise AssertionError("BF16 gather should not run when local MXFP8 is provided")

        def gather_mxfp8(self, x_q, *extra):
            events.append(("gather_mxfp8", x_q is local_q, len(extra)))
            return (gathered_q, gathered_w)

    def sharded_wqa_wkv(h):
        events.append(("fused_wqa_wkv", h is gathered_x, provided_mxfp8(h) is gathered_q))
        return torch.ones((10, 16 + 512), dtype=torch.bfloat16), None

    sharded_wqa_wkv.tp_size = 4
    module.fused_wqa_wkv = sharded_wqa_wkv
    module._front = lambda qr_kv, pos: None
    module.q_norm = lambda x: x.contiguous()
    module.kv_norm = lambda x: x.contiguous()
    monkeypatch.setattr(
        kernels,
        "cast_mxfp8",
        lambda rows: (
            events.append(("cast_mxfp8", tuple(rows.shape))),
            MXFP8Rows(
                rows,
                torch.ones((64, rows.shape[1]), dtype=torch.uint8),
                torch.ones((64, 1), dtype=torch.uint8),
            ),
        )[1],
    )
    module.wq_b = lambda qr: torch.ones((qr.shape[0], 2 * 512), dtype=torch.bfloat16)
    module._rope = lambda x, pos, role: x
    module._cache_context_kv = lambda kv, pos: None
    module.indexer = SimpleNamespace(
        heads=4,
        wq_b=lambda qr: torch.ones((qr.shape[0], 4 * 128), dtype=torch.bfloat16),
        weights_proj=lambda h: (
            events.append(("weights_proj", tuple(h.shape))),
            torch.ones((h.shape[0], 4), dtype=torch.bfloat16),
        )[1],
    )
    module._quantize_index_query = lambda mode, iq, data, scale, positions=None: None
    seen_index_weights = []

    def check_forward_mqa(q, kv, pos, output, *, index_query=None, defer_wo_prefetch=False):
        seen_index_weights.append(index_query[2])
        if isinstance(output, tuple):
            output[0].zero_()
            output[1].zero_()
        else:
            output.zero_()

    module.forward_mqa = check_forward_mqa
    module._o_proj = lambda output, sp_rows=None: torch.zeros((4, 32), dtype=torch.bfloat16)
    metadata = {"swa": SimpleNamespace(is_decode=False)}
    monkeypatch.setattr(
        attention,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata=metadata),
    )
    monkeypatch.setattr(sp_prefill, "current", lambda: _FakeSPRows())
    with kernels.mxfp8_inputs(local_q):
        out = module._forward(torch.arange(10), local_x)
    assert out.shape == (4, 32)
    assert events == [
        ("weights_proj", (4, 32)),
        ("gather_mxfp8", True, 1),
        ("fused_wqa_wkv", True, True),
        ("cast_mxfp8", (10, 16)),
    ]
    assert len(seen_index_weights) == 1
    torch.testing.assert_close(seen_index_weights[0], gathered_w[4:8], rtol=0, atol=0)


def test_tp3_rank2_trims_zero_padded_output_group(monkeypatch):
    """On TP3 (8 output groups padded to 9), rank 2 trims its zero-padded 3rd group
    (heads 16..23) in ``setup_wo_projection`` before kernel declaration, while ranks
    0 and 1 keep all 3 real groups (24 heads)."""
    from torch import nn

    import contextlib

    from spark_ds41.model import attention
    from spark_ds41.tilelang import wo

    monkeypatch.setattr(
        wo,
        "TileLangWOProjection",
        lambda wo_a, wo_b, groups: SimpleNamespace(
            wo_a=wo_a, wo_b=wo_b, groups=groups
        ),
    )

    def make_layer():
        module = _tilelang_layer(layer_id=0)
        module.config.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(original_o_groups=8, o_groups=9)
        )
        module.n_groups = 9
        module.n_local_groups = 3
        module.n_local_heads = 24
        module.head_dim = 512
        module.o_lora_rank = 1024
        module.hidden_size = 5120
        module.attn_sink = nn.Parameter(
            torch.arange(24, dtype=torch.float32), requires_grad=False
        )
        module.wq_b = nn.Module()
        module.wq_b.weight = nn.Parameter(
            torch.zeros((24 * 512, 1280), dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        module.wq_b.weight_scale_inv = nn.Parameter(
            torch.ones((24 * 512 // 32, 1280 // 32), dtype=torch.uint8),
            requires_grad=False,
        )
        module.wo_a = nn.Module()
        module.wo_a.weight = nn.Parameter(
            torch.zeros((3 * 1024, 4096), dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        module.wo_a.weight_scale_inv = nn.Parameter(
            torch.ones((3 * 1024 // 32, 4096 // 32), dtype=torch.uint8),
            requires_grad=False,
        )
        module.wo_b = nn.Module()
        module.wo_b.weight = nn.Parameter(
            torch.zeros((5120, 3 * 1024), dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        module.wo_b.weight_scale_inv = nn.Parameter(
            torch.ones((5120 // 32, 3 * 1024 // 32), dtype=torch.uint8),
            requires_grad=False,
        )
        return module

    monkeypatch.setattr(attention, "get_tensor_model_parallel_world_size", lambda: 3)

    for rank in (0, 1):
        monkeypatch.setattr(attention, "get_tensor_model_parallel_rank", lambda: rank)
        layer = make_layer()
        layer.setup_wo_projection()
        assert layer.n_local_groups == 3
        assert layer.n_local_heads == 24
        assert layer.wq_b.weight.shape == (12288, 1280)
        assert layer._wo_projection_weights.groups == 3

    monkeypatch.setattr(attention, "get_tensor_model_parallel_rank", lambda: 2)
    layer_r2 = make_layer()
    layer_r2.setup_wo_projection()
    layer_r2.setup_wo_projection()  # idempotent
    assert layer_r2.n_local_groups == 2
    assert layer_r2.n_local_heads == 16
    assert layer_r2.attn_sink.shape == (16,)
    assert layer_r2.wq_b.weight.shape == (8192, 1280)
    assert layer_r2.wq_b.weight_scale_inv.shape == (8192 // 32, 1280 // 32)
    assert layer_r2.wo_a.weight.shape == (2048, 4096)
    assert layer_r2.wo_a.weight_scale_inv.shape == (2048 // 32, 4096 // 32)
    assert layer_r2.wo_b.weight.shape == (5120, 2048)
    assert layer_r2.wo_b.weight_scale_inv.shape == (5120 // 32, 2048 // 32)
    assert layer_r2._wo_projection_weights.groups == 2


@pytest.mark.parametrize("world_size", [5, 6, 7])
def test_tp5_tp6_tp7_trailing_ranks_trim_wholly_padded_groups(monkeypatch, world_size):
    """On TP5..TP7 (8 real groups padded to 2 groups/rank = 10/12/14), ranks 0..3
    keep 2 real groups (16 heads) while trailing ranks (rank 4 on TP5, ranks 4..5
    on TP6, ranks 4..6 on TP7) trim to 0 groups (0 heads), skip wq_b/MLA/WO-A/WO-B
    compute, and contribute exact zeros to the TP all-reduce."""
    from torch import nn

    from spark_ds41.model import attention, kernels, l2_prefetch

    padded_groups = 2 * world_size

    def make_layer():
        module = _tilelang_layer(layer_id=0)
        module.config.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(original_o_groups=8, o_groups=padded_groups)
        )
        module.n_groups = padded_groups
        module.n_local_groups = 2
        module.n_local_heads = 16
        module.head_dim = 512
        module.o_lora_rank = 1024
        module.hidden_size = 5120
        module.attn_sink = nn.Parameter(
            torch.arange(16, dtype=torch.float32), requires_grad=False
        )
        module.wq_b = nn.Module()
        module.wq_b.weight = nn.Parameter(
            torch.zeros((16 * 512, 1280), dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        module.wq_b.weight_scale_inv = nn.Parameter(
            torch.ones((16 * 512 // 32, 1280 // 32), dtype=torch.uint8),
            requires_grad=False,
        )
        module.wo_a = nn.Module()
        module.wo_a.weight = nn.Parameter(
            torch.zeros((2 * 1024, 4096), dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        module.wo_a.weight_scale_inv = nn.Parameter(
            torch.ones((2 * 1024 // 32, 4096 // 32), dtype=torch.uint8),
            requires_grad=False,
        )
        module.wo_b = nn.Module()
        module.wo_b.weight = nn.Parameter(
            torch.zeros((5120, 2 * 1024), dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        module.wo_b.weight_scale_inv = nn.Parameter(
            torch.ones((5120 // 32, 2 * 1024 // 32), dtype=torch.uint8),
            requires_grad=False,
        )
        return module

    monkeypatch.setattr(
        attention, "get_tensor_model_parallel_world_size", lambda: world_size
    )
    monkeypatch.setattr(l2_prefetch, "issue", lambda plan, rows: None)
    from spark_ds41.tilelang import columns

    monkeypatch.setattr(columns, "zero_", lambda out: out.zero_())

    for rank in range(world_size):
        monkeypatch.setattr(
            attention, "get_tensor_model_parallel_rank", lambda r=rank: r
        )
        layer = make_layer()
        layer.setup_wo_projection()
        layer.setup_wo_projection()  # idempotent
        if rank < 4:
            assert layer.n_local_groups == 2
            assert layer.n_local_heads == 16
            assert layer.wq_b.weight.shape == (8192, 1280)
            assert layer.wo_a.weight.shape == (2048, 4096)
            assert layer.wo_b.weight.shape == (5120, 2048)
        else:
            assert layer.n_local_groups == 0
            assert layer.n_local_heads == 0
            assert layer.attn_sink.shape == (0,)
            assert layer.wq_b.weight.shape == (0, 1280)
            assert layer.wq_b.weight_scale_inv.shape == (0, 1280 // 32)
            assert layer.wo_a.weight.shape == (0, 4096)
            assert layer.wo_a.weight_scale_inv.shape == (0, 4096 // 32)
            assert layer.wo_b.weight.shape == (5120, 0)
            assert layer.wo_b.weight_scale_inv.shape == (5120 // 32, 0)
            assert layer._wo_projection_weights.a.columns == 0

            # Verify forward on wholly padded rank skips wq_b, _rope("q"), _attend,
            # and zeroes local output before TP all_reduce.
            called = []
            layer.fused_wqa_wkv = lambda x: (
                torch.ones((x.shape[0], 1280 + 512), dtype=torch.bfloat16),
                None,
            )
            layer._front = lambda qr_kv, pos: (
                torch.ones((qr_kv.shape[0], 1280), dtype=torch.bfloat16),
                torch.ones((qr_kv.shape[0], 512), dtype=torch.bfloat16),
                ("q_cast", qr_kv.shape[0]),
            )
            layer.wq_b.forward = lambda qr: called.append("wq_b")
            layer._rope = lambda x, pos, role: called.append(f"rope_{role}") or x
            layer._attend = lambda *a, **kw: called.append("attend")
            layer._check_attention_rows = lambda mode, rows: None
            layer.swa_cache_layer = SimpleNamespace(prefix="swa")
            layer.indexer = None
            layer.o_proj_sp_enabled = False
            layer.is_draft = False
            layer.is_ced_decoder = False
            layer._owner = lambda: layer
            layer.tp_size = world_size
            layer._ready = True
            layer._l2pf_ffn = None
            all_reduced = []
            monkeypatch.setattr(
                attention,
                "get_tp_group",
                lambda: SimpleNamespace(
                    all_reduce=lambda t: (all_reduced.append(t.clone()), t)[1]
                ),
            )
            metadata = {layer.swa_cache_layer.prefix: SimpleNamespace(is_decode=True)}
            monkeypatch.setattr(
                attention,
                "get_forward_context",
                lambda m=metadata: SimpleNamespace(attn_metadata=m),
            )
            x = torch.ones((5, 5120), dtype=torch.bfloat16)
            out = layer._forward(torch.arange(5), x)
            assert called == []
            assert len(all_reduced) == 1
            assert all_reduced[0].shape == (5, 5120)
            assert not all_reduced[0].any()
            assert torch.equal(out, torch.zeros((5, 5120), dtype=torch.bfloat16))


@pytest.mark.parametrize("world_size", [1, 3, 4, 5])
def test_sp_wo_rank_groups_and_declaration_binds_peer_shards(monkeypatch, world_size):
    """Encoder attention layers record every TP rank's trimmed WO group count,
    declare all distinct peer WO-B prefill GEMM widths before cache freeze, bind
    trimmed peer WO-B shards while reusing this rank's own shard in place, and
    leave CED decoder / draft layers on their single local shard."""
    from torch import nn

    import contextlib

    from spark_ds41.model import attention
    from spark_ds41.tilelang import prepare
    from spark_ds41.tilelang import wo as tl_wo

    monkeypatch.setattr(
        attention, "get_tensor_model_parallel_world_size", lambda: world_size
    )
    orig_groups = 8
    padded_groups = {1: 8, 3: 9, 4: 8, 5: 10}[world_size]
    per_rank_padded = padded_groups // world_size

    def make_layer(rank: int, *, is_ced_decoder: bool = False, is_draft: bool = False):
        module = _tilelang_layer(layer_id=20 if is_ced_decoder else 0)
        module.config.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(
                original_o_groups=orig_groups, o_groups=padded_groups
            )
        )
        module.is_ced_decoder = is_ced_decoder
        module.is_draft = is_draft
        module.n_groups = padded_groups
        module.n_local_groups = per_rank_padded
        module.n_local_heads = per_rank_padded * 8
        module.head_dim = 64
        module.o_lora_rank = 128
        module.hidden_size = 256
        module.attn_sink = nn.Parameter(
            torch.arange(module.n_local_heads, dtype=torch.float32),
            requires_grad=False,
        )
        module.wq_b = nn.Module()
        module.wq_b.weight = nn.Parameter(
            torch.zeros((module.n_local_heads * 64, 128), dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        module.wq_b.weight_scale_inv = nn.Parameter(
            torch.ones(
                (module.n_local_heads * 64 // 32, 128 // 32), dtype=torch.uint8
            ),
            requires_grad=False,
        )
        w_a = torch.full(
            (per_rank_padded * 128, 8 * 64), rank + 1, dtype=torch.uint8
        ).view(torch.float8_e4m3fn)
        s_a = torch.full(
            (per_rank_padded * 128 // 32, 8 * 64 // 32),
            120 + rank,
            dtype=torch.uint8,
        )
        w_b = torch.full(
            (256, per_rank_padded * 128), 10 + rank, dtype=torch.uint8
        ).view(torch.float8_e4m3fn)
        s_b = torch.full(
            (256 // 32, per_rank_padded * 128 // 32),
            124 + rank,
            dtype=torch.uint8,
        )
        module.wo_a = nn.Module()
        module.wo_a.weight = nn.Parameter(w_a, requires_grad=False)
        module.wo_a.weight_scale_inv = nn.Parameter(s_a, requires_grad=False)
        module.wo_b = nn.Module()
        module.wo_b.weight = nn.Parameter(w_b, requires_grad=False)
        module.wo_b.weight_scale_inv = nn.Parameter(s_b, requires_grad=False)
        return module

    for flag in ("is_ced_decoder", "is_draft"):
        monkeypatch.setattr(attention, "get_tensor_model_parallel_rank", lambda: 0)
        non_sp = make_layer(0, **{flag: True})
        non_sp.setup_wo_projection()
        assert non_sp._wo_projection_weights.sp_rank_groups == ()
        assert non_sp._wo_projection_weights.sp_shards is None

    expected_groups = {
        1: (),
        3: (3, 3, 2),
        4: (2, 2, 2, 2),
        5: (2, 2, 2, 2, 0),
    }[world_size]
    layers = []
    declared_by_rank = []
    for rank in range(world_size):
        monkeypatch.setattr(attention, "get_tensor_model_parallel_rank", lambda r=rank: r)
        layer = make_layer(rank)
        layer.setup_wo_projection()
        proj = layer._wo_projection_weights
        assert proj.sp_rank_groups == expected_groups
        regs = []
        monkeypatch.setattr(
            prepare,
            "declare",
            lambda calls=None, bind=None, warm=None, regs=regs: regs.append(
                (calls, bind)
            ),
        )
        proj.declare_kernels()
        layers.append(layer)
        declared_by_rank.append(regs)

    if world_size == 1:
        assert len(declared_by_rank[0]) == 2
        return

    monkeypatch.setattr(
        prepare,
        "launch",
        lambda entry: ("launched", getattr(entry[0], "__name__", type(entry[0]).__name__), entry[1], entry[2]),
    )
    max_cols = max(expected_groups) * 128
    max_sf_words = max_cols // 128
    padded_weights = []
    padded_sfs = []
    for rank, layer in enumerate(layers):
        b = layer._wo_projection_weights.b
        w = torch.zeros((256, max_cols), dtype=b.weight.dtype)
        w[:, : b.weight.shape[1]].copy_(b.weight)
        sf = torch.zeros((256 // 32, max_sf_words), dtype=b.tilelang_weight_sf.dtype)
        sf[:, : b.tilelang_weight_sf.shape[1]].copy_(b.tilelang_weight_sf)
        padded_weights.append(w)
        padded_sfs.append(sf)
    all_w = torch.cat(padded_weights, dim=0)
    all_sf = torch.cat(padded_sfs, dim=0)

    def fake_all_gather(tensor, dim=0):
        assert dim == 0
        if tensor.dtype == torch.uint32:
            return all_sf.clone()
        return all_w.clone()

    monkeypatch.setattr(tl_wo, "tensor_model_parallel_all_gather", fake_all_gather)

    expected_cols = {g * 128 for g in expected_groups if g > 0}
    for rank, (layer, regs) in enumerate(zip(layers, declared_by_rank)):
        assert len(regs) == (3 if expected_groups[rank] > 0 else 2)
        extra_calls = list(regs[-1][0]())
        gemm_cols = {
            call[1][1]
            for call in extra_calls
            if call[0] is tl_wo.mxfp8_gemm
        }
        assert gemm_cols == expected_cols
        monkeypatch.setattr(
            tl_wo, "get_tensor_model_parallel_rank", lambda r=rank: r
        )
        for _, bind in regs:
            if bind is not None:
                bind()
        proj = layer._wo_projection_weights
        assert proj.sp_shards is not None and len(proj.sp_shards) == world_size
        assert proj.sp_shards[rank] is proj.b
        for peer, g in enumerate(expected_groups):
            shard = proj.sp_shards[peer]
            assert shard.weight.shape == (256, g * 128)
            assert shard.tilelang_weight_sf.shape == (256 // 32, g * 128 // 128)
            assert torch.equal(
                shard.weight.view(torch.uint8),
                layers[peer]._wo_projection_weights.b.weight.view(torch.uint8),
            )
            assert torch.equal(
                shard.tilelang_weight_sf,
                layers[peer]._wo_projection_weights.b.tilelang_weight_sf,
            )


@pytest.mark.parametrize("world_size", [3, 4, 5])
@pytest.mark.parametrize("tokens", [10, 12, 205])
@pytest.mark.parametrize("unreduced", [True, False])
@pytest.mark.parametrize("nonfinite", [False, True])
def test_sp_wo_local_exchange_matches_full_row_parts_and_rank_order_sum(
    monkeypatch, world_size, tokens, unreduced, nonfinite
):
    """Exchanging WO-A's native MXFP8 ``(xq, sf)`` output and running each rank's
    WO-B shard on local rows reproduces every rank slot of ``parts`` and its
    rank-order sum bit-for-bit across finite, signed-zero, and non-finite inputs,
    while running WO-A once per rank and zeroing pad rows only through
    ``columns.zero_``."""
    from torch import nn

    from spark_ds41.model import attention, l2_prefetch, sp_prefill
    from spark_ds41.tilelang import collectives, columns
    from spark_ds41.tilelang import wo as tl_wo

    groups_by_rank = {
        3: (3, 3, 2),
        4: (2, 2, 2, 2),
        5: (2, 2, 2, 2, 0),
    }[world_size]
    rank_width = 512
    head_dim = 64
    hidden = 1280

    zero_calls = []

    def cpu_zero_(out: torch.Tensor) -> torch.Tensor:
        nbytes = out.numel() * out.element_size()
        assert out.is_contiguous() and nbytes % 16 == 0
        zero_calls.append(tuple(out.shape))
        out.view(torch.uint8).fill_(0)
        return out

    monkeypatch.setattr(columns, "zero_", cpu_zero_)

    def refuse_torch_zero(self, *args, **kwargs):
        raise AssertionError("a pad row was zeroed by torch.Tensor.zero_")

    monkeypatch.setattr(torch.Tensor, "zero_", refuse_torch_zero)

    gen = torch.Generator().manual_seed(4100 + world_size * 100 + tokens)
    layers = []
    inputs = []
    wo_a_calls = {r: [] for r in range(world_size)}

    def run_wo_b_ref(xq, weight, sf_u32, weight_sf, out):
        # Exact block-32 FP32 accumulation per rank shard, rounded once to BF16.
        m = out.shape[0]
        k = xq.shape[1]
        xq = xq[:m]
        n = weight.shape[0]
        sf_a = sf_u32.view(torch.uint8)[:m, : k // 32]
        sf_b = weight_sf.view(torch.uint8)[:, : k // 32]
        scale_a = torch.ldexp(
            torch.ones((m, k // 32), dtype=torch.float32),
            sf_a.to(torch.int32) - 127,
        ).repeat_interleave(32, dim=1)
        scale_b = (
            torch.ldexp(
                torch.ones((n // 32, k // 32), dtype=torch.float32),
                sf_b.to(torch.int32) - 127,
            )
            .repeat_interleave(32, dim=0)
            .repeat_interleave(32, dim=1)
        )
        a_fp32 = xq.to(torch.float32) * scale_a
        b_fp32 = weight.to(torch.float32) * scale_b
        acc = torch.zeros((m, n), dtype=torch.float32)
        for k0 in range(0, k, 128):
            acc = acc + a_fp32[:, k0 : k0 + 128] @ b_fp32[:, k0 : k0 + 128].T
        out.copy_(acc.to(torch.bfloat16))

    for rank, groups in enumerate(groups_by_rank):
        cols = groups * rank_width
        heads = groups * 8
        layer = _tilelang_layer(layer_id=0)
        layer.hidden_size = hidden
        layer._l2pf_ffn = f"ffn_{rank}"
        wo_a = nn.Module()
        wo_a.weight = nn.Parameter(
            torch.randint(
                0, 120, (cols, 8 * head_dim), generator=gen, dtype=torch.uint8
            ).view(torch.float8_e4m3fn),
            requires_grad=False,
        )
        wo_a.weight_scale_inv = nn.Parameter(
            torch.randint(
                125,
                129,
                (cols // 32, 8 * head_dim // 32),
                generator=gen,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        wo_b = nn.Module()
        wo_b.weight = nn.Parameter(
            torch.randint(
                0, 120, (hidden, cols), generator=gen, dtype=torch.uint8
            ).view(torch.float8_e4m3fn),
            requires_grad=False,
        )
        wo_b.weight_scale_inv = nn.Parameter(
            torch.randint(
                125,
                129,
                (hidden // 32, cols // 32),
                generator=gen,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        proj = tl_wo.TileLangWOProjection(wo_a, wo_b, groups=groups)
        proj.enable_sp(groups_by_rank)
        proj.b.tilelang_decode_rows = 128
        proj.b.tilelang_prefill = run_wo_b_ref
        proj.b.tilelang_decode = {16: run_wo_b_ref, 32: run_wo_b_ref, 64: run_wo_b_ref, 96: run_wo_b_ref}
        proj.b.tilelang_decode_repeated = {64: run_wo_b_ref}
        proj.b.tilelang_wide = {96: 96}

        def make_a_call(r, cols_r):
            def a_call(x, xq, sf, partials=None):
                m = x.shape[0]
                wo_a_calls[r].append(m)
                vals = x.reshape(m, -1)[:, :cols_r].to(torch.float8_e4m3fn)
                xq.copy_(vals)
                sf.fill_(127 + (r % 2))

            return a_call

        a_fn = make_a_call(rank, cols)

        class _FakeA:
            columns = cols
            partial_specs = staticmethod(lambda rows: ())

            def __call__(self, x, xq, sf, partials=None, _fn=a_fn):
                return _fn(x, xq, sf, partials)

        proj.a = _FakeA()
        layer._wo_projection_weights = proj
        layers.append(layer)

        o_r = (torch.randn((tokens, heads, head_dim), generator=gen) * 0.5).bfloat16()
        if heads > 0:
            o_r[0, 0, 0] = -0.0
            if nonfinite:
                o_r[1, 0, 0] = float("nan")
                o_r[2, 0, 1] = float("inf")
                o_r[3, 0, 2] = -float("inf")
        inputs.append(o_r)

    for rank, layer in enumerate(layers):
        proj = layer._wo_projection_weights
        proj.sp_shards = tuple(
            proj.b
            if peer == rank
            else tl_wo._PeerWeight(
                layers[peer]._wo_projection_weights.b.weight.clone(),
                layers[peer]._wo_projection_weights.b.tilelang_weight_sf.clone(),
                run_wo_b_ref,
            )
            for peer in range(world_size)
        )

    ws = torch.empty(16 * 1024 * 1024, dtype=torch.uint8)
    monkeypatch.setattr(tl_wo, "current_preallocated_workspace", lambda: ws)

    # Full-row reference on each rank before collective exchange / reduction.
    padded_rows = sp_prefill.SPRows(tokens, world_size, 0).padded_rows
    local_rows = padded_rows // world_size
    full_rank_outputs = []
    for rank, layer in enumerate(layers):
        padded = torch.zeros((padded_rows, hidden), dtype=torch.bfloat16)
        layer._wo_projection_weights(inputs[rank], padded[:tokens])
        full_rank_outputs.append(padded.view(world_size, local_rows, hidden))
    for r in wo_a_calls:
        wo_a_calls[r].clear()

    # Simulate the two-step collective exchange (xq and sf) across all ranks.
    sent_xq = {}
    sent_sf = {}
    for rank, layer in enumerate(layers):
        proj = layer._wo_projection_weights
        cols_r = proj.a.columns
        sf_bytes_r = cols_r // 32
        xq_s = torch.empty((world_size, local_rows, cols_r), dtype=torch.float8_e4m3fn)
        sf_s = torch.empty((world_size, local_rows, sf_bytes_r), dtype=torch.uint8)
        if cols_r:
            proj.a(
                inputs[rank].view(tokens, -1),
                xq_s.view(padded_rows, cols_r)[:tokens],
                sf_s.view(padded_rows, sf_bytes_r)[:tokens],
                None,
            )
            if tokens < padded_rows:
                cpu_zero_(xq_s.view(padded_rows, cols_r)[tokens:])
                cpu_zero_(sf_s.view(padded_rows, sf_bytes_r)[tokens:])
        sent_xq[rank] = xq_s
        sent_sf[rank] = sf_s
    for r in wo_a_calls:
        wo_a_calls[r].clear()
    zero_calls.clear()

    exchanged_bytes = {r: 0 for r in range(world_size)}

    def fake_exchange_into(self, send, recv):
        r = self.rank
        src_table = sent_xq if send.dtype == torch.float8_e4m3fn else sent_sf
        for peer in range(self.world_size):
            if peer != r:
                exchanged_bytes[r] += send[peer].numel() * send.element_size()
                recv[peer].copy_(src_table[peer][r])

    monkeypatch.setattr(sp_prefill.SPRows, "exchange_into", fake_exchange_into)
    prefetched = []
    monkeypatch.setattr(
        l2_prefetch, "issue", lambda plan, rows: prefetched.append((plan, rows))
    )

    for rank, layer in enumerate(layers):
        sp = sp_prefill.SPRows(tokens, world_size, rank, unreduced=unreduced)
        actual = layer._o_proj(inputs[rank], sp_rows=sp)
        expected_parts = torch.stack(
            [full_rank_outputs[peer][rank] for peer in range(world_size)], dim=0
        )
        assert wo_a_calls[rank] == ([tokens] if groups_by_rank[rank] > 0 else [])
        cols_r = groups_by_rank[rank] * rank_width
        expected_wire = (world_size - 1) * local_rows * (cols_r + cols_r // 32)
        assert exchanged_bytes[rank] == expected_wire
        baseline_wire = (world_size - 1) * local_rows * hidden * 2
        assert exchanged_bytes[rank] < baseline_wire
        if unreduced:
            assert actual.shape == (world_size, local_rows, hidden)
            assert torch.equal(
                actual.view(torch.int16), expected_parts.view(torch.int16)
            )
            summed = collectives.RankOrderParts(actual).sum()
            expected_sum = collectives.RankOrderParts(expected_parts).sum()
            assert torch.equal(
                summed.view(torch.int16), expected_sum.view(torch.int16)
            )
        else:
            expected_sum = collectives.rank_order_sum(list(expected_parts.unbind(0)))
            assert actual.shape == (local_rows, hidden)
            assert torch.equal(
                actual.view(torch.int16), expected_sum.view(torch.int16)
            )
    assert prefetched == [(f"ffn_{r}", tokens) for r in range(world_size)]


@pytest.mark.parametrize("world_size", [3, 4, 5])
def test_sp_wo_local_exchange_matches_native_tilelang_kernels_on_sm12x(monkeypatch, world_size):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("DeepSeek-V4.1 TileLang WO kernels require SM12x")
    pytest.importorskip("tilelang")
    from torch import nn

    from spark_ds41.model import sp_prefill
    from spark_ds41.tilelang import collectives
    from spark_ds41.tilelang import wo as tl_wo

    groups_by_rank = (
        (3, 3, 2) if world_size == 3 else (2, 2, 2, 2) if world_size == 4 else (2, 2, 2, 2, 0)
    )
    rank_width = 1024
    head_dim = 512
    hidden = 5120
    gen = torch.Generator(device="cuda").manual_seed(4200 + world_size)

    projections = []
    for rank, groups in enumerate(groups_by_rank):
        cols = groups * rank_width
        wo_a = nn.Module()
        wo_a.weight = nn.Parameter(
            torch.randint(
                0, 120, (cols, 8 * head_dim), generator=gen, device="cuda", dtype=torch.uint8
            ).view(torch.float8_e4m3fn),
            requires_grad=False,
        )
        wo_a.weight_scale_inv = nn.Parameter(
            torch.randint(
                118,
                124,
                (cols // 32, 8 * head_dim // 32),
                generator=gen,
                device="cuda",
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        wo_b = nn.Module()
        wo_b.weight = nn.Parameter(
            torch.randint(
                0, 120, (hidden, cols), generator=gen, device="cuda", dtype=torch.uint8
            ).view(torch.float8_e4m3fn),
            requires_grad=False,
        )
        wo_b.weight_scale_inv = nn.Parameter(
            torch.randint(
                118,
                124,
                (hidden // 32, cols // 32),
                generator=gen,
                device="cuda",
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        proj = tl_wo.TileLangWOProjection(wo_a, wo_b, groups=groups)
        proj.enable_sp(groups_by_rank)
        if groups > 0:
            proj.a.kernels = {
                b: c[0](*c[1], **c[2]) for b, c in proj.a._kernels()["kernels"].items()
            }
            r_call = proj.a._kernels()["reduce"]
            proj.a.reduce = r_call[0](*r_call[1], **r_call[2])
        p_calls = {
            c: call[0](*call[1], **call[2])
            for c, call in proj._sp_prefill_calls().items()
        }
        proj.b.tilelang_prefill = p_calls.get(cols)
        proj.b.tilelang_decode_rows = 128
        projections.append((proj, p_calls))

    for rank, (proj, p_calls) in enumerate(projections):
        proj.sp_shards = tuple(
            proj.b
            if peer == rank
            else tl_wo._PeerWeight(
                projections[peer][0].b.weight,
                projections[peer][0].b.tilelang_weight_sf,
                p_calls.get(groups_by_rank[peer] * rank_width),
            )
            for peer in range(world_size)
        )

    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    monkeypatch.setattr(tl_wo, "current_preallocated_workspace", lambda: ws)

    for tokens in (205, 206, 207, 2048):
        padded = sp_prefill.SPRows(tokens, world_size, 0).padded_rows
        local = padded // world_size
        o_inputs = [
            (torch.randn((tokens, g * 8, head_dim), generator=gen, device="cuda") * 0.25).bfloat16()
            for g in groups_by_rank
        ]
        for o_r in o_inputs:
            if o_r.numel() > 0:
                o_r[0, 0, 0] = -0.0
                o_r[1, 0, 1] = float("nan")
                o_r[2, 0, 2] = float("inf")
                o_r[3, 0, 3] = -float("inf")
        ref_blocks = []
        for rank, (proj, _) in enumerate(projections):
            full_out = torch.zeros((padded, hidden), dtype=torch.bfloat16, device="cuda")
            proj(o_inputs[rank], full_out[:tokens])
            ref_blocks.append(full_out.view(world_size, local, hidden))
        for rank, (proj, _) in enumerate(projections):
            sp = sp_prefill.SPRows(tokens, world_size, rank, unreduced=True)
            real = sp.real_rows
            parts = torch.empty((world_size, local, hidden), dtype=torch.bfloat16, device="cuda")
            for peer, (peer_proj, _) in enumerate(projections):
                cols_p = peer_proj.a.columns
                xq = torch.zeros((padded, cols_p), dtype=torch.float8_e4m3fn, device="cuda")
                sf = torch.zeros((padded, cols_p // 32), dtype=torch.uint8, device="cuda")
                if cols_p > 0:
                    peer_proj.a(o_inputs[peer].view(tokens, -1), xq[:tokens], sf[:tokens], None)
                xq_local = xq.view(world_size, local, cols_p)[rank]
                sf_local = sf.view(world_size, local, cols_p // 32)[rank]
                proj._project_sp_shard(peer, xq_local, sf_local, parts[peer], real, local)
            expected = torch.stack([ref_blocks[peer][rank] for peer in range(world_size)], dim=0)
            assert torch.equal(parts.view(torch.int16), expected.view(torch.int16)), (
                world_size,
                tokens,
                rank,
            )
            actual_sum = collectives.RankOrderParts(parts).sum()
            expected_sum = collectives.RankOrderParts(expected).sum()
            assert torch.equal(actual_sum.view(torch.int16), expected_sum.view(torch.int16))


def test_decode_two_stream_overlap_schedules_disjoint_workspaces(monkeypatch):
    """On decode steps, ``_forward`` forks ``aux_stream`` with disjoint workspace
    slices: KV+Index source layers overlap ``_index_query`` with the post-gather
    compressor + index-key write chain and overlap ``_rope(q)`` + decode metadata
    with ``_index_chunk``; index-only reindex layers overlap ``_rope(q)`` +
    ``indexer.weights_proj`` with ``indexer.wq_b``."""
    import contextlib

    from spark_ds41.model import attention
    from spark_ds41.model.compressor import DeepseekCompressor
    from spark_ds41.tilelang.linear import MXFP8Rows
    from vllm.v1.worker import workspace as ws_mod

    events = []
    ws_buf = torch.zeros(65536, dtype=torch.uint8)

    class _FakeStream:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, other):
            events.append(("wait_stream", self.name, getattr(other, "name", "main")))

    main_s = _FakeStream("main")
    aux_s = _FakeStream("aux")
    active_stream = [main_s]

    @contextlib.contextmanager
    def fake_stream_ctx(s):
        prev = active_stream[0]
        active_stream[0] = s
        try:
            yield
        finally:
            active_stream[0] = prev

    class _FakeWM:
        def get_simultaneous(self, *specs):
            out, off = [], 0
            for shape, dtype in specs:
                n = dtype.itemsize
                for d in shape:
                    n *= d
                out.append(ws_buf[off : off + n].view(dtype).view(shape))
                off += (n + 255) // 256 * 256
            return tuple(out)

    monkeypatch.setattr(attention, "aux_stream", lambda: aux_s)
    monkeypatch.setattr(attention, "current_workspace_manager", lambda: _FakeWM())
    monkeypatch.setattr(attention, "retain_cuda_graph_capture_resource", lambda _: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: active_stream[0])
    monkeypatch.setattr(torch.cuda, "stream", fake_stream_ctx)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, s: None)

    module = _tilelang_layer(layer_id=2)
    module._ready = True
    module.is_draft = False
    module.index_source_layer_id = 2
    module._context = {module.prefix: module}
    module._draft_replays = False
    module._l2pf_wo = None
    module._l2pf_comp = None
    module._owner = lambda: module
    module.q_lora_rank = 16
    module.n_local_heads = 2
    module.compress_ratio = 2
    module._main_page = 64
    module._index_page = 64
    module._index_width = 16
    module.DECODE_CHUNK = 64
    module.INDEX_CHUNK = 64
    module.candidate_source_layer = 20
    module._attention_geometry()
    module._short_index_shape = None
    module.topk_indices_buffer = torch.zeros(64, 512, dtype=torch.int32)
    module._index_pages = torch.zeros(64, 16, dtype=torch.int32)
    module._active = torch.tensor([1024], dtype=torch.int32)
    module.kv_cache = torch.zeros(4, 64 * 288, dtype=torch.uint8)
    module.swa_cache_layer = SimpleNamespace(
        prefix="swa", block_size=64, kv_cache=torch.zeros(4, 64 * 528, dtype=torch.uint8)
    )
    module.rotary_emb = SimpleNamespace(
        cos_sin_cache=SimpleNamespace(is_cuda=True, shape=(4096, 64))
    )

    comp = DeepseekCompressor.__new__(DeepseekCompressor)
    torch.nn.Module.__init__(comp)
    comp.compress_ratio = 2
    comp._values = torch.zeros(64, 512)
    comp._latent = torch.zeros(64, 512, dtype=torch.bfloat16)
    comp._slots = torch.arange(64, dtype=torch.int64)
    comp.state_cache = SimpleNamespace(prefix="state")
    monkeypatch.setattr(
        DeepseekCompressor,
        "_project_local",
        lambda self, h: (events.append(("project_local", active_stream[0].name)), "gathered")[1],
    )
    monkeypatch.setattr(
        DeepseekCompressor,
        "_finish_project",
        lambda self, g, r: events.append(
            ("finish_project", active_stream[0].name, g, ws_mod.current_preallocated_workspace().data_ptr())
        ),
    )
    monkeypatch.setattr(
        DeepseekCompressor,
        "_forward_tilelang",
        lambda self, r, m, s, **kw: events.append(
            ("forward_tilelang", active_stream[0].name, kw["kv_cache"] is module.kv_cache)
        ),
    )
    module.compressor = comp

    def fake_wqb(qr):
        events.append(("indexer.wq_b", active_stream[0].name, ws_mod.current_preallocated_workspace().data_ptr()))
        return torch.zeros(qr.shape[0], 4 * 128, dtype=torch.bfloat16)

    fake_wqb.quant_method = SimpleNamespace(get_workspace_size=lambda lyr, n: 1024)

    def fake_hw(h):
        events.append(("indexer.weights_proj", active_stream[0].name, ws_mod.current_preallocated_workspace().data_ptr()))
        return torch.ones(h.shape[0], 4, dtype=torch.bfloat16)

    fake_hw.quant_method = SimpleNamespace(get_workspace_size=lambda lyr, n: 2048)

    def fake_wk(lat):
        events.append(("indexer.wk", active_stream[0].name, ws_mod.current_preallocated_workspace().data_ptr()))
        return torch.zeros(lat.shape[0], 128, dtype=torch.bfloat16)

    fake_wk.quant_method = SimpleNamespace(get_workspace_size=lambda lyr, n: 1536)

    module.indexer = SimpleNamespace(
        heads=4,
        wq_b=fake_wqb,
        weights_proj=fake_hw,
        wk=fake_wk,
        k_norm=SimpleNamespace(weight=torch.ones(128), variance_epsilon=1e-6),
        k_cache=SimpleNamespace(prefix="idx", kv_cache=torch.zeros(4, 64 * 132, dtype=torch.uint8)),
    )
    cls = type(module)
    monkeypatch.setattr(
        cls,
        "_quantize_index_query",
        lambda self, mode, iq, d, s, positions=None: None,
    )
    monkeypatch.setattr(
        cls,
        "_write_index_keys",
        lambda self, k, slots, positions=None: events.append(("write_index_keys", active_stream[0].name)),
    )
    monkeypatch.setattr(
        cls,
        "_rope",
        lambda self, x, pos, role: (events.append(("rope", role, active_stream[0].name)), x)[1],
    )
    monkeypatch.setattr(
        cls,
        "_write_decode_metadata",
        lambda self, bufs, swa, main, rows: events.append(("decode_metadata", active_stream[0].name)),
    )
    monkeypatch.setattr(
        cls,
        "_check_attention_rows",
        lambda self, mode, rows: None,
    )
    monkeypatch.setattr(
        cls,
        "_attention_scratch_specs",
        lambda self, mode, rows: (((256,), torch.uint8),),
    )
    monkeypatch.setattr(
        cls,
        "_index_chunk",
        lambda self, mode, rows, **kw: events.append(("index_chunk", active_stream[0].name)),
    )
    monkeypatch.setattr(
        cls,
        "_attend",
        lambda self, mode, q, output, **kw: (
            events.append(("attend", active_stream[0].name)),
            (output[0].zero_(), output[1].zero_()) if isinstance(output, tuple) else output.zero_(),
        ),
    )
    from spark_ds41.tilelang import metadata as tl_metadata

    monkeypatch.setattr(
        tl_metadata,
        "pages",
        lambda *a, **k: events.append(("pages", active_stream[0].name)),
    )

    q_cast = MXFP8Rows(
        torch.zeros(4, 16, dtype=torch.bfloat16),
        torch.zeros(64, 16, dtype=torch.uint8),
        torch.zeros(64, 4, dtype=torch.uint8),
    )
    module.fused_wqa_wkv = lambda h: (torch.zeros(4, 528, dtype=torch.bfloat16), None)
    module._front = lambda qr_kv, pos: (
        q_cast.rows,
        torch.zeros(4, 512, dtype=torch.bfloat16),
        q_cast,
    )
    module.wq_b = lambda qr: torch.zeros(4, 2 * 512, dtype=torch.bfloat16)
    module._o_proj = lambda out, sp_rows=None: (out[0] if isinstance(out, tuple) else out).view(4, -1).to(torch.bfloat16)

    swa_meta = SimpleNamespace(
        is_decode=True,
        slot_mapping=torch.arange(4, dtype=torch.int64),
        req_id_per_token=torch.arange(4, dtype=torch.int32),
        cache_lengths=torch.full((4,), 64, dtype=torch.int32),
        block_table=torch.ones((4, 16), dtype=torch.int32),
        positions=torch.arange(4, dtype=torch.int64),
        query_start_loc=torch.arange(5, dtype=torch.int32),
        request_positions=torch.zeros(4, dtype=torch.int64),
    )
    ctx = SimpleNamespace(
        attn_metadata={
            "swa": swa_meta,
            module.prefix: swa_meta,
            "state": swa_meta,
            "idx": swa_meta,
        }
    )
    monkeypatch.setattr(attention, "get_forward_context", lambda: ctx)

    module._forward(torch.arange(4, dtype=torch.int64), torch.zeros(4, 32, dtype=torch.bfloat16))

    # project_local runs on main before forking aux; _index_query runs on aux while
    # finish_project + forward_tilelang + wk + write_index_keys run on main with a
    # disjoint workspace pointer; then rope(q) + decode_metadata run on aux while
    # index_chunk runs on main.
    aux_ptrs = {e[2] for e in events if e[0] in ("indexer.wq_b", "indexer.weights_proj")}
    main_ptrs = {e[2] for e in events if e[0] == "indexer.wk"}
    assert len(aux_ptrs) == 1 and len(main_ptrs) == 1
    assert aux_ptrs != main_ptrs
    names = [(e[0], e[1]) if e[0] != "rope" else (e[0], e[1], e[2]) for e in events]
    assert ("project_local", "main") in names
    assert ("indexer.wq_b", "aux") in names
    assert ("indexer.weights_proj", "aux") in names
    assert ("forward_tilelang", "main") in names
    assert ("indexer.wk", "main") in names
    assert ("write_index_keys", "main") in names
    assert ("pages", "main") in names
    assert ("rope", "q", "aux") in names
    assert ("decode_metadata", "aux") in names
    assert ("index_chunk", "main") in names
    assert ("attend", "main") in names

    # Index-only reindex layer (compressor is None): rope(q) + weights_proj on aux
    # overlap with wq_b on main with disjoint workspaces, joining before forward_mqa.
    events.clear()
    module.compressor = None
    module._forward(torch.arange(4, dtype=torch.int64), torch.zeros(4, 32, dtype=torch.bfloat16))
    wqb_ptrs = {e[2] for e in events if e[0] == "indexer.wq_b"}
    hw_ptrs = {e[2] for e in events if e[0] == "indexer.weights_proj"}
    assert len(wqb_ptrs) == 1 and len(hw_ptrs) == 1 and wqb_ptrs != hw_ptrs
    names_reidx = [(e[0], e[1]) if e[0] != "rope" else (e[0], e[1], e[2]) for e in events]
    assert ("rope", "q", "aux") in names_reidx
    assert ("indexer.weights_proj", "aux") in names_reidx
    assert ("indexer.wq_b", "main") in names_reidx
    assert ("index_chunk", "main") in names_reidx
    assert ("attend", "main") in names_reidx

    # A rank-split decode step (24 rows or more, or a long eager decode) deals
    # index rows across TP ranks. The deferred rope(q) and shared decode
    # metadata must still run once per forward on a rank dealt no rows (which
    # scores no index chunk, e.g. rank 7 of 25..28 rows at TP8), issued before
    # gather so they overlap with the all-gather; and must run only once across
    # multiple index chunks and stay skipped on headless ranks (n_local_heads=0).
    module.compressor = comp

    class _FakeSplit:
        local_rows = 2

        def __init__(self, start, real_rows):
            self.start, self.real_rows = start, real_rows

        def gather(self, x):
            events.append(("gather", active_stream[0].name))
            return torch.zeros(4, 512, dtype=torch.int32)

    def _reset_forward_state():
        events.clear()
        for key in [k for k in vars(ctx) if k != "attn_metadata"]:
            delattr(ctx, key)

    for split in (_FakeSplit(4, 0), _FakeSplit(0, 2)):
        _reset_forward_state()
        monkeypatch.setattr(
            cls, "_decode_index_split", lambda self, *a, _split=split: _split
        )
        module._forward(
            torch.arange(4, dtype=torch.int64),
            torch.zeros(4, 32, dtype=torch.bfloat16),
        )
        real = split.real_rows
        assert [e for e in events if e[:2] == ("rope", "q")] == [
            ("rope", "q", "aux")
        ], real
        assert events.count(("decode_metadata", "aux")) == 1, real
        assert events.count(("index_chunk", "main")) == (1 if real else 0), real
        assert events.count(("gather", "main")) == 1, real
        assert events.count(("attend", "main")) == 1, real
        assert events.index(("rope", "q", "aux")) < events.index(("gather", "main")), real
        assert events.index(("rope", "q", "aux")) < events.index(("attend", "main")), real

    # Multi-chunk scoring with pending_aux issues deferred aux work once, not
    # once per chunk (also guards reference-check passes with _INDEX_SPLIT_CHECK).
    _reset_forward_state()
    monkeypatch.setattr(module, "DECODE_CHUNK", 2)
    module._pending_decode_aux = aux_s
    q_multi = torch.zeros(4, 2, 512, dtype=torch.bfloat16)
    out_multi = torch.empty_like(q_multi)
    iq_multi = (
        torch.zeros(4, 4, 64, dtype=torch.uint8),
        torch.zeros(4, 4, 4, dtype=torch.uint8),
        torch.ones(4, 4, dtype=torch.bfloat16),
        None,
        None,
    )
    module.forward_mqa(
        q_multi,
        None,
        torch.arange(4, dtype=torch.int64),
        out_multi,
        index_query=iq_multi,
    )
    assert events.count(("index_chunk", "main")) == 2
    assert [e for e in events if e[:2] == ("rope", "q")] == [("rope", "q", "aux")]
    assert events.count(("decode_metadata", "aux")) == 1
    assert events.count(("attend", "main")) == 1

    # Headless rank dealt no index rows skips RoPE, decode metadata, and attend,
    # while still completing the rank-split gather.
    _reset_forward_state()
    monkeypatch.setattr(module, "DECODE_CHUNK", 64)
    monkeypatch.setattr(
        cls, "_decode_index_split", lambda self, *a: _FakeSplit(4, 0)
    )
    module.n_local_heads = 0
    module._forward(
        torch.arange(4, dtype=torch.int64),
        torch.zeros(4, 32, dtype=torch.bfloat16),
    )
    assert [e for e in events if e[:2] == ("rope", "q")] == []
    assert events.count(("decode_metadata", "aux")) == 0
    assert events.count(("index_chunk", "main")) == 0
    assert events.count(("gather", "main")) == 1
    assert events.count(("attend", "main")) == 0


@pytest.mark.parametrize("is_decode", [False, True])
@pytest.mark.parametrize("n_real", [4, 2, 0])
@pytest.mark.parametrize("split_check", [False, True])
def test_sp_prefill_with_replicated_fused_wqa_wkv_gathers_mxfp8_and_swa_records(
    monkeypatch, n_real, split_check, is_decode
):
    """When ``fused_wqa_wkv`` is replicated across TP, SP prefill without a compressor
    runs ``sp_attention_front`` on ``qr_kv[:real_rows]``, gathers only ``local_q_cast``
    and 528-byte SWA cache records via ``gather_mxfp8`` (1,848 B/row), scatters the
    records via ``write_swa_records``, and keeps ``indexer.weights_proj`` rank-local
    unless ``_INDEX_SPLIT_CHECK`` is active. A decode step of an SP forward (the
    warm-up's eager tail shapes) scores every row, so it gathers the head weights of
    every row: the index queries and their weights always have one row count."""
    from spark_ds41.model import attention, kernels, sp_prefill
    from spark_ds41.tilelang import cache_writer, front
    from spark_ds41.tilelang.linear import MXFP8Rows, provided_mxfp8

    monkeypatch.setattr(attention, "_INDEX_SPLIT_CHECK", split_check)
    module = _tilelang_layer(layer_id=5)
    module._ready = True
    module.q_lora_rank = 1280
    module.n_local_heads = 2
    module._l2pf_wo = None
    module._l2pf_comp = None
    swa_cache = torch.zeros((4, 64 * 528), dtype=torch.uint8)
    module.swa_cache_layer = SimpleNamespace(
        prefix="swa", kv_cache=swa_cache, block_size=64
    )
    module.q_norm = SimpleNamespace(
        weight=torch.ones(1280, dtype=torch.bfloat16), variance_epsilon=1e-6
    )
    module.kv_norm = SimpleNamespace(
        weight=torch.ones(512, dtype=torch.bfloat16), variance_epsilon=1e-6
    )
    module.rotary_emb = SimpleNamespace(
        cos_sin_cache=torch.ones((32, 64), dtype=torch.float32)
    )

    local_x = torch.ones((4, 32), dtype=torch.bfloat16)
    local_weights = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    gathered_weights = torch.arange(40, dtype=torch.bfloat16).reshape(10, 4)
    gathered_q = MXFP8Rows(
        rows=torch.empty((10, 1280), dtype=torch.bfloat16),
        values=torch.full((64, 1280), 7, dtype=torch.float8_e4m3fn),
        scales=torch.full((64, 40), 9, dtype=torch.uint8),
    )
    gathered_records = torch.full((10, 528), 11, dtype=torch.uint8)
    events = []

    class _FakeSPRows:
        num_tokens = 10
        local_rows = 4
        start = 4
        real_rows = n_real

        def gather(self, x):
            events.append(("gather", tuple(x.shape), x.dtype))
            return gathered_weights

        def gather_mxfp8(self, x_q, *extra):
            assert len(extra) == 1
            rec = extra[0]
            events.append(
                (
                    "gather_mxfp8",
                    tuple(x_q.rows.shape),
                    tuple(rec.shape),
                    rec.dtype,
                )
            )
            return (gathered_q, gathered_records)

    def rep_wqa_wkv(h):
        events.append(("fused_wqa_wkv", tuple(h.shape)))
        return torch.ones((4, 1280 + 512), dtype=torch.bfloat16), None

    rep_wqa_wkv.tp_size = 4
    rep_wqa_wkv.replicated_sp_prefill = True
    module.fused_wqa_wkv = rep_wqa_wkv

    def fake_sp_front(
        qa_kv, q_w, kv_w, eps, pos, cos_sin, q_values, q_scales, records
    ):
        events.append(
            (
                "sp_attention_front",
                tuple(qa_kv.shape),
                 pos.tolist(),
                tuple(q_values.shape),
                tuple(q_scales.shape),
                tuple(records.shape),
            )
        )

    def fake_write_swa_records(records, cache, slots, *, page_size):
        events.append(
            (
                "write_swa_records",
                records is gathered_records,
                cache is swa_cache,
                slots.tolist(),
                page_size,
            )
        )

    monkeypatch.setattr(front, "sp_attention_front", fake_sp_front)
    monkeypatch.setattr(cache_writer, "write_swa_records", fake_write_swa_records)
    monkeypatch.setattr(
        kernels,
        "cast_mxfp8",
        lambda rows: (_ for _ in ()).throw(
            AssertionError("cast_mxfp8 should not run on gathered qr")
        ),
    )
    module._cache_context_kv = lambda kv, pos: (_ for _ in ()).throw(
        AssertionError("_cache_context_kv should not run when _sp_front wrote SWA records")
    )
    module.wq_b = lambda qr: (
        events.append(("wq_b", qr is gathered_q.rows, provided_mxfp8(qr) is gathered_q)),
        torch.ones((qr.shape[0], 2 * 512), dtype=torch.bfloat16),
    )[1]
    module._rope = lambda x, pos, role: x
    module.indexer = SimpleNamespace(
        heads=4,
        wq_b=lambda qr: torch.ones((qr.shape[0], 4 * 128), dtype=torch.bfloat16),
        weights_proj=lambda h: (
            events.append(("weights_proj", tuple(h.shape))),
            local_weights,
        )[1],
    )
    module._quantize_index_query = lambda mode, iq, data, scale, positions=None: None
    seen_index_query = []

    def check_forward_mqa(q, kv, pos, output, *, index_query=None, defer_wo_prefetch=False):
        assert kv is None
        seen_index_query.append(index_query)
        if isinstance(output, tuple):
            output[0].zero_()
            output[1].zero_()
        else:
            output.zero_()

    module.forward_mqa = check_forward_mqa
    module._o_proj = lambda output, sp_rows=None: torch.zeros(
        (4, 32), dtype=torch.bfloat16
    )
    slots = torch.arange(100, 110, dtype=torch.int64)
    metadata = {"swa": SimpleNamespace(is_decode=is_decode, slot_mapping=slots)}
    monkeypatch.setattr(
        attention,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata=metadata),
    )
    monkeypatch.setattr(sp_prefill, "current", lambda: _FakeSPRows())
    positions = torch.arange(20, 30, dtype=torch.int64)
    out = module._forward(positions, local_x)
    assert out.shape == (4, 32)

    expected_events = [
        ("fused_wqa_wkv", (4, 32)),
        ("weights_proj", (4, 32)),
    ]
    if split_check or is_decode:
        expected_events.append(("gather", (4, 4), torch.bfloat16))
    if n_real > 0:
        expected_events.append(
            (
                "sp_attention_front",
                (n_real, 1792),
                list(range(24, 24 + n_real)),
                (n_real, 1280),
                (n_real, 40),
                (n_real, 528),
            )
        )
    expected_events.extend(
        [
            ("gather_mxfp8", (4, 1280), (4, 528), torch.uint8),
            ("write_swa_records", True, True, list(range(100, 110)), 64),
            ("wq_b", True, True),
        ]
    )
    assert events == expected_events
    assert len(seen_index_query) == 1
    iq_data, iq_scale, weights, split, ref = seen_index_query[0]
    assert weights.shape[0] == iq_data.shape[0] == iq_scale.shape[0]
    if is_decode:
        assert split is None and ref is None
        assert iq_data.shape == (10, 4, 64)
        assert iq_scale.shape == (10, 4, 4)
        assert torch.equal(weights, gathered_weights)
        return
    assert iq_data.shape == (n_real, 4, 64)
    assert iq_scale.shape == (n_real, 4, 4)
    if split_check:
        assert torch.equal(weights, gathered_weights[4 : 4 + n_real])
        assert ref is not None and torch.equal(ref[2], gathered_weights)
    else:
        assert torch.equal(weights, local_weights[:n_real])
        assert ref is None


@pytest.mark.parametrize("n_local_heads", [16, 0])
def test_sp_front_without_swa_keeps_uniform_collective_on_zero_head_ranks(
    monkeypatch, n_local_heads
):
    """When ``swa`` is None (dummy memory profiling), ``_sp_front`` must issue
    the same ``gather_mxfp8`` collective on every TP rank, including trailing
    ranks whose padded ``n_local_heads`` trimmed to 0."""
    from spark_ds41.model import attention, kernels, sp_prefill
    from spark_ds41.tilelang.linear import MXFP8Rows

    module = _tilelang_layer(layer_id=0)
    module._ready = True
    module.q_lora_rank = 1280
    module.n_groups = 10
    module.n_local_heads = n_local_heads
    module.indexer = None
    module._l2pf_wo = None
    module._l2pf_comp = None
    module.swa_cache_layer = SimpleNamespace(prefix="swa", kv_cache=None, block_size=64)
    module.q_norm = lambda x: x.contiguous()
    module.kv_norm = lambda x: x.contiguous()
    module.q_norm.weight = torch.ones(1280, dtype=torch.bfloat16)
    module.q_norm.variance_epsilon = 1e-6
    module.kv_norm.weight = torch.ones(512, dtype=torch.bfloat16)
    module.kv_norm.variance_epsilon = 1e-6

    local_x = torch.ones((4, 32), dtype=torch.bfloat16)
    gathered_q = MXFP8Rows(
        rows=torch.empty((20, 1280), dtype=torch.bfloat16),
        values=torch.ones((64, 1280), dtype=torch.float8_e4m3fn),
        scales=torch.ones((64, 40), dtype=torch.uint8),
    )
    gathered_kv = torch.ones((20, 512), dtype=torch.bfloat16)
    events = []

    class _FakeSPRows:
        num_tokens = 20
        local_rows = 4
        start = 16 if n_local_heads == 0 else 0
        real_rows = 4

        def gather_mxfp8(self, x_q, *extra):
            events.append(("gather_mxfp8", tuple(x_q.rows.shape), len(extra)))
            return (gathered_q, gathered_kv)

        def gather_many(self, *tensors):
            raise AssertionError(
                "zero-head rank diverged onto gather_many while peer ranks called gather_mxfp8"
            )

    def rep_wqa_wkv(h):
        return torch.ones((h.shape[0], 1280 + 512), dtype=torch.bfloat16), None

    rep_wqa_wkv.tp_size = 5
    rep_wqa_wkv.replicated_sp_prefill = True
    module.fused_wqa_wkv = rep_wqa_wkv
    monkeypatch.setattr(
        kernels,
        "cast_mxfp8",
        lambda rows: (
            events.append(("cast_mxfp8", tuple(rows.shape))),
            MXFP8Rows(
                rows,
                torch.ones((64, rows.shape[1]), dtype=torch.float8_e4m3fn),
                torch.ones((64, 40), dtype=torch.uint8),
            ),
        )[1],
    )
    module.wq_b = lambda qr: torch.ones(
        (qr.shape[0], n_local_heads * 512), dtype=torch.bfloat16
    )
    module._rope = lambda x, pos, role: x
    module._o_proj = lambda output, sp_rows=None: (
        events.append(("o_proj", tuple(output.shape))),
        torch.zeros((4, 32), dtype=torch.bfloat16),
    )[1]
    monkeypatch.setattr(
        attention,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata=None),
    )
    monkeypatch.setattr(sp_prefill, "current", lambda: _FakeSPRows())

    out = module._forward(torch.arange(20), local_x)
    assert out.shape == (4, 32)
    assert events == [
        ("cast_mxfp8", (4, 1280)),
        ("gather_mxfp8", (4, 1280), 1),
        ("o_proj", (20, n_local_heads, 512)),
    ]


@pytest.mark.parametrize(
    "tp,original,rank_heads,offload,uneven,expected",
    [
        (4, 64, 16, False, False, 64),
        (8, 64, 8, False, False, 64),
        (2, 64, 32, False, False, 64),  # each stage of pp2-tp2-*
        (2, 64, 32, True, True, 0),  # expert offload
        (3, 64, 24, False, False, 0),  # uneven, not asked for
        (3, 64, 24, False, True, 64),
        (5, 64, 16, False, True, 0),  # a rank without heads
        (6, 64, 16, False, True, 0),
        (7, 64, 16, False, True, 0),
    ],
)
def test_sp_full_heads_count_by_node_count(
    monkeypatch, tp, original, rank_heads, offload, uneven, expected
):
    """The count leaves out padded heads and every rank reaches the same answer."""
    from spark_ds41 import cluster_features
    from spark_ds41.model import attention

    monkeypatch.setattr(attention, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setattr(
        cluster_features,
        "get_expert_offload_config",
        lambda *_: SimpleNamespace(enabled=offload),
    )
    groups = -(-8 // tp) * tp
    hf = SimpleNamespace(
        num_attention_heads=8 * groups,
        o_groups=groups,
        num_hidden_layers=40,
        moe_intermediate_size=2304,
    )
    if groups != 8:
        hf.original_num_attention_heads, hf.original_o_groups = original, 8
    for rank in range(tp):
        monkeypatch.setattr(attention, "get_tensor_model_parallel_rank", lambda r=rank: r)
        module = _tilelang_layer(layer_id=2)
        module.config.model_config = SimpleNamespace(hf_config=hf)
        module.candidate_source_layer = 20
        module.is_draft = module.is_ced_decoder = False
        module.n_heads, module.n_groups = hf.num_attention_heads, groups
        module._uneven_full_heads = uneven
        module._attn_shard_rank = rank
        module.fused_wqa_wkv = SimpleNamespace(tp_size=tp, replicated_sp_prefill=True)
        module.wq_b = SimpleNamespace(
            weight=torch.zeros((8, 8), dtype=torch.uint8).view(torch.float8_e4m3fn)
        )
        module.n_local_groups = groups // tp
        held = module._sp_wo_rank_groups()
        module.n_local_heads = 8 * held[rank] if held else rank_heads
        assert module._sp_full_heads_count() == expected, rank


@pytest.mark.parametrize("rows", [(24, 24, 16), (4, 4), (3, 3, 1)])
def test_gather_rank_rows_stacks_unequal_parts(monkeypatch, rows):
    """Equal parts on the wire, only each rank's own rows in the result."""
    from spark_ds41.tilelang import wo as tl_wo

    parts = [
        torch.arange(n * 5, dtype=torch.float32).view(n, 5) + 1000 * (r + 1)
        for r, n in enumerate(rows)
    ]
    sent = []

    def all_gather(x, dim=0):
        assert dim == 0
        sent.append(tuple(x.shape))
        widest = x.shape[0]
        return torch.cat(
            [torch.cat([p, p.new_full((widest - len(p), 5), -1.0)]) for p in parts]
        )

    monkeypatch.setattr(tl_wo, "tensor_model_parallel_all_gather", all_gather)
    for part in parts:
        assert torch.equal(tl_wo.gather_rank_rows(part, rows), torch.cat(parts))
    assert set(sent) == {(max(rows), 5)}


@pytest.mark.parametrize("world_size", [2, 3, 4, 8])
def test_sp_full_heads_wo_matches_native_tilelang_project_sp_on_sm12x(
    monkeypatch, world_size
):
    """Single-pass ``project_sp_full_heads`` (full WO-A + ``round_shards=True``
    WO-B) must be bit-for-bit identical to rank-sharded WO-A/WO-B summed in rank
    order across all TP ranks, including trailing pad rows and ``real == 0``."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("DeepSeek-V4.1 TileLang WO kernels require SM12x")
    pytest.importorskip("tilelang")
    from torch import nn

    from spark_ds41.model import sp_prefill
    from spark_ds41.tilelang import collectives
    from spark_ds41.tilelang import wo as tl_wo

    # Three ranks hold 3, 3 and 2 of the 8 groups; the others split them evenly.
    groups_by_rank = (3, 3, 2) if world_size == 3 else (8 // world_size,) * world_size
    first_head = [8 * sum(groups_by_rank[:rank]) for rank in range(world_size + 1)]
    rank_width = 1024
    head_dim = 512
    hidden = 5120
    gen = torch.Generator(device="cuda").manual_seed(4317)

    projections = []
    for _rank, groups in enumerate(groups_by_rank):
        cols = groups * rank_width
        wo_a = nn.Module()
        wo_a.weight = nn.Parameter(
            torch.randint(
                0,
                120,
                (cols, 8 * head_dim),
                generator=gen,
                device="cuda",
                dtype=torch.uint8,
            ).view(torch.float8_e4m3fn),
            requires_grad=False,
        )
        wo_a.weight_scale_inv = nn.Parameter(
            torch.randint(
                118,
                124,
                (cols // 32, 8 * head_dim // 32),
                generator=gen,
                device="cuda",
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        wo_b = nn.Module()
        wo_b.weight = nn.Parameter(
            torch.randint(
                0,
                120,
                (hidden, cols),
                generator=gen,
                device="cuda",
                dtype=torch.uint8,
            ).view(torch.float8_e4m3fn),
            requires_grad=False,
        )
        wo_b.weight_scale_inv = nn.Parameter(
            torch.randint(
                118,
                124,
                (hidden // 32, cols // 32),
                generator=gen,
                device="cuda",
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        proj = tl_wo.TileLangWOProjection(wo_a, wo_b, groups=groups)
        proj.enable_sp(groups_by_rank, full_heads=True)
        assert proj.sp_full_heads
        proj.a.kernels = {
            b: c[0](*c[1], **c[2]) for b, c in proj.a._kernels()["kernels"].items()
        }
        r_call = proj.a._kernels()["reduce"]
        proj.a.reduce = r_call[0](*r_call[1], **r_call[2])
        p_calls = {
            c: call[0](*call[1], **call[2])
            for c, call in proj._sp_prefill_calls().items()
        }
        from spark_ds41.tilelang.gemm import TILE_CONTIGUOUS_FP8, pack_weight_tiles

        if (hidden, cols) in TILE_CONTIGUOUS_FP8 and not getattr(
            proj.b, "tilelang_weight_packed", False
        ):
            proj.b.tilelang_weight = pack_weight_tiles(proj.b.weight)
        proj.b.tilelang_prefill = p_calls[cols]
        proj.b.tilelang_decode_rows = 0
        projections.append(proj)

    full_calls = projections[0]._sp_full_head_calls()
    assert full_calls is not None
    full_a_kernel = full_calls[0][0](*full_calls[0][1], **full_calls[0][2])
    full_a_small_kernel = full_calls[1][0](*full_calls[1][1], **full_calls[1][2])
    full_b_kernel = full_calls[2][0](*full_calls[2][1], **full_calls[2][2])
    from spark_ds41.tilelang.gemm import TILE_WEIGHT_N, unpack_weight_tiles

    full_a_w = torch.cat(
        [
            unpack_weight_tiles(p.a.tilelang_weight, *p.a.weight.shape)
            if getattr(p.a, "tilelang_weight_packed", False)
            else p.a.weight
            for p in projections
        ],
        dim=0,
    ).contiguous()
    full_a_sf = torch.cat(
        [p.a.tilelang_weight_sf for p in projections], dim=0
    ).contiguous()
    full_b_w_raw = torch.cat(
        [
            unpack_weight_tiles(p.b.tilelang_weight, *p.b.weight.shape)
            if getattr(p.b, "tilelang_weight_packed", False)
            else p.b.weight
            for p in projections
        ],
        dim=1,
    ).contiguous()
    full_b_w = (
        pack_weight_tiles(full_b_w_raw) if hidden % TILE_WEIGHT_N == 0 else full_b_w_raw
    )
    full_b_sf = torch.cat(
        [p.b.tilelang_weight_sf for p in projections], dim=1
    ).contiguous()
    for proj in projections:
        proj.sp_full_a_weight = full_a_w
        proj.sp_full_a_sf = full_a_sf
        proj.sp_full_a_kernel = full_a_kernel
        proj.sp_full_a_kernel_small = full_a_small_kernel
        proj.sp_full_b_weight = full_b_w
        proj.sp_full_b_sf = full_b_sf
        proj.sp_full_b_kernel = full_b_kernel

    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    monkeypatch.setattr(tl_wo, "current_preallocated_workspace", lambda: ws)

    # The last two are shares of 192 and 193 rows, the ends of the 64- and 128-row tiles.
    for tokens in (2, 205, 206, 207, 2048, 192 * world_size, 193 * world_size):
        padded = sp_prefill.SPRows(tokens, world_size, 0).padded_rows
        local = padded // world_size
        o_full = (
            torch.randn((tokens, 64, head_dim), generator=gen, device="cuda") * 0.25
        ).bfloat16()
        if tokens >= 4:
            o_full[0, 0, 0] = -0.0
            o_full[1, 16, 1] = float("nan")
            o_full[2, 32, 2] = float("inf")
            o_full[3, 48, 3] = -float("inf")

        ref_blocks = []
        for rank, proj in enumerate(projections):
            o_shard = o_full[:, first_head[rank] : first_head[rank + 1]].contiguous()
            full_out = torch.zeros((padded, hidden), dtype=torch.bfloat16, device="cuda")
            proj(o_shard, full_out[:tokens])
            ref_blocks.append(full_out.view(world_size, local, hidden))

        for rank, proj in enumerate(projections):
            sp = sp_prefill.SPRows(tokens, world_size, rank, unreduced=True)
            o_local = o_full[sp.start : sp.start + sp.real_rows].contiguous()
            actual = proj.project_sp_full_heads(o_local, sp)
            expected_parts = torch.stack(
                [ref_blocks[peer][rank] for peer in range(world_size)], dim=0
            )
            expected_sum = collectives.RankOrderParts(expected_parts).sum()
            assert actual.shape == (local, hidden)
            assert torch.equal(
                actual.view(torch.int16), expected_sum.view(torch.int16)
            ), (tokens, rank)


@pytest.mark.parametrize(
    ("tokens", "rank", "expect_real"),
    [(10, 1, 3), (2, 3, 0)],
)
def test_sp_full_heads_forward_gathers_only_swa_records_and_handles_edge_cases(
    monkeypatch, tokens, rank, expect_real
):
    """Complete-query SP prefill gathers only 528 B/row SWA records (no q_cast
    or top-k gather), writes local top-k directly, offsets metadata, and handles
    trailing ``real == 0`` ranks without launching local Q/attention/WO kernels."""
    from spark_ds41.model import attention, sp_prefill
    from spark_ds41.tilelang import cache_writer, front

    monkeypatch.setattr(attention, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(attention, "get_tensor_model_parallel_rank", lambda: rank)

    module = _tilelang_layer(layer_id=2)
    module._ready = True
    module.q_lora_rank = 1280
    module.head_dim = 512
    module.hidden_size = 64
    module.n_heads = 64
    module.n_local_heads = 16
    module.n_groups = 8
    module.n_local_groups = 2
    module.is_draft = False
    module.is_ced_decoder = False
    module.candidate_source_layer = 20
    module.index_source_layer_id = 2
    module.kv_source_layer_id = 2
    module.compress_ratio = 2
    module._main_page = 64
    module._index_page = 64
    module._index_width = 4
    module._short_index_shape = None
    module.INDEX_CHUNK = 16
    module.DECODE_CHUNK = 16
    module._decode_capacity = 16
    module.capacity = 32
    module.swa_width = 8
    module._attention_workspace_specs = {
        "extend": (
            ((32, 8), torch.int32),
            ((32,), torch.int32),
            ((32,), torch.int32),
            ((32, 4), torch.int32),
        )
    }
    module._index_pages = torch.zeros((16, 4), dtype=torch.int32)
    module.topk_indices_buffer = torch.full((32, 512), -2, dtype=torch.int32)
    module._context = {"layers.2.attn": module}
    module.prefix = "layers.2.attn"
    module.compressor = None
    module._l2pf_wo = None
    module._l2pf_comp = None
    module._l2pf_ffn = None
    module.rotary_emb = SimpleNamespace(cos_sin_cache=torch.zeros((32, 64)))
    module.q_norm = SimpleNamespace(
        weight=torch.ones(1280, dtype=torch.bfloat16), variance_epsilon=1e-6
    )
    module.kv_norm = SimpleNamespace(
        weight=torch.ones(512, dtype=torch.bfloat16), variance_epsilon=1e-6
    )
    module.swa_cache_layer = SimpleNamespace(
        prefix="swa",
        kv_cache=torch.zeros((4, 64 * 528), dtype=torch.uint8),
        block_size=64,
    )
    module.kv_cache = torch.zeros((4, 64 * 288), dtype=torch.uint8)
    module.wq_b = SimpleNamespace(
        weight=torch.zeros((16 * 512, 1280), dtype=torch.uint8).view(
            torch.float8_e4m3fn
        )
    )
    module._sp_wq_b_weight = torch.zeros((64 * 512, 1280), dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    module._sp_wq_b_sf = torch.zeros((64 * 512 // 32, 10), dtype=torch.uint32)
    module._sp_attn_sink = torch.zeros((64,), dtype=torch.float32)

    events = []
    module._sp_wq_b_gemm = lambda xq, w, sfa, sfb, out: (
        events.append(("sp_wq_b", tuple(out.shape))),
        out.fill_(1.0),
    )

    def rep_wqa_wkv(h):
        return torch.ones((h.shape[0], 1280 + 512), dtype=torch.bfloat16), None

    rep_wqa_wkv.tp_size = 4
    rep_wqa_wkv.replicated_sp_prefill = True
    module.fused_wqa_wkv = rep_wqa_wkv
    module.indexer = SimpleNamespace(
        heads=8,
        k_cache=SimpleNamespace(prefix="idx"),
        weights_proj=lambda h: torch.ones((h.shape[0], 8), dtype=torch.float32),
    )

    class _FakeWO:
        def can_project_sp_full_heads(self, sp_rows):
            return True

        def project_sp_full_heads(self, o_local, sp_rows, *, then=None):
            o_shape = tuple(o_local[0].shape) if isinstance(o_local, tuple) else tuple(o_local.shape)
            events.append(("project_sp_full_heads", o_shape))
            if then is not None:
                then()
            return torch.zeros((sp_rows.local_rows, 64), dtype=torch.bfloat16)

    module._wo_projection_weights = _FakeWO()
    assert module._sp_full_heads_count() == 64

    # Eight groups that three ranks cannot hold between them disable it.
    monkeypatch.setattr(attention, "get_tensor_model_parallel_world_size", lambda: 3)
    assert module._sp_full_heads_count() == 0
    monkeypatch.setattr(attention, "get_tensor_model_parallel_world_size", lambda: 4)

    swa_meta = SimpleNamespace(
        is_decode=False,
        num_decode_tokens=0,
        slot_mapping=torch.arange(tokens, dtype=torch.int64),
        positions=torch.arange(tokens, dtype=torch.int64),
        req_id_per_token=torch.zeros(tokens, dtype=torch.int32),
        block_table=torch.ones((1, 4), dtype=torch.int32),
        cache_lengths=torch.full((tokens,), tokens, dtype=torch.int32),
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        request_positions=torch.zeros(1, dtype=torch.int64),
    )
    # Mixed step and decode step must fall back to sharded-head SP.
    sp = sp_prefill.SPRows(tokens, 4, rank, unreduced=True)
    assert sp.real_rows == expect_real
    assert module._can_use_sp_full_heads(sp, swa_meta)
    assert not module._can_use_sp_full_heads(
        sp, SimpleNamespace(**{**swa_meta.__dict__, "is_decode": True})
    )
    assert not module._can_use_sp_full_heads(
        sp, SimpleNamespace(**{**swa_meta.__dict__, "num_decode_tokens": 1})
    )

    idx_meta = SimpleNamespace(
        req_id_per_token=torch.zeros(tokens, dtype=torch.int32),
        block_table=torch.ones((1, 4), dtype=torch.int32),
        cache_lengths=torch.full((tokens,), tokens, dtype=torch.int32),
        max_seq_len=tokens,
    )
    fwd_ctx = SimpleNamespace(
        attn_metadata={
            "swa": swa_meta,
            "layers.2.attn": swa_meta,
            "idx": idx_meta,
        }
    )
    monkeypatch.setattr(attention, "get_forward_context", lambda: fwd_ctx)
    monkeypatch.setattr(
        attention,
        "current_workspace_manager",
        lambda: SimpleNamespace(get_simultaneous=lambda *specs: ()),
    )
    monkeypatch.setattr(attention, "retain_cuda_graph_capture_resource", lambda *_: None)
    monkeypatch.setattr(
        front,
        "sp_attention_front",
        lambda qr_kv, *args: events.append(("sp_front", qr_kv.shape[0])),
    )
    monkeypatch.setattr(
        cache_writer,
        "write_swa_records",
        lambda recs, *args, **kw: events.append(("write_swa", tuple(recs.shape))),
    )
    monkeypatch.setattr(
        module,
        "_index_query",
        lambda qr, pos, h, w, lo, hi, s, qc=None: (
            events.append(("index_query", hi - lo)),
            (
                torch.zeros((hi - lo, 8, 64), dtype=torch.uint8),
                torch.zeros((hi - lo, 8, 4), dtype=torch.uint8),
                torch.ones((hi - lo, 8), dtype=torch.float32),
            ),
        )[1],
    )
    monkeypatch.setattr(
        module,
        "_index_chunk",
        lambda mode, count, *, output_indices, **kw: (
            events.append(("index_chunk", count)),
            output_indices.fill_(7),
        ),
    )
    monkeypatch.setattr(
        "spark_ds41.tilelang.metadata.pages",
        lambda *args, **kw: None,
    )
    monkeypatch.setattr(
        module,
        "_rope",
        lambda x, pos, role: (events.append(("rope", tuple(x.shape))), x)[1],
    )
    monkeypatch.setattr(
        module,
        "_check_attention_rows",
        lambda mode, rows, *, sp_full_heads=False: events.append(
            ("check_rows", rows, sp_full_heads)
        ),
    )
    monkeypatch.setattr(
        module,
        "_attention_scratch_specs",
        lambda mode, rows, *, sp_full_heads=False: (),
    )
    monkeypatch.setattr(
        module,
        "_write_decode_metadata",
        lambda bufs, swa, main, rows, *, offset=0, is_padding=None: events.append(
            ("meta", offset, rows)
        ),
    )
    monkeypatch.setattr(
        module,
        "_attend",
        lambda mode, q, out, *, scratch, positions, sp_full_heads=False, **kw: events.append(
            ("attend", tuple(q.shape), sp_full_heads, tuple(kw["indexed_indices"].shape))
        ),
    )
    monkeypatch.setattr(
        sp_prefill.SPRows,
        "gather_many",
        lambda self, *tensors: (
            events.append(("gather_many", [tuple(t.shape) for t in tensors])),
            tuple(
                torch.zeros((self.num_tokens, *t.shape[1:]), dtype=t.dtype)
                for t in tensors
            ),
        )[1],
    )
    monkeypatch.setattr(
        sp_prefill.SPRows,
        "gather_mxfp8",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("sp_full_heads must not gather q_cast")
        ),
    )
    monkeypatch.setattr(
        sp_prefill.SPRows,
        "gather",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("sp_full_heads must not gather top-k")
        ),
    )
    monkeypatch.setattr(sp_prefill, "current", lambda: sp)
    # The next layer's early Engram fetch, on the side stream.
    main = SimpleNamespace(wait_stream=lambda other: events.append(("wait", other)))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: main)
    monkeypatch.setattr(sp_prefill, "_side_stream", lambda device: "side")
    sp_prefill.set_engram_prefetch(
        lambda main_stream, side: events.append(("early fetch", side))
    )

    out = module._forward(
        torch.arange(tokens, dtype=torch.int64),
        torch.ones((sp.local_rows, 64), dtype=torch.bfloat16),
    )
    assert out.shape == (sp.local_rows, 64)
    # It shares the exchange arena with the MoE output that follows: the layer
    # must not go on before it has finished, on a rank without rows either.
    names = [event[0] for event in events]
    assert names.index("early fetch") < names.index("project_sp_full_heads")
    assert events[-1] == ("wait", "side")
    if expect_real > 0:
        assert ("gather_many", [(sp.local_rows, 528)]) in events
        assert ("sp_wq_b", (expect_real, 64 * 512)) in events
        if getattr(module, "_sp_mla_fuses_q_rope", False):
            assert not any(ev[0] == "rope" for ev in events)
        else:
            assert ("rope", (expect_real, 64, 512)) in events
        assert ("meta", sp.start, expect_real) in events
        assert ("attend", (expect_real, 64, 512), True, (expect_real, 512)) in events
        assert ("project_sp_full_heads", (expect_real, 64, 512)) in events
        assert torch.all(
            module.topk_indices_buffer[sp.start : sp.start + expect_real] == 7
        )
        assert torch.all(module.topk_indices_buffer[: sp.start] == -2)
    else:
        assert ("gather_many", [(sp.local_rows, 528)]) in events
        assert ("write_swa", (tokens, 528)) in events
        assert not any(e[0] in ("sp_front", "sp_wq_b", "rope", "meta", "attend") for e in events)
        assert ("project_sp_full_heads", (0, 64, 512)) in events
