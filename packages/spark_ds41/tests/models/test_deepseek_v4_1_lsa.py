# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit and GPU tests for opt-in VLLM_DS41_LSA FP8 group32 dominance block8 shortlist indexing."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def _tilelang_dir() -> Path:
    import spark_ds41.tilelang.attention as tl_attn

    return Path(tl_attn.__file__).resolve().parent


def _has_pdl_chain(tree: ast.AST, fn_name: str) -> bool:
    fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name
    )
    for call in ast.walk(fn):
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "pdl"
            and call.func.attr == "chain"
        ):
            return True
    return False


def test_lsa_module_cleanliness_and_pdl_invariants():
    tl_dir = _tilelang_dir()
    assert not (tl_dir / "direct_shortlist.py").exists()
    assert not (tl_dir / "compact_shortlist.py").exists()

    si_text = (tl_dir / "shortlist_indexer.py").read_text()
    si_tree = ast.parse(si_text)
    si_defs = {
        n.name
        for n in si_tree.body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef))
    }
    assert si_defs == {"decode", "remap_blocks"}
    for removed in (
        "ShortlistPlan",
        "centroid_scores",
        "shortlist_flags",
        "shortlist_prefix",
        "shortlist_scatter",
    ):
        assert removed not in si_text

    ps_text = (tl_dir / "paged_shortlist.py").read_text()
    ps_tree = ast.parse(ps_text)
    ps_defs = {
        n.name
        for n in ps_tree.body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef))
    }
    assert ps_defs == {"PageShortlistPlan"}
    for removed in ("summarize_pages", "page_scores", "page_flags"):
        assert removed not in ps_text

    bs_text = (tl_dir / "block_shortlist.py").read_text()
    qr_text = (tl_dir / "query_reuse.py").read_text()
    cm_text = (tl_dir / "coarse_merge.py").read_text()
    rw_text = (tl_dir / "raw_wide_coarse.py").read_text()
    wt_text = (tl_dir / "wide_topk_merge.py").read_text()

    assert "summarize_blocks_reference" not in bs_text
    for forbidden in (
        "_e2m1_code",
        "_mxfp4_byte",
        "quantize_mxfp4",
        "CompactShortlistPlan",
        "summarize_compact",
    ):
        assert forbidden not in bs_text
        assert forbidden not in qr_text

    gemm_text = (tl_dir / "gemm.py").read_text()
    idx_text = (tl_dir / "indexer.py").read_text()
    assert "cvt.rn.satfinite.e2m1x2.f32" in gemm_text
    assert "_e2m1_code" not in gemm_text
    assert "_e2m1_code" not in idx_text

    bs_tree = ast.parse(bs_text)
    qr_tree = ast.parse(qr_text)
    cm_tree = ast.parse(cm_text)
    rw_tree = ast.parse(rw_text)
    wt_tree = ast.parse(wt_text)

    assert _has_pdl_chain(bs_tree, "summarize_blocks")
    assert _has_pdl_chain(bs_tree, "block_scores")
    assert _has_pdl_chain(bs_tree, "block_candidates")
    assert _has_pdl_chain(qr_tree, "prepared_scores")
    assert _has_pdl_chain(qr_tree, "prepare_queries")
    assert _has_pdl_chain(si_tree, "remap_blocks")
    assert _has_pdl_chain(cm_tree, "raw_pair")
    assert _has_pdl_chain(rw_tree, "raw_wide_pair")
    assert _has_pdl_chain(wt_tree, "wide_indexer_topk_merge")

    sb_fn = next(
        n
        for n in bs_tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "summarize_blocks"
    )
    threads_vals = [
        kw.value.value
        for call in ast.walk(sb_fn)
        if isinstance(call, ast.Call)
        for kw in call.keywords
        if kw.arg == "threads" and isinstance(kw.value, ast.Constant)
    ]
    assert threads_vals == [512]


@pytest.mark.parametrize("env_val", [None, "0"])
def test_lsa_default_off_kv_cache_spec_and_plans(monkeypatch, env_val):
    from spark_ds41.model.attention import _Cache
    from spark_ds41.tilelang import attention as tl_attn
    from spark_ds41.tilelang.indexer import IndexerV41Plan
    from spark_ds41.tilelang.paged_shortlist import PageShortlistPlan

    if env_val is None:
        monkeypatch.delenv("VLLM_DS41_LSA", raising=False)
    else:
        monkeypatch.setenv("VLLM_DS41_LSA", env_val)
    tl_attn._index_plan.cache_clear()
    tl_attn._source_short_plan.cache_clear()

    assert not tl_attn._lsa_enabled()

    dummy_index_cache = SimpleNamespace(
        block_size=128,
        kind="index",
        ratio=2,
        window=0,
        draft=False,
        prefix="model.layers.2.indexer",
    )
    index_spec = _Cache.get_kv_cache_spec(
        dummy_index_cache, SimpleNamespace(model_config=None)
    )
    assert index_spec.state_content_bytes == 68

    dummy_swa_cache = SimpleNamespace(
        block_size=64,
        kind="swa",
        ratio=1,
        window=512,
        draft=False,
        prefix="model.layers.2.swa",
    )
    swa_spec = _Cache.get_kv_cache_spec(
        dummy_swa_cache,
        SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(num_hidden_layers=61)
            )
        ),
    )
    assert swa_spec.state_content_bytes == 528

    for args in (
        (16384, 128, False, False),
        (524288, 128, False, False),
        (1048576, 256, False, True),
    ):
        assert tl_attn._shortlist_options(args[0], args[2], args[3]) is None
        assert tl_attn._source_short_options(args[0], args[2], args[3]) is None
        assert tl_attn._source_short_plan(*args) is None
        assert tl_attn._index_calls(*args) == IndexerV41Plan.calls(
            args[0], args[1], candidates=args[2], candidate_blocks=args[3]
        )

    monkeypatch.setattr(
        tl_attn,
        "IndexerV41Plan",
        lambda width, page, *, candidates=False, candidate_blocks=False: SimpleNamespace(
            kind="native",
            width=width,
            page=page,
            candidates=candidates,
            candidate_blocks=candidate_blocks,
        ),
    )
    tl_attn._index_plan.cache_clear()
    for args in (
        (16384, 128, False, False),
        (524288, 128, False, False),
        (1048576, 256, False, True),
    ):
        plan = tl_attn._index_plan(*args)
        assert not isinstance(plan, PageShortlistPlan)
        assert plan.kind == "native"


def test_lsa_opt_in_kv_cache_spec_and_plan_registration(monkeypatch):
    from spark_ds41.model.attention import _Cache
    from spark_ds41.tilelang import attention as tl_attn
    from spark_ds41.tilelang.block_shortlist import (
        STATE_BYTES,
        summarize_blocks,
    )
    from spark_ds41.tilelang.indexer import IndexerV41Plan, page_bytes
    from spark_ds41.tilelang.paged_shortlist import PageShortlistPlan
    from spark_ds41.tilelang.query_reuse import QueryReusePlan

    monkeypatch.setenv("VLLM_DS41_LSA", "1")
    tl_attn._index_plan.cache_clear()
    tl_attn._source_short_plan.cache_clear()

    assert tl_attn._lsa_enabled()
    assert STATE_BYTES == 84
    assert issubclass(QueryReusePlan, PageShortlistPlan)

    dummy_index_cache = SimpleNamespace(
        block_size=128,
        kind="index",
        ratio=2,
        window=0,
        draft=False,
        prefix="model.layers.2.indexer",
    )
    index_spec = _Cache.get_kv_cache_spec(
        dummy_index_cache, SimpleNamespace(model_config=None)
    )
    assert index_spec.state_content_bytes == 84

    assert tl_attn._shortlist_options(4096, False, False) is None
    assert tl_attn._shortlist_options(16384, False, False) == {
        "candidate_blocks": False,
        "budget": 64,
        "row_cap": 256,
    }
    assert tl_attn._shortlist_options(524288, True, False) is None
    assert tl_attn._shortlist_options(65536, False, True) is None
    assert tl_attn._shortlist_options(1048576, False, True) == {
        "candidate_blocks": True,
        "budget": 1024,
        "row_cap": 256,
    }
    assert tl_attn._source_short_options(1048576, False, True) == {
        "candidate_blocks": True,
        "budget": 512,
        "row_cap": 256,
    }

    dense_calls = tl_attn._index_calls(524288, 128, False, False)
    expected_dense = [
        *QueryReusePlan.calls(
            524288, 128, candidate_blocks=False, budget=64, row_cap=256
        ),
        *IndexerV41Plan.calls(524288, 128, candidates=False, candidate_blocks=False),
    ]
    assert dense_calls == expected_dense

    source_calls = tl_attn._index_calls(1048576, 256, False, True)
    expected_source = [
        *QueryReusePlan.calls(
            1048576, 256, candidate_blocks=True, budget=1024, row_cap=256
        ),
        *IndexerV41Plan.calls(1048576, 256, candidates=False, candidate_blocks=True),
        *QueryReusePlan.calls(
            1048576, 256, candidate_blocks=True, budget=512, row_cap=256
        ),
    ]
    assert source_calls == expected_source

    # Verify _check_cache_pages and _write_index_keys wiring on DeepseekV41TileLangAttention
    layer = tl_attn.DeepseekV41TileLangAttention.__new__(
        tl_attn.DeepseekV41TileLangAttention
    )
    torch.nn.Module.__init__(layer)
    layer.prefix = "model.layers.2.attn"
    layer.is_ced_decoder = False
    layer._main_page = 64
    layer.swa_cache_layer = SimpleNamespace(
        kv_cache=torch.zeros(4, 64 * 528, dtype=torch.uint8), block_size=64
    )
    layer._owner = lambda: SimpleNamespace(
        kv_cache=torch.zeros(4, 64 * 288, dtype=torch.uint8)
    )
    layer.compressor = SimpleNamespace()
    layer._index_page = 128
    layer.compress_ratio = 2
    layer.rotary_emb = SimpleNamespace(cos_sin_cache=torch.zeros(16, 64))
    layer.indexer = SimpleNamespace(
        k_norm=SimpleNamespace(weight=torch.ones(128), variance_epsilon=1e-6),
        k_cache=SimpleNamespace(
            kv_cache=torch.zeros(4, 128 * 84, dtype=torch.uint8)
        ),
    )
    layer._check_cache_pages()

    monkeypatch.setenv("VLLM_DS41_LSA", "0")
    layer.indexer.k_cache.kv_cache = torch.zeros(
        4, page_bytes(128), dtype=torch.uint8
    )
    layer._check_cache_pages()

    writes = []
    summaries = []
    monkeypatch.setattr(
        tl_attn,
        "norm_rope_write_index_keys",
        lambda *args: writes.append(("norm_rope", len(args))),
    )
    monkeypatch.setattr(
        tl_attn,
        "write_index_keys",
        lambda *args: writes.append(("direct", len(args))),
    )
    layer._page_summary = lambda pool, half, slots: summaries.append(
        (pool.shape, half.dtype, tuple(slots.tolist()))
    )
    slots = torch.tensor([127, 255], dtype=torch.int64)
    positions = torch.tensor([0, 1], dtype=torch.int64)
    layer._write_index_keys(
        torch.zeros(2, 128, dtype=torch.bfloat16), slots, positions=positions
    )
    layer._write_index_keys(
        torch.zeros(2, 128, dtype=torch.bfloat16), slots, positions=None
    )
    assert writes == [("norm_rope", 9), ("direct", 4)]
    assert len(summaries) == 2
    assert all(
        dtype == torch.float8_e4m3fn and s == (127, 255) for _, dtype, s in summaries
    )
    assert summarize_blocks is not None


def test_lsa_opt_in_32k_to_1m_routing_and_metadata_wiring(monkeypatch):
    from spark_ds41.tilelang import attention as tl_attn
    from spark_ds41.tilelang.paged_shortlist import PageShortlistPlan

    class DummyNativePlan:
        def __init__(self, width, page, *, candidates=False, candidate_blocks=False):
            self.kind = "native"
            self.width = width
            self.page = page
            self.candidates = candidates
            self.candidate_blocks = candidate_blocks

        def scratch_specs(self, rows):
            return (((rows, self.width), torch.int32),)

    class DummyShortlistPlan(PageShortlistPlan):
        def __init__(
            self, width, page, *, candidate_blocks=False, budget=None, row_cap=256
        ):
            self.kind = "shortlist"
            self.width = width
            self.page = page
            self.candidate_blocks = candidate_blocks
            self.budget = budget or (512 if candidate_blocks else 64)
            self.block_budget = self.budget * 8
            self.row_cap = row_cap
            self.coarse_kind = (
                "RawWideCoarseTopK"
                if self.block_budget == 8192 and width // 8 > 8192
                else "DirectCoarseTopK"
                if self.block_budget == 4096 and width // 8 > 4096
                else "IndexerTopK"
            )

        def _specs(self, rows):
            return {
                "scratch": (
                    (min(rows, self.row_cap), self.width, self.budget),
                    torch.int32,
                )
            }

    monkeypatch.setenv("VLLM_DS41_LSA", "1")
    monkeypatch.setattr(tl_attn, "IndexerV41Plan", DummyNativePlan)
    monkeypatch.setattr(tl_attn, "BlockMeanShortlistPlan", DummyShortlistPlan)
    monkeypatch.setattr(
        tl_attn,
        "current_workspace_manager",
        lambda: SimpleNamespace(get_simultaneous=lambda *specs: list(specs)),
    )
    monkeypatch.setattr(tl_attn, "retain_cuda_graph_capture_resource", lambda *a: None)
    tl_attn._index_plan.cache_clear()
    tl_attn._source_short_plan.cache_clear()

    def build_layer(layer_id: int, compress_ratio: int, candidate_blocks: bool):
        layer = tl_attn.DeepseekV41TileLangAttention.__new__(
            tl_attn.DeepseekV41TileLangAttention
        )
        torch.nn.Module.__init__(layer)
        layer.layer_id = layer_id
        layer.candidate_source_layer = 20
        layer.compress_ratio = compress_ratio
        layer.is_ced_decoder = False
        layer.is_index_source = candidate_blocks
        layer.n_local_heads = 16
        layer._index_page = 128 if compress_ratio == 2 else 256
        layer._index_width = (
            524288 if compress_ratio == 2 else 1048576
        ) // layer._index_page
        layer._short_index_shape = (256, 128) if compress_ratio == 2 else None
        layer._main_page = 64
        layer._main_width = 16
        layer.swa_width = 16
        layer.capacity = 8192
        layer._decode_capacity = 96
        layer.swa_cache_layer = SimpleNamespace(block_size=64, kv_cache=torch.zeros(4, 64 * 528, dtype=torch.uint8))
        layer._owner = lambda: SimpleNamespace(kv_cache=torch.zeros(4, 64 * 288, dtype=torch.uint8))
        layer.rotary_emb = SimpleNamespace(cos_sin_cache=torch.zeros(16, 64))
        layer._attention_workspace_specs = {"decode": (), "prefill": ()}
        layer.config = SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=4),
            speculative_config=None,
            compilation_config=SimpleNamespace(max_cudagraph_capture_size=24),
        )
        # Layers 2 and 20 are KV sources: they own a compressor and the
        # indexer's wk, wq_b and weights_proj, whose workspaces size the decode
        # overlap scratch the plans reserve.
        layer.compressor = SimpleNamespace()
        layer.indexer = SimpleNamespace(
            heads=32,
            k_cache=SimpleNamespace(
                kv_cache=torch.zeros(4, layer._index_page * 84, dtype=torch.uint8)
            ),
            wk=None,
            wq_b=None,
            weights_proj=None,
        )
        layer._active = torch.tensor(
            [layer._index_width * layer._index_page], dtype=torch.int32
        )
        layer.topk_indices_buffer = torch.zeros(256, 512, dtype=torch.int32)
        monkeypatch.setattr(
            tl_attn,
            "_mla_plan",
            lambda *args: SimpleNamespace(
                max_rows=8192, decode_max_rows=96, scratch_specs=lambda r: ()
            ),
        )
        layer._tilelang_plans = layer._build_tilelang_plans()
        return layer

    dense_layer = build_layer(layer_id=2, compress_ratio=2, candidate_blocks=False)
    source_layer = build_layer(layer_id=20, compress_ratio=1, candidate_blocks=True)

    def dispatch(layer, mode: str, rows: int, score_width: int | None):
        chosen = {}
        plans = layer._tilelang()
        all_plans = [
            *plans.index.values(),
            *plans.native_index.values(),
            *([plans.source_short] if plans.source_short is not None else []),
        ]
        for p in all_plans:
            p.run = lambda *a, _p=p, **kw: chosen.setdefault(
                "plan",
                (
                    _p.kind,
                    _p.width,
                    getattr(_p, "budget", None),
                    getattr(_p, "coarse_kind", None),
                ),
            )
        q = torch.zeros(rows, 32, 64, dtype=torch.uint8)
        s = torch.zeros(rows, 32, dtype=torch.float32)
        w = torch.zeros(rows, 32, dtype=torch.bfloat16)
        pages = torch.zeros(rows, 16, dtype=torch.int32)
        lengths = torch.full((rows,), score_width or 32768, dtype=torch.int32)
        out = torch.zeros(rows, 512, dtype=torch.int32)
        layer._index_chunk(
            mode,
            rows,
            output_indices=out,
            q_mxfp4=q,
            q_scales=s,
            query_weights=w,
            page_table=pages,
            cache_lengths=lengths,
            score_width=score_width,
        )
        return chosen["plan"]

    # Dense layer routing across 4K..1M
    assert dispatch(dense_layer, "prefill_short", 64, 2048) == (
        "native",
        16384,
        None,
        None,
    )
    assert dispatch(dense_layer, "prefill_short", 64, 4096) == (
        "native",
        16384,
        None,
        None,
    )
    assert dispatch(dense_layer, "prefill_short", 64, 8192) == (
        "shortlist",
        16384,
        64,
        "IndexerTopK",
    )
    assert dispatch(dense_layer, "prefill_short", 64, 16384) == (
        "shortlist",
        16384,
        64,
        "IndexerTopK",
    )
    assert dispatch(dense_layer, "prefill_short", 8, 16384) == (
        "shortlist",
        16384,
        64,
        "IndexerTopK",
    )
    assert dispatch(dense_layer, "decode", 1, 16384) == ("native", 524288, None, None)
    for tokens in (65536, 131072, 262144, 524288, 1048576):
        sw = tokens // 2
        assert dispatch(dense_layer, "prefill", 64, sw) == (
            "shortlist",
            524288,
            64,
            "IndexerTopK",
        )
        assert dispatch(dense_layer, "decode", 8, sw) == (
            "shortlist",
            524288,
            64,
            "IndexerTopK",
        )
        assert dispatch(dense_layer, "decode", 1, sw) == (
            ("shortlist", 524288, 64, "IndexerTopK")
            if sw >= 262144
            else ("native", 524288, None, None)
        )

    # Source layer (layer 20) routing across 32K..1M
    assert dispatch(source_layer, "prefill", 64, 32768) == (
        "native",
        1048576,
        None,
        None,
    )
    assert dispatch(source_layer, "decode", 8, 32768) == (
        "native",
        1048576,
        None,
        None,
    )
    assert dispatch(source_layer, "decode", 1, 32768) == (
        "native",
        1048576,
        None,
        None,
    )
    assert dispatch(source_layer, "prefill", 64, 65536) == (
        "shortlist",
        1048576,
        512,
        "DirectCoarseTopK",
    )
    assert dispatch(source_layer, "decode", 8, 65536) == (
        "shortlist",
        1048576,
        512,
        "DirectCoarseTopK",
    )
    for tokens in (131072, 262144, 524288, 1048576):
        assert dispatch(source_layer, "prefill", 64, tokens) == (
            "shortlist",
            1048576,
            1024,
            "RawWideCoarseTopK",
        )
        assert dispatch(source_layer, "decode", 8, tokens) == (
            "shortlist",
            1048576,
            1024,
            "RawWideCoarseTopK",
        )
        assert dispatch(source_layer, "decode", 1, tokens) == (
            ("shortlist", 1048576, 1024, "RawWideCoarseTopK")
            if tokens >= 262144
            else ("native", 1048576, None, None)
        )

    # During CUDA stream capture (score_width=None), decode r=1 uses native_index and r=8 uses shortlist
    assert dispatch(dense_layer, "decode", 1, None) == ("native", 524288, None, None)
    assert dispatch(dense_layer, "decode", 8, None) == (
        "shortlist",
        524288,
        64,
        "IndexerTopK",
    )
    assert dispatch(source_layer, "decode", 1, None) == ("native", 1048576, None, None)
    assert dispatch(source_layer, "decode", 8, None) == (
        "shortlist",
        1048576,
        1024,
        "RawWideCoarseTopK",
    )

    # Verify forward_mqa metadata wiring (score_width, prefill_short, stream capture, VLLM_DS41_LSA=0)
    from spark_ds41.model import attention as base_attn
    from spark_ds41.tilelang import metadata as tl_metadata

    monkeypatch.setattr(tl_metadata, "pages", lambda *a, **kw: None)
    monkeypatch.setattr(base_attn, "current_workspace_manager", lambda: SimpleNamespace(get_simultaneous=lambda *specs: list(specs)))
    monkeypatch.setattr(base_attn, "retain_cuda_graph_capture_resource", lambda *a: None)
    dense_layer.prefix = "model.layers.2.attn"
    dense_layer.index_source_layer_id = 2
    dense_layer._context = {"model.layers.2.attn": dense_layer}
    dense_layer.swa_cache_layer.prefix = "model.layers.2.swa"
    dense_layer.kv_cache = torch.zeros(4, 64 * 288, dtype=torch.uint8)
    dense_layer._owner = lambda: dense_layer
    dense_layer.indexer.k_cache.prefix = "model.layers.2.indexer"
    dense_layer._index_pages = torch.zeros(4096, 4096, dtype=torch.int32)
    dense_layer._short_index_pages = torch.zeros(1024, 128, dtype=torch.int32)
    dense_layer._shared_decode_metadata = lambda swa, main, r, specs, dev: (
        torch.zeros(r, 16, dtype=torch.int32),
        torch.zeros(r, dtype=torch.int32),
        torch.zeros(r, dtype=torch.int32),
        torch.zeros(r, 16, dtype=torch.int32),
    )
    dense_layer._attend = lambda *a, **kw: None

    def run_forward_mqa(rows: int, max_seq_len: int, is_decode: bool, capturing: bool = False):
        recorded = {}
        orig_index_chunk = dense_layer._index_chunk

        def spy_index_chunk(mode, count, **kw):
            recorded["call"] = (mode, count, kw.get("score_width"))
            return orig_index_chunk(mode, count, **kw)

        monkeypatch.setattr(dense_layer, "_index_chunk", spy_index_chunk)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
        meta = SimpleNamespace(
            is_decode=is_decode,
            max_seq_len=max_seq_len,
            num_decode_tokens=rows if is_decode else 0,
            req_id_per_token=torch.zeros(rows, dtype=torch.int32),
            cache_lengths=torch.full((rows,), max_seq_len // 2, dtype=torch.int32),
            block_table=torch.zeros(4, 256, dtype=torch.int32),
        )
        ctx = SimpleNamespace(
            attn_metadata={
                "model.layers.2.swa": meta,
                "model.layers.2.attn": meta,
                "model.layers.2.indexer": meta,
            }
        )
        monkeypatch.setattr(base_attn, "get_forward_context", lambda: ctx)
        q = torch.zeros(rows, 16, 512, dtype=torch.bfloat16)
        kv = torch.zeros(rows, 512, dtype=torch.bfloat16)
        pos = torch.zeros(rows, dtype=torch.int64)
        out = torch.zeros_like(q)
        iq = (
            torch.zeros(rows, 32, 64, dtype=torch.uint8),
            torch.zeros(rows, 32, dtype=torch.float32),
            torch.zeros(rows, 32, dtype=torch.bfloat16),
            None,
            None,
        )
        dense_layer.forward_mqa(q, kv, pos, out, index_query=iq)
        return recorded["call"]

    monkeypatch.setenv("VLLM_DS41_LSA", "1")
    assert run_forward_mqa(rows=8, max_seq_len=32768, is_decode=True) == (
        "prefill_short",
        8,
        16384,
    )
    assert run_forward_mqa(rows=1, max_seq_len=32768, is_decode=True) == (
        "decode",
        1,
        16384,
    )
    assert run_forward_mqa(rows=8, max_seq_len=32768, is_decode=True, capturing=True) == (
        "decode",
        8,
        None,
    )
    monkeypatch.setenv("VLLM_DS41_LSA", "0")
    assert run_forward_mqa(rows=8, max_seq_len=32768, is_decode=True) == (
        "decode",
        8,
        None,
    )


def _decode_mxfp4_pages_reference(pool: torch.Tensor, page: int) -> torch.Tensor:
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=torch.float32,
        device=pool.device,
    )
    pages = pool.shape[0]
    raw_bytes = pool[:, : page * 64].view(pages, page, 64).to(torch.int32)
    scales = pool[:, page * 64 : page * 68].view(pages, page, 4).to(torch.int32)
    even = raw_bytes & 15
    odd = (raw_bytes >> 4) & 15
    codes = torch.stack((even, odd), dim=-1).view(pages, page, 128)
    mag = codes & 7
    sign = torch.where((codes & 8) != 0, -1.0, 1.0)
    scale_f32 = torch.bitwise_left_shift(scales, 23).view(torch.float32)
    scale_expanded = scale_f32.repeat_interleave(32, dim=-1)
    decoded = (sign * lut[mag] * scale_expanded).view(pages, page // 8, 8, 4, 32)
    mean = decoded.mean(dim=2)
    dev_sq = (decoded - mean.unsqueeze(2)).square().sum(dim=-1)
    max_idx = (
        dev_sq.argmax(dim=2, keepdim=True)
        .unsqueeze(-1)
        .expand(-1, -1, 1, -1, 32)
    )
    dom = torch.gather(decoded, 2, max_idx).squeeze(2)
    blended = 0.85 * mean + 0.15 * dom
    return blended.reshape(pages, page // 8, 128).to(torch.float8_e4m3fn)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_lsa_gpu_summarize_blocks_and_freeze_registration():
    import tilelang
    from spark_ds41.tilelang import prepare
    from spark_ds41.tilelang.block_shortlist import (
        STATE_BYTES,
        summarize_blocks,
    )
    from spark_ds41.tilelang.query_reuse import QueryReusePlan

    cases = [
        (16384, 128, False, 64),
        (65536, 256, True, 512),
        (131072, 256, True, 1024),
    ]
    calls = [prepare.call(summarize_blocks, 128), prepare.call(summarize_blocks, 256)]
    for width, page, source, budget in cases:
        calls.extend(
            QueryReusePlan.calls(width, page, candidate_blocks=source, budget=budget)
        )
    tilelang.prepare(calls, num_workers=4)

    gen = torch.Generator(device="cuda").manual_seed(20261106)
    for page in (128, 256):
        num_pages = 6
        pool = torch.zeros(
            num_pages, page * STATE_BYTES + 128, dtype=torch.uint8, device="cuda"
        )[:, : page * STATE_BYTES]
        pool[:, : page * 64] = torch.randint(
            0,
            256,
            (num_pages, page * 64),
            generator=gen,
            dtype=torch.int32,
            device="cuda",
        ).to(torch.uint8)
        pool[:, page * 64 : page * 68] = torch.randint(
            120,
            132,
            (num_pages, page * 4),
            generator=gen,
            dtype=torch.int32,
            device="cuda",
        ).to(torch.uint8)

        # Complete pages 0, 2, 4; page 1 has non-terminal slot; page 3 is untouched.
        slots = torch.tensor(
            [page - 1, page + 5, 2 * page + page - 1, -1, 4 * page + page - 1],
            dtype=torch.int64,
            device="cuda",
        )
        summarize_blocks(page)(pool, pool.view(torch.float8_e4m3fn), slots)
        ref = _decode_mxfp4_pages_reference(pool, page)
        actual = pool.view(torch.float8_e4m3fn)[:, page * 68 : page * STATE_BYTES].view(
            num_pages, page // 8, 128
        )
        for p_idx in (0, 2, 4):
            assert torch.equal(
                actual[p_idx].view(torch.uint8), ref[p_idx].view(torch.uint8)
            )
        for p_idx in (1, 3, 5):
            assert torch.count_nonzero(actual[p_idx].to(torch.float32)) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "width,page,source,budget,active_pages",
    [
        (16384, 128, False, 64, 80),
        (65536, 256, True, 512, 160),
    ],
)
def test_lsa_gpu_index_chunk_and_cudagraph_replay(
    monkeypatch, width, page, source, budget, active_pages
):
    from spark_ds41.tilelang import attention as tl_attn
    from spark_ds41.tilelang.block_shortlist import (
        STATE_BYTES,
        summarize_blocks,
    )
    from spark_ds41.tilelang.indexer import (
        CANDIDATE_BLOCKS,
        IndexerV41Plan,
    )
    from spark_ds41.tilelang.query_reuse import QueryReusePlan

    gen = torch.Generator(device="cuda").manual_seed(4100 + page + budget)
    pool = torch.zeros(
        active_pages, page * STATE_BYTES + 128, dtype=torch.uint8, device="cuda"
    )[:, : page * STATE_BYTES]
    pool[:, : page * 64] = torch.randint(
        0,
        256,
        (active_pages, page * 64),
        generator=gen,
        dtype=torch.int32,
        device="cuda",
    ).to(torch.uint8)
    pool[:, page * 64 : page * 68] = torch.randint(
        120,
        130,
        (active_pages, page * 4),
        generator=gen,
        dtype=torch.int32,
        device="cuda",
    ).to(torch.uint8)
    complete_slots = (
        torch.arange(active_pages, dtype=torch.int64, device="cuda") * page + page - 1
    )
    summarize_blocks(page)(pool, pool.view(torch.float8_e4m3fn), complete_slots)

    native = IndexerV41Plan(width, page, candidate_blocks=source)
    shortlist = QueryReusePlan(
        width, page, candidate_blocks=source, budget=budget, row_cap=64
    )

    rows = 8
    q = torch.randint(
        0, 256, (rows, 32, 64), generator=gen, dtype=torch.int32, device="cuda"
    ).to(torch.uint8)
    s_exp = torch.randint(
        122, 129, (rows, 32, 4), generator=gen, dtype=torch.int32, device="cuda"
    ).to(torch.uint8)
    s = s_exp.view(torch.float32).reshape(rows, 32)
    w = torch.randn((rows, 32), generator=gen, dtype=torch.float32, device="cuda").to(
        torch.bfloat16
    )
    table = torch.full((rows, width // page), -1, dtype=torch.int32, device="cuda")
    table[:, :active_pages] = torch.arange(
        active_pages, dtype=torch.int32, device="cuda"
    ).unsqueeze(0)
    seq_len = active_pages * page - 16
    lengths = torch.full((rows,), seq_len, dtype=torch.int32, device="cuda")
    active = torch.tensor([width], dtype=torch.int32, device="cuda")

    buffers = {}
    for plan in (native, shortlist):
        specs = tuple(plan.scratch_specs(rows))
        buffers[specs] = [
            torch.empty(shape, dtype=dtype, device="cuda") for shape, dtype in specs
        ]
    monkeypatch.setattr(
        tl_attn,
        "current_workspace_manager",
        lambda: SimpleNamespace(get_simultaneous=lambda *specs: buffers[tuple(specs)]),
    )
    monkeypatch.setattr(tl_attn, "retain_cuda_graph_capture_resource", lambda *a: None)

    layer = tl_attn.DeepseekV41TileLangAttention.__new__(
        tl_attn.DeepseekV41TileLangAttention
    )
    torch.nn.Module.__init__(layer)
    layer.indexer = SimpleNamespace(k_cache=SimpleNamespace(kv_cache=pool))
    layer._active = active
    layer._ready = True
    layer._cache_pages_checked = True

    # Default-off plan namespace uses native_index directly and is bit-identical to IndexerV41Plan
    out_default_off = torch.full((rows, 512), -9, dtype=torch.int32, device="cuda")
    layer._tilelang_plans = SimpleNamespace(
        index={"decode": native, "prefill": native},
        native_index={},
        source_short=None,
    )
    cand_native = (
        torch.full((rows, CANDIDATE_BLOCKS), -9, dtype=torch.int32, device="cuda")
        if source
        else None
    )
    cand_len_native = (
        torch.full((rows,), -9, dtype=torch.int32, device="cuda") if source else None
    )
    layer._index_chunk(
        "prefill",
        rows,
        output_indices=out_default_off,
        q_mxfp4=q,
        q_scales=s,
        query_weights=w,
        page_table=table,
        cache_lengths=lengths,
        score_width=seq_len,
        candidate_output=cand_native,
        candidate_output_lengths=cand_len_native,
    )

    direct_out = torch.full((rows, 512), -9, dtype=torch.int32, device="cuda")
    direct_cand = (
        torch.full((rows, CANDIDATE_BLOCKS), -9, dtype=torch.int32, device="cuda")
        if source
        else None
    )
    direct_cand_len = (
        torch.full((rows,), -9, dtype=torch.int32, device="cuda") if source else None
    )
    native.run(
        q,
        s,
        w,
        pool[:, : page * 68],
        table,
        lengths,
        active,
        out=direct_out,
        candidate_out=direct_cand,
        candidate_out_lengths=direct_cand_len,
        scratch=buffers[tuple(native.scratch_specs(rows))],
    )
    assert torch.equal(out_default_off, direct_out)
    if source:
        assert torch.equal(cand_native, direct_cand)
        assert torch.equal(cand_len_native, direct_cand_len)

    # Opt-in CUDA graph capture and replay (original -> empty -> restored)
    layer._tilelang_plans = SimpleNamespace(
        index={"decode": shortlist, "prefill": shortlist},
        native_index={"decode": native, "prefill": native},
        source_short=shortlist if source and budget == 512 else None,
    )
    out_lsa = torch.full((rows, 512), -9, dtype=torch.int32, device="cuda")
    cand_lsa = (
        torch.full((rows, CANDIDATE_BLOCKS), -9, dtype=torch.int32, device="cuda")
        if source
        else None
    )
    cand_len_lsa = (
        torch.full((rows,), -9, dtype=torch.int32, device="cuda") if source else None
    )

    layer._index_chunk(
        "decode",
        rows,
        output_indices=out_lsa,
        q_mxfp4=q,
        q_scales=s,
        query_weights=w,
        page_table=table,
        cache_lengths=lengths,
        score_width=None,
        candidate_output=cand_lsa,
        candidate_output_lengths=cand_len_lsa,
    )
    eager_out = out_lsa.clone()
    eager_cand = cand_lsa.clone() if source else None
    eager_cand_len = cand_len_lsa.clone() if source else None

    valid_mask = (eager_out >= 0) & (eager_out < seq_len)
    assert bool(valid_mask.all().item())

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        layer._index_chunk(
            "decode",
            rows,
            output_indices=out_lsa,
            q_mxfp4=q,
            q_scales=s,
            query_weights=w,
            page_table=table,
            cache_lengths=lengths,
            score_width=None,
            candidate_output=cand_lsa,
            candidate_output_lengths=cand_len_lsa,
        )
    torch.cuda.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        layer._index_chunk(
            "decode",
            rows,
            output_indices=out_lsa,
            q_mxfp4=q,
            q_scales=s,
            query_weights=w,
            page_table=table,
            cache_lengths=lengths,
            score_width=None,
            candidate_output=cand_lsa,
            candidate_output_lengths=cand_len_lsa,
        )
    torch.cuda.synchronize()

    out_lsa.fill_(-7)
    if source:
        cand_lsa.fill_(-7)
        cand_len_lsa.fill_(-7)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_lsa, eager_out)
    if source:
        assert torch.equal(cand_lsa, eager_cand)
        assert torch.equal(cand_len_lsa, eager_cand_len)

    saved_lengths = lengths.clone()
    lengths.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert bool((out_lsa == -1).all().item())
    if source:
        assert bool((cand_lsa == -1).all().item())
        assert bool((cand_len_lsa == 0).all().item())

    lengths.copy_(saved_lengths)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_lsa, eager_out)
