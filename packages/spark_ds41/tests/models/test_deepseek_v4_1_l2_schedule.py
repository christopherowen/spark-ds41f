# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Where each layer type issues its L2 prefetch windows (``l2_prefetch``), on fake
layers: the windows are cache hints, so what matters is the point and the plan."""

import os
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from spark_ds41.model import l2_prefetch
from spark_ds41.model.attention import DeepseekV4Attention
from spark_ds41.model import engram as engram_module
from spark_ds41.model.model import DeepseekV4DecoderLayer


@pytest.fixture
def issued(monkeypatch):
    """Every plan ``l2_prefetch.issue`` is given (None, a window the layer lacks, is
    not recorded)."""
    calls = []

    def issue(plan, rows):
        if plan is not None:
            calls.append((plan, rows))

    monkeypatch.setattr(l2_prefetch, "issue", issue)
    return calls


@pytest.mark.parametrize(
    "indexer, compressor, expected",
    [
        # window-only and reuse layers: WO after Q-B
        (None, None, {"q-b": ["wo"], "compressor": []}),
        # owner layers: COMP in WO's place, WO behind it after the compressor
        ("indexer", "compressor", {"q-b": ["comp"], "compressor": ["wo"]}),
        # indexer-only layers: WO after Q-B
        ("indexer", None, {"q-b": ["wo"], "compressor": []}),
    ],
)
def test_wo_and_idx_points_by_layer_type(issued, indexer, compressor, expected):
    layer = SimpleNamespace(
        indexer=indexer,
        compressor=compressor,
        _l2pf_wo="wo",
        _l2pf_comp="comp" if compressor is not None else None,
    )
    for point, plans in expected.items():
        issued.clear()
        DeepseekV4Attention._issue_wo_prefetch(layer, 6, after=point)
        assert issued == [(plan, 6) for plan in plans], point


def test_next_window_between_engram_projection_and_all_gather(monkeypatch):
    events = []

    def all_gather(x):
        events.append("all-gather")
        return torch.cat([x, x], dim=-1)

    def local_product(x):
        events.append("gemm")
        return torch.ones(x.shape[0], 4)

    monkeypatch.setattr(engram_module, "tensor_model_parallel_all_gather", all_gather)
    cls = engram_module._PaddedColumnParallelLinear
    linear = cls.__new__(cls)
    torch.nn.Module.__init__(linear)
    linear.gather_output, linear.tp_size = True, 2
    linear.logical_output_size, linear.padded_output_size = 6, 8
    linear.local_product = local_product

    def hook(rows):
        events.append(("next", rows))

    kv = engram_module.project_rows(linear, torch.zeros(5, 3), hook)
    assert events == ["gemm", ("next", 5), "all-gather"]
    assert kv.shape == (5, 6)

    # A replicated projection has no all-gather: the window follows the GEMM.
    events.clear()

    def replicated(x):
        events.append("gemm")
        return torch.ones(x.shape[0], 6)

    engram_module.project_rows(replicated, torch.zeros(5, 3), hook)
    assert events == ["gemm", ("next", 5)]


class _Plan(tuple):
    def describe(self):
        return ", ".join(self)


def _layer(*, owner=False, indexer=False, engram=False):
    """A decoder layer's attributes ``build_l2_prefetch`` reads; projections are their
    segment names."""
    index = None
    if owner or indexer:
        index = SimpleNamespace(
            wk="wk" if owner else None, wq_b="wq_b", weights_proj="hw"
        )
    attn = SimpleNamespace(
        _wo_projection_weights=SimpleNamespace(l2_segments=lambda: ["wo"]),
        compressor=SimpleNamespace(fused_wkv_wgate="wkv_wgate") if owner else None,
        indexer=index,
        fused_wqa_wkv="qa_kv",
        wq_b="q_b",
        _l2pf_comp=None,
    )
    return SimpleNamespace(
        attn=attn,
        hc_attn_fn=torch.empty(1),
        ffn_norm=SimpleNamespace(),
        attn_norm=SimpleNamespace(),
        ffn=SimpleNamespace(
            gate="gate",
            shared_experts=SimpleNamespace(gate_up_proj="gate_up", down_proj="down"),
            experts=SimpleNamespace(),
        ),
        engram=SimpleNamespace(wkv="engram_wkv", l2_prefetch_after_projection=None)
        if engram
        else None,
    )


@pytest.fixture
def segments(monkeypatch):
    monkeypatch.setattr(
        l2_prefetch,
        "param_segments",
        lambda name, owner, attrs: [f"{name}.{attr}" for attr in attrs],
    )
    monkeypatch.setattr(
        l2_prefetch,
        "linear_segments",
        lambda name, linear: [] if linear is None else [name],
    )
    monkeypatch.setattr(
        l2_prefetch,
        "make_plan",
        lambda segs, budget, device: _Plan(segs) if segs else None,
    )


def test_owner_layer_gets_a_compressor_window(segments):
    layer, nxt = _layer(owner=True), _layer()
    DeepseekV4DecoderLayer.build_l2_prefetch(layer, nxt)
    assert layer.attn._l2pf_comp == ("compressor",)
    plain = _layer(indexer=True)
    DeepseekV4DecoderLayer.build_l2_prefetch(plain, nxt)
    assert plain.attn._l2pf_comp is None


def test_engram_layer_moves_next_after_its_projection(segments, issued):
    layer, nxt = _layer(), _layer(engram=True)
    DeepseekV4DecoderLayer.build_l2_prefetch(layer, nxt)
    layer.ffn.experts._l2_prefetch_pre_reduce_hook(6)
    assert issued == [(("engram.wkv",), 6)]
    issued.clear()
    nxt.engram.l2_prefetch_after_projection(6)
    (plan, rows), *rest = issued
    assert not rest and rows == 6
    assert plan[:4] == (
        "mhc.hc_attn_fn_broadcast",
        "mhc.hc_attn_fn",
        "mhc.hc_attn_scale",
        "mhc.hc_attn_base",
    )
    assert plan[-2:] == ("wqa_wkv", "wq_b")

    # Any other next layer: NEXT on the MoE hook, no ENGRAM window.
    issued.clear()
    other = _layer()
    DeepseekV4DecoderLayer.build_l2_prefetch(other, _layer(indexer=True))
    other.ffn.experts._l2_prefetch_pre_reduce_hook(6)
    (plan, _), *rest = issued
    assert not rest and plan[-2:] == ("indexer.wq_b", "indexer.weights_proj")


def test_decode_shared_experts_launch_after_router_gate():
    from contextlib import nullcontext

    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
        SharedExpertsOrder,
    )

    events = []
    experts = SimpleNamespace(fold_shared=True, combine_addend=None)

    class _Router:
        routes_hidden_states = True
        _post_gate_hook = None

        def select_experts(self, **kwargs):
            events.append("gate")
            if self._post_gate_hook is not None:
                hook = self._post_gate_hook
                self._post_gate_hook = None
                hook()
            events.append("topk")
            return torch.ones(1, 1), torch.zeros(1, 1, dtype=torch.int64)

    class _Shared:
        output = "shared_out"

        def workspace_size(self, x):
            return 0

        def __call__(self, x, order, workspace=None):
            return None

        def _determine_shared_experts_order(self, x):
            return SharedExpertsOrder.MULTI_STREAM_OVERLAPPED

        def maybe_forward_async(self, x, workspace=None):
            events.append("shared_async")
            return True

        def wait_output(self):
            return "shared_out"

        def wait(self):
            events.append("shared_wait")

    runner = SimpleNamespace(
        _shared_experts=_Shared(),
        gate=None,
        _sequence_parallel_context=nullcontext,
        _maybe_dispatch=lambda h, r: (h, r, None),
        _maybe_combine=lambda s, h: h,
        _maybe_apply_shared_experts=lambda *a, **k: None,
        moe_config=SimpleNamespace(dp_size=1),
        _quant_method=SimpleNamespace(
            modular_experts=experts,
            topk_indices_dtype=torch.int64,
        ),
        routed_experts=SimpleNamespace(
            _ensure_moe_quant_config_init=lambda: None,
            quant_method=SimpleNamespace(is_monolithic=False),
            forward_modular=lambda **kwargs: (events.append("routed"), "routed_out")[1],
        ),
        router=_Router(),
    )
    runner._spark_fused_experts = MoERunner._spark_fused_experts.__get__(
        runner, MoERunner
    )
    runner._apply_quant_method = MoERunner._apply_quant_method.__get__(
        runner, MoERunner
    )

    x6 = torch.zeros(6, 16)
    MoERunner._apply_quant_method(runner, x6, x6, x6)
    assert events == ["gate", "shared_async", "topk", "routed", "shared_wait"]

    events.clear()
    MoERunner._forward_impl(runner, x6, x6, x6)
    assert events == ["gate", "shared_async", "topk", "routed", "shared_wait"]

    events.clear()
    x24 = torch.zeros(24, 16)
    MoERunner._forward_impl(runner, x24, x24, x24)
    assert events == ["shared_async", "gate", "topk", "routed", "shared_wait"]

    events.clear()
    x48 = torch.zeros(48, 16)
    MoERunner._forward_impl(runner, x48, x48, x48)
    assert events == ["shared_async", "gate", "topk", "routed", "shared_wait"]


def test_row_bands_parse_in_row_order():
    assert l2_prefetch.parse_row_bands(None) == ()
    assert l2_prefetch.parse_row_bands(" ") == ()
    assert l2_prefetch.parse_row_bands("65-96=12.5, 17-32=10,48=0") == (
        (17, 32, 10_000_000),
        (48, 48, 0),
        (65, 96, 12_500_000),
    )


@pytest.mark.parametrize(
    "raw", ["17-32", "17-32=ten", "32-17=10", "0-8=10", "17-32=-1", "17-32=10,32-48=12"]
)
def test_row_bands_reject_malformed_and_overlapping(raw):
    with pytest.raises(ValueError):
        l2_prefetch.parse_row_bands(raw)


def test_wo_plan_without_bands_is_the_plain_plan(segments, monkeypatch):
    monkeypatch.setattr(l2_prefetch, "WO_BANDS", ())
    assert l2_prefetch.make_wo_plan(["wo_a", "wo_b"], None) == ("wo_a", "wo_b")
    assert l2_prefetch.make_wo_plan([], None) is None


def test_wo_and_comp_windows_take_the_band_of_the_rows(monkeypatch):
    budgets = []

    def make_plan(segs, budget, device):
        budgets.append(budget)
        return (tuple(segs), budget)

    monkeypatch.setattr(l2_prefetch, "make_plan", make_plan)
    monkeypatch.setattr(l2_prefetch, "BUDGET_WO", 15_000_000)
    monkeypatch.setattr(l2_prefetch, "WO_BANDS", ((17, 32, 10_000_000),))
    plans = l2_prefetch.make_wo_plan(["wo_a", "wo_b"], None)
    assert isinstance(plans, l2_prefetch.RowBandPlans)
    assert budgets == [15_000_000, 10_000_000]
    for rows, budget in ((1, 15_000_000), (16, 15_000_000), (17, 10_000_000),
                         (24, 10_000_000), (32, 10_000_000), (33, 15_000_000),
                         (96, 15_000_000)):
        assert plans.select(rows) == (("wo_a", "wo_b"), budget), rows


def test_issue_launches_the_selected_band(monkeypatch):
    launched = []
    prefetcher = SimpleNamespace(issue=lambda plan, rows: launched.append((plan, rows)))
    monkeypatch.setattr(l2_prefetch, "ENABLED", True)
    monkeypatch.setattr(
        l2_prefetch._l2pf.L2Prefetcher,
        "get",
        classmethod(lambda cls, device: prefetcher),
    )
    wide = SimpleNamespace(segs=SimpleNamespace(device="cuda"), name="default")
    narrow = SimpleNamespace(segs=SimpleNamespace(device="cuda"), name="band")
    plans = l2_prefetch.RowBandPlans(wide, [(17, 32, narrow)])
    for rows in (2, 24, 48):
        l2_prefetch.issue(plans, rows)
    assert [(plan.name, rows) for plan, rows in launched] == [
        ("default", 2),
        ("band", 24),
        ("default", 48),
    ]
    # A band whose budget holds nothing prefetches nothing at its rows.
    launched.clear()
    l2_prefetch.issue(l2_prefetch.RowBandPlans(wide, [(17, 32, None)]), 24)
    assert launched == []


def test_suppress_for_step_blocks_ced_tail_prefetches(monkeypatch):
    launched = []
    prefetcher = SimpleNamespace(issue=lambda plan, rows: launched.append((plan, rows)))
    monkeypatch.setattr(l2_prefetch, "ENABLED", True)
    monkeypatch.setattr(
        l2_prefetch._l2pf.L2Prefetcher,
        "get",
        classmethod(lambda cls, device: prefetcher),
    )
    plan = SimpleNamespace(segs=SimpleNamespace(device="cuda"), name="tail")
    with l2_prefetch.suppress_for_step(True):
        l2_prefetch.issue(plan, 1)
    assert launched == []
    # Suppression clears on exit and leaves short eager batches enabled.
    l2_prefetch.issue(plan, 1)
    assert [(p.name, r) for p, r in launched] == [("tail", 1)]


def test_persisting_l2_uses_configured_prefetch_boundary(monkeypatch):
    cfg = SimpleNamespace(additional_config={"l2_prefetch": {"max_tokens": 256}})
    monkeypatch.setattr(l2_prefetch, "_persist_dirty", True)
    monkeypatch.setattr(l2_prefetch, "reset_persisting_l2", lambda: True)
    try:
        l2_prefetch.configure_from_vllm_config(cfg)
        monkeypatch.setattr(l2_prefetch, "ENABLED", True)
        assert not l2_prefetch.maybe_reset_persisting_l2(65)
        assert not l2_prefetch.maybe_reset_persisting_l2(256)
        assert l2_prefetch.maybe_reset_persisting_l2(257)
    finally:
        l2_prefetch.configure_from_vllm_config(SimpleNamespace(additional_config={}))
    assert l2_prefetch._l2pf._MAX_TOKENS == 64


def _install_real_prefetcher_for_cpu_test(monkeypatch, *, capturing_ref, breakable_ref=None):
    """Build a real ``L2Prefetcher`` backed by stubbed CUDA streams/launcher so
    tests execute the genuine ``L2Prefetcher.issue()`` and ``_is_full_graph_capture()``."""
    launched = []
    waits = []

    class _Stream:
        def __init__(self, name: str, handle: int):
            self.name = name
            self.cuda_stream = handle

        def wait_stream(self, other) -> None:
            waits.append((self.name, other.name))

    main_stream = _Stream("main", 0xBEEF)
    side_stream = _Stream("side", 0xCAFE)

    prefetcher = object.__new__(l2_prefetch._l2pf.L2Prefetcher)
    prefetcher.device = torch.device("cpu")
    prefetcher.side = side_stream
    prefetcher.pending = False
    prefetcher._captured_pending = False

    monkeypatch.setattr(l2_prefetch, "ENABLED", True)
    monkeypatch.setattr(l2_prefetch._l2pf, "ENABLED", True)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: capturing_ref[0]
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev=None: main_stream)
    monkeypatch.setattr(l2_prefetch._l2pf, "_prefetch_allowed", lambda: True)
    monkeypatch.setattr(
        l2_prefetch._l2pf,
        "_get_launcher",
        lambda: (lambda segs, stream: launched.append((segs, stream))),
    )
    if breakable_ref is None:
        monkeypatch.setattr(l2_prefetch._l2pf, "_BreakableCUDAGraphCapture", None)
    else:
        monkeypatch.setattr(
            l2_prefetch._l2pf,
            "_BreakableCUDAGraphCapture",
            SimpleNamespace(current=lambda: breakable_ref[0]),
        )
    monkeypatch.setattr(
        l2_prefetch._l2pf.L2Prefetcher,
        "_instances",
        {0: prefetcher},
    )
    monkeypatch.setattr(
        l2_prefetch._l2pf.L2Prefetcher,
        "get",
        classmethod(lambda cls, device=None: prefetcher),
    )
    return prefetcher, launched, waits


def test_captured_decode_relaxes_limit_without_breaking_persisting_l2_reset(monkeypatch):
    """Real ``L2Prefetcher.issue()`` prefetches 65..256 inside captured FULL decode
    graphs while eager prefill (>64) stays unprefetched and resets persisting L2 once."""
    resets = []
    capturing = [False]
    _prefetcher, launched, _waits = _install_real_prefetcher_for_cpu_test(
        monkeypatch, capturing_ref=capturing
    )

    def _fake_reset():
        resets.append(1)
        l2_prefetch._persist_dirty = False
        return True

    monkeypatch.setattr(l2_prefetch, "reset_persisting_l2", _fake_reset)
    monkeypatch.setattr(l2_prefetch, "_persist_dirty", False)

    plan = SimpleNamespace(
        segs=SimpleNamespace(device=SimpleNamespace(index=0)), name="wo"
    )
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("VLLM_DS41_L2_PREFETCH_DECODE_MAX_TOKENS", None)
        try:
            l2_prefetch.configure_from_vllm_config(SimpleNamespace(additional_config={}))
            # 1..64: eager and captured both prefetch through real L2Prefetcher.issue
            capturing[0] = False
            l2_prefetch.issue(plan, 64)
            assert len(launched) == 1
            assert l2_prefetch._persist_dirty is True

            # 65..256: captured FULL decode prefetches and never resets persisting L2
            capturing[0] = True
            for rows in (65, 192, 256):
                launched.clear()
                assert not l2_prefetch.maybe_reset_persisting_l2(rows)
                l2_prefetch.issue(plan, rows)
                assert len(launched) == 1, rows
                # Direct l2_prefetch_base.issue() also honors decode_max_tokens
                launched.clear()
                l2_prefetch._l2pf.issue(plan, rows)
                assert len(launched) == 1, rows
            assert resets == []

            # >256: captured decode stops prefetching, still never triggers reset
            launched.clear()
            l2_prefetch.issue(plan, 257)
            l2_prefetch._l2pf.issue(plan, 257)
            assert launched == []
            assert resets == []

            # Eager prefill (65..256) skips prefetch and resets persisting L2 idempotently
            capturing[0] = False
            assert l2_prefetch.maybe_reset_persisting_l2(80) is True
            assert l2_prefetch.maybe_reset_persisting_l2(150) is False
            assert resets == [1]
            l2_prefetch.issue(plan, 80)
            l2_prefetch._l2pf.issue(plan, 80)
            assert launched == []
        finally:
            l2_prefetch.configure_from_vllm_config(SimpleNamespace(additional_config={}))


def test_breakable_capture_keeps_eager_limit_via_real_prefetcher(monkeypatch):
    """Active BreakableCUDAGraphCapture must stay on max_tokens (64), never
    relaxing to decode_max_tokens during piecewise capture."""
    capturing = [True]
    breakable_active = [object()]
    _prefetcher, launched, _waits = _install_real_prefetcher_for_cpu_test(
        monkeypatch, capturing_ref=capturing, breakable_ref=breakable_active
    )
    plan = SimpleNamespace(
        segs=SimpleNamespace(device=SimpleNamespace(index=0)), name="wo"
    )
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("VLLM_DS41_L2_PREFETCH_DECODE_MAX_TOKENS", None)
        try:
            l2_prefetch.configure_from_vllm_config(SimpleNamespace(additional_config={}))
            l2_prefetch.issue(plan, 80)
            l2_prefetch._l2pf.issue(plan, 80)
            assert launched == []

            l2_prefetch.issue(plan, 64)
            assert len(launched) == 1

            # Leaving BreakableCUDAGraphCapture restores FULL-capture 256 limit
            launched.clear()
            breakable_active[0] = None
            l2_prefetch.issue(plan, 80)
            assert len(launched) == 1
        finally:
            l2_prefetch.configure_from_vllm_config(SimpleNamespace(additional_config={}))


def test_decode_max_tokens_env_override_and_atomic_config_validation(monkeypatch):
    monkeypatch.setenv("VLLM_DS41_L2_PREFETCH_DECODE_MAX_TOKENS", "192")
    l2_prefetch.configure_from_vllm_config(SimpleNamespace(additional_config={}))
    assert l2_prefetch._l2pf._MAX_TOKENS == 64
    assert l2_prefetch._l2pf._DECODE_MAX_TOKENS == 192

    # Explicit additional_config overrides env var
    l2_prefetch.configure_from_vllm_config(
        SimpleNamespace(additional_config={"l2_prefetch": {"decode_max_tokens": 256}})
    )
    assert l2_prefetch._l2pf._DECODE_MAX_TOKENS == 256

    # Invalid env var falls back cleanly to default 256
    for bad_env in ("not-an-int", "0", "-8"):
        monkeypatch.setenv("VLLM_DS41_L2_PREFETCH_DECODE_MAX_TOKENS", bad_env)
        l2_prefetch.configure_from_vllm_config(SimpleNamespace(additional_config={}))
        assert l2_prefetch._l2pf._DECODE_MAX_TOKENS == 256

    # Atomic validation: an invalid decode_max_tokens or wo_bands must not leave
    # _MAX_TOKENS or other settings half-updated.
    monkeypatch.delenv("VLLM_DS41_L2_PREFETCH_DECODE_MAX_TOKENS", raising=False)
    l2_prefetch.configure_from_vllm_config(
        SimpleNamespace(
            additional_config={
                "l2_prefetch": {"max_tokens": 128, "decode_max_tokens": 192}
            }
        )
    )
    for bad_cfg in (0, -1, True, "192"):
        with pytest.raises(ValueError, match="decode_max_tokens"):
            l2_prefetch.configure_from_vllm_config(
                SimpleNamespace(
                    additional_config={
                        "l2_prefetch": {
                            "max_tokens": 32,
                            "decode_max_tokens": bad_cfg,
                        }
                    }
                )
            )
        assert l2_prefetch._l2pf._MAX_TOKENS == 128
        assert l2_prefetch._l2pf._DECODE_MAX_TOKENS == 192

    with pytest.raises(ValueError, match="row band"):
        l2_prefetch.configure_from_vllm_config(
            SimpleNamespace(
                additional_config={
                    "l2_prefetch": {
                        "max_tokens": 32,
                        "decode_max_tokens": 256,
                        "wo_bands": "bad-band",
                    }
                }
            )
        )
    assert l2_prefetch._l2pf._MAX_TOKENS == 128
    assert l2_prefetch._l2pf._DECODE_MAX_TOKENS == 192
    l2_prefetch.configure_from_vllm_config(SimpleNamespace(additional_config={}))
