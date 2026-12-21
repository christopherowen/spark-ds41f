# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Where each layer type issues its L2 prefetch windows (``l2_prefetch``), on fake
layers: the windows are cache hints, so what matters is the point and the plan."""

from types import SimpleNamespace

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
