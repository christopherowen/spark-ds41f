# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4.1 routing through the TileLang top-k gate."""

import pytest
import torch
import torch.nn.functional as F

if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

from spark_ds41.tilelang import router as tilelang_router  # noqa: E402

LO = 129264  # the target's image sentinel token
SCALE = 1.5  # V4.1's routed scaling factor


def _reference(logits, bias, topk, image=None, bias_vl=None):
    """DeepSeek's V4.1 reference gate (inference/model.py), in fp32."""
    scores = F.softplus(logits).sqrt()
    biased = scores + (
        torch.where(image[:, None], bias_vl, bias) if image is not None else bias
    )
    # A stable descending sort puts the lower expert id first on exact ties,
    # which torch.topk leaves unspecified.
    ids = biased.sort(dim=-1, descending=True, stable=True).indices[:, :topk]
    weights = scores.gather(1, ids)
    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * SCALE
    return weights, ids


def _router(experts, topk, bias, bias_vl=None, lo=0):
    return tilelang_router.TileLangRouter(
        top_k=topk,
        global_num_experts=experts,
        e_score_correction_bias=bias,
        renormalize=True,
        routed_scaling_factor=SCALE,
        scoring_func="sqrtsoftplus",
        bias_vl=bias_vl,
        image_sentinel_lo=lo,
        image_sentinel_count=1,
    )


@pytest.mark.parametrize("experts,topk", [(384, 6), (128, 3)])
@pytest.mark.parametrize("rows", [1, 6, 96, 8192])
@pytest.mark.parametrize("scale", [0.1, 4.0, 40.0])
def test_routes_like_deepseeks_reference(experts, topk, rows, scale):
    generator = torch.Generator(device="cuda").manual_seed(rows * experts)
    logits = torch.randn(rows, experts, device="cuda", generator=generator) * scale
    bias = torch.randn(experts, device="cuda", generator=generator) * 0.1
    weights, ids = _router(experts, topk, bias)._compute_routing(None, logits, None)
    expected_weights, expected_ids = _reference(logits, bias, topk)
    assert ids.dtype == torch.int64 and weights.dtype == torch.float32
    torch.testing.assert_close(ids, expected_ids, rtol=0, atol=0)
    # Only the order of the six-term sum may differ from torch's.
    torch.testing.assert_close(weights, expected_weights, rtol=2e-6, atol=0)


def test_ties_go_to_the_lowest_expert():
    logits = torch.zeros(4, 384, device="cuda")
    bias = torch.zeros(384, device="cuda")
    weights, ids = _router(384, 6, bias)._compute_routing(None, logits, None)
    assert ids.tolist() == [list(range(6))] * 4
    torch.testing.assert_close(weights, torch.full_like(weights, SCALE / 6))


def test_image_tokens_route_with_the_vision_bias():
    generator = torch.Generator(device="cuda").manual_seed(7)
    logits = torch.randn(64, 384, device="cuda", generator=generator)
    bias = torch.randn(384, device="cuda", generator=generator)
    bias_vl = torch.randn(384, device="cuda", generator=generator)
    input_ids = torch.randint(0, 1000, (64,), device="cuda", generator=generator)
    input_ids[::3] = LO
    router = _router(
        384, 6, bias, torch.nn.Parameter(bias_vl, requires_grad=False), lo=LO
    )
    weights, ids = router._compute_routing(None, logits, None, input_ids=input_ids)
    expected_weights, expected_ids = _reference(
        logits, bias, 6, input_ids == LO, bias_vl
    )
    torch.testing.assert_close(ids, expected_ids, rtol=0, atol=0)
    torch.testing.assert_close(weights, expected_weights, rtol=2e-6, atol=0)
    with pytest.raises(ValueError, match="requires input_ids"):
        router._compute_routing(None, logits, None)


def test_image_token_mask_is_computed_once_per_step(monkeypatch):
    context = type("Context", (), {})()
    monkeypatch.setattr(tilelang_router, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(tilelang_router, "get_forward_context", lambda: context)
    input_ids = torch.tensor([1, LO, LO + 1, LO], device="cuda")
    first = tilelang_router._image_token_mask(input_ids, LO, 1)
    assert first.tolist() == [False, True, False, True]
    assert tilelang_router._image_token_mask(input_ids, LO, 1) is first
    # The next step's ids are a new tensor.
    other = tilelang_router._image_token_mask(input_ids.clone(), LO, 1)
    assert other is not first and torch.equal(other, first)


def test_refuses_what_v41_routing_does_not_have():
    bias = torch.zeros(384, device="cuda")
    table = torch.zeros(1000, 6, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="no hash-routed layers"):
        tilelang_router.TileLangRouter(
            top_k=6,
            global_num_experts=384,
            e_score_correction_bias=bias,
            renormalize=True,
            scoring_func="sqrtsoftplus",
            hash_indices_table=table,
        )
    logits = torch.randn(2, 384, device="cuda")
    with pytest.raises(ValueError, match="int64 expert ids"):
        _router(384, 6, bias)._compute_routing(None, logits, torch.int32)


def test_matches_the_triton_router_it_replaces():
    """Same experts as vLLM's dsv4_topk; weights within its approximate math."""
    from vllm.model_executor.layers.fused_moe.router.dsv4_topk import dsv4_topk

    generator = torch.Generator(device="cuda").manual_seed(11)
    logits = torch.randn(512, 384, device="cuda", generator=generator) * 3
    bias = torch.randn(384, device="cuda", generator=generator) * 0.1
    weights, ids = _router(384, 6, bias)._compute_routing(None, logits, None)
    triton_weights, triton_ids = dsv4_topk(logits, bias, torch.int64, SCALE)
    torch.testing.assert_close(ids, triton_ids, rtol=0, atol=0)
    torch.testing.assert_close(weights, triton_weights, rtol=1e-5, atol=0)


class _Gate(torch.nn.Module):
    """A V4.1 router gate on the TileLang BF16 projection, FP32 out."""

    def __init__(self, experts, hidden=5120, seed=0):
        from spark_ds41.tilelang.linear import TileLangLinearMethod

        super().__init__()
        generator = torch.Generator(device="cuda").manual_seed(seed)
        weight = torch.randn(experts, hidden, device="cuda", generator=generator) * 0.02
        self.weight = torch.nn.Parameter(weight.to(torch.bfloat16), requires_grad=False)
        self.out_dtype = torch.float32
        self.quant_method = TileLangLinearMethod()
        self.quant_method.declare_layer_kernels(self)  # standalone: prepares now

    def forward(self, x):
        return self.quant_method.apply(self, x), None


@pytest.fixture
def plain_scratch(monkeypatch):
    from spark_ds41.tilelang import linear

    monkeypatch.setattr(
        linear,
        "_scratch",
        lambda specs, scratch: [
            torch.empty(s, dtype=d, device="cuda") for s, d in specs
        ],
    )


@pytest.mark.parametrize("experts,topk", [(384, 6), (128, 3)])
@pytest.mark.parametrize("rows", [1, 6, 17, 64, 65, 512])
def test_gate_router_matches_the_gate_then_the_router(
    plain_scratch, experts, topk, rows
):
    """Decode rows fuse the gate's split-K reduction into the router, bit for bit."""
    gate = _Gate(experts, seed=experts)
    assert gate.tilelang_shards > 1
    generator = torch.Generator(device="cuda").manual_seed(rows)
    x = torch.randn(rows, 5120, device="cuda", generator=generator).to(torch.bfloat16)
    bias = torch.randn(experts, device="cuda", generator=generator) * 0.1
    kwargs = dict(
        top_k=topk,
        global_num_experts=experts,
        e_score_correction_bias=bias,
        renormalize=True,
        routed_scaling_factor=SCALE,
        scoring_func="sqrtsoftplus",
    )
    fused = tilelang_router.TileLangGateRouter(gate=gate, **kwargs)
    fused.declare_kernels()
    weights, ids = fused._compute_routing(None, x, None)
    logits, _ = gate(x)
    expected = tilelang_router.TileLangRouter(**kwargs)._compute_routing(
        None, logits, None
    )
    assert torch.equal(ids, expected[1])
    assert torch.equal(weights.view(torch.int32), expected[0].view(torch.int32))


def test_gate_router_packs_its_gate(plain_scratch):
    """A routed gate is stored in 12 bits."""
    packed_gate = _Gate(384)
    tilelang_router.TileLangGateRouter(
        gate=packed_gate,
        top_k=6,
        global_num_experts=384,
        e_score_correction_bias=torch.zeros(384, device="cuda"),
        renormalize=True,
        routed_scaling_factor=SCALE,
        scoring_func="sqrtsoftplus",
    )
    packed_gate.quant_method.process_weights_after_loading(packed_gate)
    assert hasattr(packed_gate, "packed_bf16_exponent_base")


def test_gate_router_routes_image_tokens(plain_scratch):
    gate = _Gate(384, seed=3)
    generator = torch.Generator(device="cuda").manual_seed(5)
    x = torch.randn(48, 5120, device="cuda", generator=generator).to(torch.bfloat16)
    bias = torch.randn(384, device="cuda", generator=generator) * 0.1
    bias_vl = torch.nn.Parameter(
        torch.randn(384, device="cuda", generator=generator) * 0.1, requires_grad=False
    )
    input_ids = torch.randint(0, 1000, (48,), device="cuda", generator=generator)
    input_ids[1::4] = LO
    kwargs = dict(
        top_k=6,
        global_num_experts=384,
        e_score_correction_bias=bias,
        renormalize=True,
        routed_scaling_factor=SCALE,
        scoring_func="sqrtsoftplus",
        bias_vl=bias_vl,
        image_sentinel_lo=LO,
        image_sentinel_count=1,
    )
    fused = tilelang_router.TileLangGateRouter(gate=gate, **kwargs)
    fused.declare_kernels()
    weights, ids = fused._compute_routing(None, x, None, input_ids=input_ids)
    logits, _ = gate(x)
    expected = tilelang_router.TileLangRouter(**kwargs)._compute_routing(
        None, logits, None, input_ids=input_ids
    )
    assert torch.equal(ids, expected[1])
    assert torch.equal(weights.view(torch.int32), expected[0].view(torch.int32))


@pytest.mark.parametrize("rows", [1, 10, 48, 512])
@pytest.mark.parametrize("blocked", [(), (11,), (5, 201, 383)])
@pytest.mark.parametrize("gate_router", [True, False])
def test_only_a_redone_row_is_kept_off_the_sink_experts(
    plain_scratch, rows, blocked, gate_router
):
    """A row that goes through again routes as if the sink experts did not exist, an
    image row with the vision bias, and every other row, BOS included, with the
    checkpoint's bias, bit for bit."""
    gate = _Gate(384, seed=9)
    generator = torch.Generator(device="cuda").manual_seed(rows)
    x = torch.randn(rows, 5120, device="cuda", generator=generator).to(torch.bfloat16)
    bias = torch.randn(384, device="cuda", generator=generator) * 0.1
    # Every row would pick the blocked experts if it could.
    bias[list(blocked)] += 10.0
    bias_vl = torch.nn.Parameter(
        torch.randn(384, device="cuda", generator=generator) * 0.1, requires_grad=False
    )
    input_ids = torch.randint(1, 1000, (rows,), device="cuda", generator=generator)
    input_ids[::7] = tilelang_router.REDO_ROW_ID
    input_ids[1::7] = 0
    input_ids[3::7] = LO
    kwargs = dict(
        top_k=6,
        global_num_experts=384,
        e_score_correction_bias=bias,
        renormalize=True,
        routed_scaling_factor=SCALE,
        scoring_func="sqrtsoftplus",
        bias_vl=bias_vl,
        image_sentinel_lo=LO,
        image_sentinel_count=1,
    )
    logits, _ = gate(x)
    if gate_router:
        router = tilelang_router.TileLangGateRouter(
            gate=gate, sink_experts=blocked, **kwargs
        )
        router.declare_kernels()
        weights, ids = router._compute_routing(None, x, None, input_ids=input_ids)
    else:
        router = tilelang_router.TileLangRouter(sink_experts=blocked, **kwargs)
        weights, ids = router._compute_routing(None, logits, None, input_ids=input_ids)
    plain = tilelang_router.TileLangRouter(**kwargs)._compute_routing(
        None, logits, None, input_ids=input_ids
    )
    text_bias = bias.clone()
    text_bias[list(blocked)] = -torch.inf
    without = tilelang_router.TileLangRouter(
        **{**kwargs, "e_score_correction_bias": text_bias}
    )._compute_routing(None, logits, None, input_ids=input_ids)
    keeps = input_ids != tilelang_router.REDO_ROW_ID
    expected_ids = torch.where(keeps[:, None], plain[1], without[1])
    expected_weights = torch.where(keeps[:, None], plain[0], without[0])
    assert torch.equal(ids, expected_ids)
    assert torch.equal(
        weights.contiguous().view(torch.int32), expected_weights.view(torch.int32)
    )
    if blocked:
        others = keeps & (input_ids != LO)
        assert rows == 1 or torch.isin(ids[others], ids.new_tensor(blocked)).any()
        redone = ids[~keeps]
        assert not torch.isin(redone, redone.new_tensor(blocked)).any()


def test_sink_experts_need_input_ids():
    with pytest.raises(ValueError, match="reads input ids"):
        tilelang_router.TileLangRouter(
            top_k=6,
            global_num_experts=384,
            e_score_correction_bias=torch.zeros(384, device="cuda"),
            renormalize=True,
            routed_scaling_factor=SCALE,
            scoring_func="sqrtsoftplus",
            sink_experts=(1,),
        )


@pytest.fixture
def padded_step(monkeypatch):
    """A forward step whose last rows pad a CUDA graph's batch."""
    context = type("Context", (), {})()
    context.attn_metadata = None  # ForwardContext always has it; no CED plan here
    monkeypatch.setattr(tilelang_router, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(tilelang_router, "get_forward_context", lambda: context)

    def pad(rows, padding):
        context.is_padding = torch.zeros(rows, dtype=torch.bool, device="cuda")
        context.is_padding[rows - padding :] = True
        return context.is_padding

    return pad


@pytest.mark.parametrize("gate_router", [False, True])
def test_padding_rows_are_not_routed(plain_scratch, padded_step, gate_router):
    rows, padding = 6, 2
    is_padding = padded_step(rows, padding)
    generator = torch.Generator(device="cuda").manual_seed(13)
    x = torch.randn(rows, 5120, device="cuda", generator=generator).to(torch.bfloat16)
    bias = torch.randn(384, device="cuda", generator=generator) * 0.1
    gate = _Gate(384, seed=13)
    kwargs = dict(
        top_k=6,
        global_num_experts=384,
        e_score_correction_bias=bias,
        renormalize=True,
        routed_scaling_factor=SCALE,
        scoring_func="sqrtsoftplus",
    )
    logits, _ = gate(x)
    if gate_router:
        router = tilelang_router.TileLangGateRouter(gate=gate, **kwargs)
        router.declare_kernels()
        weights, ids = router._compute_routing(None, x, None)
    else:
        weights, ids = tilelang_router.TileLangRouter(**kwargs)._compute_routing(
            None, logits, None
        )
    assert (ids[is_padding] == -1).all() and (weights[is_padding] == 0).all()
    expected_weights, expected_ids = _reference(logits[~is_padding], bias, 6)
    torch.testing.assert_close(ids[~is_padding], expected_ids, rtol=0, atol=0)
    torch.testing.assert_close(
        weights[~is_padding], expected_weights, rtol=2e-6, atol=0
    )
    if gate_router:
        unfused = tilelang_router.TileLangRouter(**kwargs)._compute_routing(
            None, logits, None
        )
        assert torch.equal(ids, unfused[1])
        assert torch.equal(weights.view(torch.int32), unfused[0].view(torch.int32))


@pytest.fixture
def ced_step(monkeypatch):
    """A mixed step whose CED decoder batch is shorter than its CPU plan.

    Five decode requests are scheduled 6 rows each and a prefill 331 rows,
    3,328 of them cached: 361 rows. Adaptive verification shortens the decode
    ranges to 22 rows, so the decoder keeps 22 decode rows and the prefill's
    last 128, and the plan's 158 rows end in eight -1 indices. Rows 1, 7 and
    20 are dead verification rows inside the batch.
    """
    from spark_ds41.model.ced import CEDState, gather_rows

    state = CEDState(6, 4096, (256, 512, 1024, 2048, 4096), "cuda")
    starts = torch.tensor([0, 4, 8, 12, 16, 22, 353], dtype=torch.int32, device="cuda")
    seq = torch.tensor([4000] * 5 + [3659], dtype=torch.int32, device="cuda")
    state.stage(starts, seq, [6] * 5 + [331], [False] * 6, [0] * 5 + [3328])
    indices = state.get_indices()
    is_padding = torch.zeros(361, dtype=torch.bool, device="cuda")
    is_padding[[1, 7, 20]] = True
    is_padding[353:] = True
    # What DeepseekV41ModelState.prepare_attn puts on the decoder metadata.
    compact = (indices >= 0) & ~gather_rows(is_padding, indices)
    decoder = type("Decoder", (), {"routing_mask": compact})()
    layer = type("Layer", (), {"decoder": decoder})()
    context = type("Context", (), {})()
    context.is_padding = is_padding
    context.attn_metadata = {"layer": layer}
    monkeypatch.setattr(tilelang_router, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(tilelang_router, "get_forward_context", lambda: context)
    return context, indices, compact


def test_ced_decoder_routes_its_gathered_rows(ced_step):
    context, indices, compact = ced_step
    is_padding = context.is_padding
    assert indices.tolist() == list(range(22)) + list(range(225, 353)) + [-1] * 8
    expected = torch.ones(158, dtype=torch.bool, device="cuda")
    expected[[1, 7, 20]] = False
    expected[150:] = False
    assert torch.equal(compact, expected)
    # Truncating the step's mask, as before, keeps the wrong rows.
    assert not torch.equal((~is_padding)[:158], expected)
    assert torch.equal(tilelang_router._routing_mask(158, ced_decoder=True), expected)
    # Encoder and draft routers keep the step's layout, even at the same size.
    assert torch.equal(tilelang_router._routing_mask(361), ~is_padding)
    assert torch.equal(tilelang_router._routing_mask(158), (~is_padding)[:158])


def test_ced_decoder_skips_nan_padding_rows(ced_step):
    _, _, expected = ced_step
    bias = torch.zeros(384, device="cuda")
    router = tilelang_router.TileLangRouter(
        top_k=6,
        global_num_experts=384,
        e_score_correction_bias=bias,
        renormalize=True,
        routed_scaling_factor=1.0,
        scoring_func="sqrtsoftplus",
    )
    router._ds41_is_ced_decoder = True
    logits = torch.zeros(158, 384, device="cuda")
    logits[~expected] = float("nan")  # what the gate leaves in padding rows
    weights, ids = router._compute_routing(None, logits, None)
    torch.cuda.synchronize()
    assert (ids[~expected] == -1).all() and (weights[~expected] == 0).all()
    assert (ids[expected] >= 0).all() and torch.isfinite(weights).all()


def test_gate_router_reads_the_padding_and_ced_masks_itself(plain_scratch, ced_step):
    """The fused decode router takes the step's padding mask as it is (a set row
    is skipped) and a CED decoder's routing mask (a clear row is skipped), the
    rows the unfused router routes, bit for bit."""
    context, _, compact = ced_step
    generator = torch.Generator(device="cuda").manual_seed(29)
    bias = torch.randn(384, device="cuda", generator=generator) * 0.1
    kwargs = dict(
        top_k=6,
        global_num_experts=384,
        e_score_correction_bias=bias,
        renormalize=True,
        routed_scaling_factor=SCALE,
        scoring_func="sqrtsoftplus",
    )
    for rows, ced, skipped in ((361, False, context.is_padding), (158, True, ~compact)):
        gate = _Gate(384, seed=rows)
        x = torch.randn(rows, 5120, device="cuda", generator=generator)
        x = x.to(torch.bfloat16)
        router = tilelang_router.TileLangGateRouter(gate=gate, **kwargs)
        router._ds41_is_ced_decoder = ced
        router.declare_kernels()
        weights, ids = router._compute_routing(None, x, None)
        logits, _ = gate(x)
        unfused = tilelang_router.TileLangRouter(**kwargs)
        unfused._ds41_is_ced_decoder = ced
        expected = unfused._compute_routing(None, logits, None)
        assert (ids[skipped] == -1).all()
        assert torch.equal(ids, expected[1])
        assert torch.equal(weights.view(torch.int32), expected[0].view(torch.int32))


# --- The forward's routing masks ----------------------------------------------


@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("rows", [1, 6, 255, 256, 257, 16384])
@pytest.mark.parametrize("count", [1, 3])
def test_routing_masks_are_torchs(ids_dtype, rows, count):
    """The image tokens and the rows to route, in one launch or each alone, as
    torch's comparisons and negation gave them: ids at the sentinels' edges and
    across the vocabulary, every padding pattern."""
    generator = torch.Generator(device="cuda").manual_seed(rows * count)
    ids = torch.randint(LO - 3, LO + 5, (rows,), device="cuda", generator=generator)
    ids[::7] = torch.randint(0, 129280, ids[::7].shape, device="cuda")
    ids = ids.to(ids_dtype)
    is_padding = torch.rand(rows, device="cuda", generator=generator) < 0.3
    before = (ids.clone(), is_padding.clone())
    expected_image = (ids >= LO) & (ids < LO + count)
    image, routed = tilelang_router._masks(ids, LO, count, is_padding)
    assert image.dtype == routed.dtype == torch.bool
    assert torch.equal(image, expected_image)
    assert torch.equal(routed, ~is_padding)
    image_alone, none = tilelang_router._masks(ids, LO, count, None)
    assert none is None and torch.equal(image_alone, expected_image)
    none, routed_alone = tilelang_router._masks(None, 0, 0, is_padding)
    assert none is None and torch.equal(routed_alone, ~is_padding)
    assert torch.equal(ids, before[0]) and torch.equal(is_padding, before[1])


def test_a_forward_computes_its_routing_masks_once(padded_step, monkeypatch):
    """The first routing layer of a forward computes the image tokens and the rows
    to route in one launch; later layers, and the per-mask helpers, find them; a
    new tensor of ids (a CED decoder's compact rows) takes one launch of its own."""
    launches = []
    kernel = tilelang_router.routing_masks_kernel

    def counted(*key):
        launches.append(key)
        return kernel(*key)

    monkeypatch.setattr(tilelang_router, "routing_masks_kernel", counted)
    is_padding = padded_step(96, 5)
    ids = torch.full((96,), 7, dtype=torch.int32, device="cuda")
    ids[3::4] = LO
    image, route = tilelang_router._routing_masks(96, ids, LO, 1)
    assert launches == [("int32", True)]
    assert torch.equal(image, ids == LO) and torch.equal(route, ~is_padding)
    again = tilelang_router._routing_masks(96, ids, LO, 1)
    assert again[0] is image and torch.equal(again[1], route)
    assert tilelang_router._image_token_mask(ids, LO, 1) is image
    assert torch.equal(tilelang_router._routing_mask(96), route)
    assert torch.equal(tilelang_router._routing_masks(40, None, LO, 1)[1], route[:40])
    assert len(launches) == 1
    compact = ids[::2].clone()
    image2, route2 = tilelang_router._routing_masks(48, compact, LO, 1)
    assert launches[1:] == [("int32", False)]
    assert torch.equal(image2, compact == LO) and torch.equal(route2, route[:48])


@pytest.mark.parametrize("vision", [False, True])
def test_gate_router_declares_its_masks(
    plain_scratch, padded_step, monkeypatch, vision
):
    """The gate router's prefill rows (past its split rows) compute the masks it
    declares: the image tokens with the rows to route for a vision layer, the rows
    to route for a text layer."""
    gate = _Gate(384, seed=17)
    generator = torch.Generator(device="cuda").manual_seed(17)
    rows = gate.tilelang_split_rows + 9
    padded_step(rows, 3)
    x = torch.randn(rows, 5120, device="cuda", generator=generator).to(torch.bfloat16)
    bias = torch.randn(384, device="cuda", generator=generator) * 0.1
    kwargs = dict(
        top_k=6,
        global_num_experts=384,
        e_score_correction_bias=bias,
        renormalize=True,
        routed_scaling_factor=SCALE,
        scoring_func="sqrtsoftplus",
    )
    input_ids = None
    if vision:
        kwargs.update(
            bias_vl=torch.nn.Parameter(bias.clone(), requires_grad=False),
            image_sentinel_lo=LO,
            image_sentinel_count=1,
        )
        input_ids = torch.randint(0, 1000, (rows,), device="cuda", generator=generator)
    router = tilelang_router.TileLangGateRouter(gate=gate, **kwargs)
    router.declare_kernels()  # standalone: prepares now
    declared = {args for _, args, _ in router._mask_calls()}
    assert declared == (
        {("int32", False), ("int32", True), ("int64", False), ("int64", True)}
        | {(None, True)}
        if vision
        else {(None, True)}
    )
    launches = []
    kernel = tilelang_router.routing_masks_kernel

    def counted(*key):
        launches.append(key)
        return kernel(*key)

    monkeypatch.setattr(tilelang_router, "routing_masks_kernel", counted)
    router._compute_routing(None, x, None, input_ids=input_ids)
    assert launches == [("int64", True) if vision else (None, True)]
    assert set(launches) <= declared


def test_provide_routes_scopes_handed_over_routes():
    rows = torch.empty((8, 5120), dtype=torch.bfloat16, device="cuda")
    other = torch.empty((8, 5120), dtype=torch.bfloat16, device="cuda")
    weights = torch.ones((8, 6), dtype=torch.float32, device="cuda")
    ids = torch.zeros((8, 6), dtype=torch.int64, device="cuda")
    assert tilelang_router.provided_routes(rows) is None
    with tilelang_router.provide_routes(rows, weights, ids):
        assert tilelang_router.provided_routes(rows) == (weights, ids)
        assert tilelang_router.provided_routes(other) is None
    assert tilelang_router.provided_routes(rows) is None


@pytest.mark.parametrize("num_tokens", [150, 205, 800])
@pytest.mark.parametrize("vision", [False, True])
def test_gate_router_route_local_matches_full_rows(
    plain_scratch, padded_step, num_tokens, vision
):
    """Sequence-parallel local routing across ranks matches full-batch routing
    bit-for-bit across both the split-K partials path (local_rows <= 256) and the
    full-gate path (local_rows > 256), including vision tokens, padding masks,
    and skipped SP tail pad rows."""
    from spark_ds41.model import sp_prefill

    world_size = 3
    padded_step(num_tokens, 4)
    gate = _Gate(384, seed=num_tokens)
    generator = torch.Generator(device="cuda").manual_seed(num_tokens + int(vision))
    x = torch.randn(num_tokens, 5120, device="cuda", generator=generator).to(
        torch.bfloat16
    )
    bias = torch.randn(384, device="cuda", generator=generator) * 0.1
    kwargs = dict(
        top_k=6,
        global_num_experts=384,
        e_score_correction_bias=bias,
        renormalize=True,
        routed_scaling_factor=SCALE,
        scoring_func="sqrtsoftplus",
    )
    input_ids = None
    if vision:
        kwargs.update(
            bias_vl=torch.nn.Parameter(
                torch.randn(384, device="cuda", generator=generator) * 0.1,
                requires_grad=False,
            ),
            image_sentinel_lo=LO,
            image_sentinel_count=1,
        )
        input_ids = torch.randint(
            0, 1000, (num_tokens,), device="cuda", generator=generator
        )
        input_ids[2::5] = LO
    router = tilelang_router.TileLangGateRouter(gate=gate, **kwargs)
    router.declare_kernels()
    expected_weights, expected_ids = router._compute_routing(
        None, x, None, input_ids=input_ids
    )

    rank_weights = []
    rank_ids = []
    for rank in range(world_size):
        layout = sp_prefill.SPRows(num_tokens, world_size, rank)
        local_x = layout.local_slice(x).clone()
        if layout.real_rows < layout.local_rows:
            local_x[layout.real_rows :] = float("nan")
        w, idx = router.route_local(local_x, layout, input_ids=input_ids)
        assert w.shape == (layout.local_rows, 6)
        assert idx.shape == (layout.local_rows, 6)
        assert torch.isfinite(w).all()
        if layout.real_rows < layout.local_rows:
            assert (idx[layout.real_rows :] == -1).all()
            assert (w[layout.real_rows :] == 0).all()
        rank_weights.append(w)
        rank_ids.append(idx)

    gathered_weights = torch.cat(rank_weights, dim=0)[:num_tokens]
    gathered_ids = torch.cat(rank_ids, dim=0)[:num_tokens]
    assert torch.equal(gathered_ids, expected_ids)
    assert torch.equal(
        gathered_weights.view(torch.int32), expected_weights.view(torch.int32)
    )

    # When handed over via provide_routes, _compute_routing returns the gathered
    # routes directly without touching the gate or reading the BF16 handle.
    handle = torch.empty_like(x)
    with tilelang_router.provide_routes(handle, gathered_weights, gathered_ids):
        handed_w, handed_ids = router._compute_routing(
            None, handle, None, input_ids=input_ids
        )
    assert handed_w is gathered_weights and handed_ids is gathered_ids


@pytest.mark.parametrize("num_tokens", [205, 800])
def test_gate_router_route_local_caches_tail_rank_masks(
    plain_scratch, padded_step, monkeypatch, num_tokens
):
    """Repeated SP local routing across encoder layers reuses the tail rank's
    padded local masks instead of re-allocating and copying them per layer."""
    from spark_ds41.model import sp_prefill

    world_size = 3
    padded_step(num_tokens, 4)
    gate = _Gate(384, seed=num_tokens)
    generator = torch.Generator(device="cuda").manual_seed(num_tokens + 7)
    x = torch.randn(num_tokens, 5120, device="cuda", generator=generator).to(
        torch.bfloat16
    )
    bias = torch.randn(384, device="cuda", generator=generator) * 0.1
    bias_vl = torch.nn.Parameter(
        torch.randn(384, device="cuda", generator=generator) * 0.1,
        requires_grad=False,
    )
    input_ids = torch.randint(
        0, 1000, (num_tokens,), device="cuda", generator=generator
    )
    input_ids[1::4] = LO
    router = tilelang_router.TileLangGateRouter(
        gate=gate,
        top_k=6,
        global_num_experts=384,
        e_score_correction_bias=bias,
        renormalize=True,
        routed_scaling_factor=SCALE,
        scoring_func="sqrtsoftplus",
        bias_vl=bias_vl,
        image_sentinel_lo=LO,
        image_sentinel_count=1,
    )
    router.declare_kernels()

    layout = sp_prefill.SPRows(num_tokens, world_size, world_size - 1)
    assert layout.real_rows < layout.local_rows
    local_x = layout.local_slice(x)

    orig_local_slice = sp_prefill.SPRows.local_slice
    slice_calls = []

    def counted_local_slice(self, tensor):
        slice_calls.append(tensor.shape)
        return orig_local_slice(self, tensor)

    monkeypatch.setattr(sp_prefill.SPRows, "local_slice", counted_local_slice)
    w1, ids1 = router.route_local(local_x, layout, input_ids=input_ids)
    first_calls = len(slice_calls)
    assert first_calls >= 1
    w2, ids2 = router.route_local(local_x, layout, input_ids=input_ids)
    assert len(slice_calls) == first_calls
    assert torch.equal(ids1, ids2)
    assert torch.equal(w1.view(torch.int32), w2.view(torch.int32))


def _sp_gate_router(seed):
    """A vision layer's gate router, as the SP local routing tests build it."""
    gate = _Gate(384, seed=seed)
    generator = torch.Generator(device="cuda").manual_seed(seed + 7)
    bias = torch.randn(384, device="cuda", generator=generator) * 0.1
    bias_vl = torch.nn.Parameter(
        torch.randn(384, device="cuda", generator=generator) * 0.1,
        requires_grad=False,
    )
    router = tilelang_router.TileLangGateRouter(
        gate=gate,
        top_k=6,
        global_num_experts=384,
        e_score_correction_bias=bias,
        renormalize=True,
        routed_scaling_factor=SCALE,
        scoring_func="sqrtsoftplus",
        bias_vl=bias_vl,
        image_sentinel_lo=LO,
        image_sentinel_count=1,
    )
    router.declare_kernels()
    return router, generator


def _new_forward(monkeypatch):
    """A forward of its own: the runner makes a new ForwardContext every step."""
    context = type("Context", (), {})()
    context.attn_metadata = None  # ForwardContext always has it; no CED plan here
    monkeypatch.setattr(tilelang_router, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(tilelang_router, "get_forward_context", lambda: context)
    return context


@pytest.mark.parametrize(
    "world_size,num_tokens", [(3, 205), (3, 800), (3, 1024), (4, 1024)]
)
def test_gate_router_route_local_under_inference_mode(
    plain_scratch, monkeypatch, world_size, num_tokens
):
    """The worker runs every forward, its startup memory profile included, under
    torch.inference_mode, where the step's padding mask and ids, and the masks
    routing computes from them, are inference tensors: they track no version
    counter. SP local routing runs there on every rank, on the partials path
    (local_rows <= 256) and the full-gate path: the tail rank keeps its padded
    local masks, a rank without pad rows takes views and keeps none, and each
    routes the bits it routes outside inference mode."""
    from spark_ds41.model import sp_prefill

    router, generator = _sp_gate_router(num_tokens)
    x = torch.randn(num_tokens, 5120, device="cuda", generator=generator).to(
        torch.bfloat16
    )
    input_ids = torch.randint(
        0, 1000, (num_tokens,), device="cuda", generator=generator
    )
    input_ids[1::4] = LO

    def forward(layout, layers):
        context = _new_forward(monkeypatch)
        context.is_padding = torch.zeros(num_tokens, dtype=torch.bool, device="cuda")
        context.is_padding[num_tokens - 4 :] = True
        ids = input_ids.clone()
        local_x = layout.local_slice(x)
        routes = [
            router.route_local(local_x, layout, input_ids=ids) for _ in range(layers)
        ]
        return context, routes

    for rank in range(world_size):
        layout = sp_prefill.SPRows(num_tokens, world_size, rank)
        with torch.no_grad():
            _, ((expected_weights, expected_ids),) = forward(layout, 1)
        with torch.inference_mode():
            context, routes = forward(layout, 3)
        assert context.is_padding.is_inference()
        tail = layout.real_rows < layout.local_rows
        assert bool(getattr(context, "_ds41_local_masks", None)) == tail
        for weights, ids in routes:
            assert torch.equal(ids, expected_ids)
            assert torch.equal(
                weights.view(torch.int32), expected_weights.view(torch.int32)
            )
        if tail:
            assert (routes[0][1][layout.real_rows :] == -1).all()


@pytest.mark.parametrize("extra_rows", [0, 5])
@pytest.mark.parametrize(
    "world_size,num_tokens", [(3, 205), (3, 800), (3, 1024), (4, 1024)]
)
def test_local_mask_keeps_only_the_tail_ranks_slices(
    monkeypatch, world_size, num_tokens, extra_rows
):
    """A rank without pad rows gets the very view ``local_slice`` returns, and its
    forward keeps nothing for it. The tail rank's slice is a new tensor, its pad rows
    set with ``pad``, which its forward keeps and hands back to later layers. A mask
    longer than the step slices as its first T rows do; a shorter one is refused."""
    from spark_ds41.model import sp_prefill

    generator = torch.Generator(device="cuda").manual_seed(num_tokens)
    mask = torch.rand(num_tokens + extra_rows, device="cuda", generator=generator)
    mask = mask < 0.5
    with torch.inference_mode():
        for rank in range(world_size):
            layout = sp_prefill.SPRows(num_tokens, world_size, rank)
            rows, real = layout.local_rows, layout.real_rows
            expected = layout.local_slice(mask[:num_tokens])
            context = _new_forward(monkeypatch)
            for pad in (False, True):
                local = tilelang_router._local_mask(
                    mask, rows, layout, context=context, pad=pad
                )
                again = tilelang_router._local_mask(
                    mask, rows, layout, context=context, pad=pad
                )
                assert local.shape == (rows,)
                assert torch.equal(local[:real], expected[:real])
                if real == rows:
                    assert local._base is mask
                    assert local.data_ptr() == expected.data_ptr()
                    assert local.stride() == expected.stride()
                    assert torch.equal(again, local)
                else:
                    assert local._base is None
                    assert again is local
                    assert (local[real:] == pad).all()
            kept = getattr(context, "_ds41_local_masks", None)
            assert bool(kept) == (real < rows)
            if real == rows:
                with pytest.raises(ValueError, match="SP slice expects"):
                    tilelang_router._local_mask(
                        mask[: num_tokens - 1], rows, layout, context=context
                    )


def test_local_mask_uses_sub_split_start_and_cache_key(monkeypatch):
    """_local_mask honors _HalfSPRows.start and distinguishes equal-sized sub-splits in cache."""
    from spark_ds41.model.kernels import _HalfSPRows

    num_tokens = 2500
    mask = torch.arange(num_tokens, device="cuda") % 3 == 0
    context = _new_forward(monkeypatch)
    with torch.inference_mode():
        # Unpadded view: rank 0 sub-split 2 starts at 1536, not rank * rows = 0.
        sub_unpadded = _HalfSPRows(num_tokens, 4, 0, start=1536, rows=512)
        got = tilelang_router._local_mask(mask, 512, sub_unpadded, context=context, pad=False)
        assert torch.equal(got, mask[1536 : 1536 + 512])

        # Padded cached slices with equal rows (1536) on same rank must not collide.
        sub_a0 = _HalfSPRows(num_tokens, 4, 0, start=1200, rows=1536)
        sub_a1 = _HalfSPRows(num_tokens, 4, 0, start=1536, rows=1536)
        for pad in (False, True):
            m0 = tilelang_router._local_mask(mask, 1536, sub_a0, context=context, pad=pad)
            m1 = tilelang_router._local_mask(mask, 1536, sub_a1, context=context, pad=pad)
            assert m0 is not m1
            assert torch.equal(m0[: sub_a0.real_rows], mask[1200:num_tokens])
            assert (m0[sub_a0.real_rows :] == pad).all()
            assert torch.equal(m1[: sub_a1.real_rows], mask[1536:num_tokens])
            assert (m1[sub_a1.real_rows :] == pad).all()


def test_gate_router_route_local_masks_last_one_forward(plain_scratch, monkeypatch):
    """The runner refills its padding and id buffers in place every step and hands
    each forward new views of them in a new ForwardContext. A forward's SP local
    masks are its own: never the previous forward's, though the buffers' storage,
    the row count and the layout are the same."""
    from spark_ds41.model import sp_prefill

    num_tokens, world_size = 800, 3
    layout = sp_prefill.SPRows(num_tokens, world_size, world_size - 1)
    assert layout.real_rows < layout.local_rows
    router, generator = _sp_gate_router(num_tokens)
    x = torch.randn(num_tokens, 5120, device="cuda", generator=generator).to(
        torch.bfloat16
    )
    local_x = layout.local_slice(x)
    first_ids = torch.randint(
        0, 1000, (num_tokens,), device="cuda", generator=generator
    )
    first_ids[1::4] = LO
    second_ids = first_ids.clone()
    second_ids[1::4] = 7
    second_ids[2::4] = LO
    steps = [(first_ids, 4), (second_ids, 40), (first_ids, 4)]
    padding_buffer = torch.zeros(num_tokens, dtype=torch.bool, device="cuda")
    ids_buffer = torch.zeros(num_tokens, dtype=torch.int64, device="cuda")
    real = slice(layout.start, layout.start + layout.real_rows)

    with torch.inference_mode():
        for step_ids, padding in steps:
            # The full-row reference, in a forward of its own.
            context = _new_forward(monkeypatch)
            context.is_padding = torch.zeros_like(padding_buffer)
            context.is_padding[num_tokens - padding :] = True
            expected_weights, expected_ids = router._compute_routing(
                None, x, None, input_ids=step_ids.clone()
            )
            # The step: its buffers refilled in place, as the runner fills them.
            padding_buffer.fill_(False)
            padding_buffer[num_tokens - padding :] = True
            ids_buffer.copy_(step_ids)
            context = _new_forward(monkeypatch)
            context.is_padding = padding_buffer[:num_tokens]
            ids = ids_buffer[:num_tokens]
            first_pad = num_tokens - padding - layout.start
            for _ in range(2):
                weights, topk_ids = router.route_local(local_x, layout, input_ids=ids)
                assert torch.equal(topk_ids[: layout.real_rows], expected_ids[real])
                assert torch.equal(
                    weights[: layout.real_rows].view(torch.int32),
                    expected_weights[real].view(torch.int32),
                )
                assert (topk_ids[first_pad:] == -1).all()
                assert (topk_ids[:first_pad] >= 0).all()


def test_gate_router_route_local_outside_a_forward(plain_scratch):
    """Outside a forward (no ForwardContext) SP local routing keeps nothing: the
    row layout is a frozen value, not a step, and it routes as the full rows do."""
    from spark_ds41.model import sp_prefill

    assert not tilelang_router.is_forward_context_available()
    num_tokens, world_size = 800, 3
    router, generator = _sp_gate_router(num_tokens)
    x = torch.randn(num_tokens, 5120, device="cuda", generator=generator).to(
        torch.bfloat16
    )
    input_ids = torch.randint(
        0, 1000, (num_tokens,), device="cuda", generator=generator
    )
    input_ids[1::4] = LO
    expected_weights, expected_ids = router._compute_routing(
        None, x, None, input_ids=input_ids
    )
    for rank in range(world_size):
        layout = sp_prefill.SPRows(num_tokens, world_size, rank)
        real = slice(layout.start, layout.start + layout.real_rows)
        with torch.inference_mode():
            for _ in range(2):
                weights, ids = router.route_local(
                    layout.local_slice(x), layout, input_ids=input_ids
                )
                assert torch.equal(ids[: layout.real_rows], expected_ids[real])
                assert torch.equal(
                    weights[: layout.real_rows].view(torch.int32),
                    expected_weights[real].view(torch.int32),
                )
        assert not hasattr(layout, "_ds41_local_masks")
