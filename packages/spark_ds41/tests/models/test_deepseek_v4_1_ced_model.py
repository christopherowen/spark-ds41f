# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CED orchestration: full encoder context, bounded decoder, original output ABI.

The real model/layer forwards drive a small deterministic mathematical model;
attention kernels and mapped metadata are qualified by the GPU CED tests.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from spark_ds41.model import model as native


def test_compacted_prefill_graph_excludes_prompt_logprobs_and_other_batch_shapes():
    from spark_ds41.model.model_state import DeepseekV41ModelState

    state = DeepseekV41ModelState.__new__(DeepseekV41ModelState)
    state.single_request_prefill_cudagraph_tokens = 4096
    state._ced_prompt_logprobs = {"full-output"}
    state._ced_recovery_prompt_end = {}
    assert state.can_use_single_request_prefill_graph(1, 4096, ["compact"])
    assert not state.can_use_single_request_prefill_graph(1, 4096, ["full-output"])
    assert not state.can_use_single_request_prefill_graph(1, 2048, ["compact"])
    assert not state.can_use_single_request_prefill_graph(2, 4096, ["a", "b"])


def test_piecewise_capture_refreshes_compacted_indices_after_metadata_staging():
    from vllm.config.compilation import CUDAGraphMode
    from spark_ds41.model.model_state import DeepseekV41ModelState

    indices = torch.arange(128)
    state = DeepseekV41ModelState.__new__(DeepseekV41ModelState)
    state.ced_state = SimpleNamespace(get_indices=lambda: indices)
    inputs = {"ced_indices": None}
    state.finalize_cudagraph_inputs(inputs, CUDAGraphMode.FULL)
    assert inputs["ced_indices"] is None
    state.finalize_cudagraph_inputs(inputs, CUDAGraphMode.PIECEWISE)
    assert inputs["ced_indices"] is indices


@pytest.mark.parametrize("rows", [1, 8, 19])
@pytest.mark.parametrize("strided", [False, True])
def test_attention_returns_owned_projection_without_copy(rows, strided):
    """The attention forward preserves result ownership and reads each live input."""
    from spark_ds41.model import attention

    results = []

    def project(positions, hidden):
        output = (hidden.float() * 0.25 + positions[:, None] * 0.5).to(hidden.dtype)
        results.append(output)
        return output

    layer = SimpleNamespace(prefix="owned_projection", _forward=project)
    hidden = torch.arange(rows * 32, dtype=torch.bfloat16).reshape(rows, 32)
    if strided:
        hidden = hidden[:, ::2]
    positions = torch.arange(rows, dtype=torch.int64)
    saved_hidden = hidden.clone()
    first = attention.DeepseekV4Attention.forward(layer, positions, hidden)
    assert first.data_ptr() == results[-1].data_ptr()
    assert first.data_ptr() != hidden.data_ptr()
    torch.testing.assert_close(hidden, saved_hidden, rtol=0, atol=0)
    saved_first = first.clone()
    hidden.add_(4)
    second = attention.DeepseekV4Attention.forward(layer, positions, hidden)
    assert second.data_ptr() == results[-1].data_ptr()
    assert second.data_ptr() != first.data_ptr()
    torch.testing.assert_close(first, saved_first, rtol=0, atol=0)
    torch.testing.assert_close(
        second,
        (hidden.float() * 0.25 + positions[:, None] * 0.5).to(hidden.dtype),
        rtol=0,
        atol=0,
    )


def test_attention_empty_batch_does_not_enter_cache_or_collectives():
    from spark_ds41.model import attention

    hidden = torch.empty((0, 32), dtype=torch.bfloat16)
    output = attention.DeepseekV4Attention.forward(
        SimpleNamespace(), torch.empty(0, dtype=torch.int64), hidden
    )
    assert output.shape == hidden.shape
    assert output.dtype == hidden.dtype


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph requires a GPU")
def test_attention_owned_output_graph_reads_live_inputs():
    from spark_ds41.model import attention

    def project(positions, hidden):
        return (hidden.float() * 0.25 + positions[:, None] * 0.5).to(hidden.dtype)

    layer = SimpleNamespace(prefix="graph_projection", _forward=project)
    for rows in (1, 8, 19):
        hidden = torch.arange(rows * 32, dtype=torch.bfloat16, device="cuda").reshape(
            rows, 32
        )
        positions = torch.arange(rows, dtype=torch.int64, device="cuda")
        for _ in range(3):
            attention.DeepseekV4Attention.forward(layer, positions, hidden)
        torch.accelerator.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = attention.DeepseekV4Attention.forward(layer, positions, hidden)
        assert output.data_ptr() != hidden.data_ptr()
        output_pointer = output.data_ptr()
        for _ in range(3):
            hidden.add_(4)
            positions.add_(1)
            graph.replay()
            torch.testing.assert_close(
                output, project(positions, hidden), rtol=0, atol=0
            )
            assert output.data_ptr() == output_pointer


def _gather(source, indices):
    result = source[indices.clamp_min(0)].clone()
    result[indices < 0] = 0
    return result


def _scatter(source, indices, full_rows):
    result = source.new_zeros((full_rows, *source.shape[1:]))
    valid = indices >= 0
    result[indices[valid]] = source[valid]
    return result


class _Mix:
    def __init__(self):
        self.calls: list[str] = []

    def collapse(self, hidden, mix=None, out=None):
        self.calls.append("collapse")
        res = (
            hidden.mean(dim=1) if mix is None else (hidden * mix[:, :, None]).sum(dim=1)
        )
        if out is not None:
            out.copy_(res)
            return out
        return res

    def post(self, x, residual, post, comb):
        self.calls.append("post")
        return residual + x[:, None, :] * 0.25

    def post_collapse(self, x, residual, post, comb, pre=None, out=None):
        self.calls.append("post_collapse")
        recon = residual + x[:, None, :] * 0.25
        res = recon.mean(dim=1) if pre is None else (recon * pre[:, :, None]).sum(dim=1)
        if out is not None:
            out.copy_(res)
            return out
        return res

    def pre(self, residual, fn, scale, base, norm, pre, **previous):
        if previous.get("previous_output") is not None:
            residual = residual + previous["previous_output"][:, None, :] * 0.25
        if residual.ndim == 2:
            residual = residual[:, None, :].expand(-1, 4, -1).clone()
        rows = residual.shape[0]
        mix = residual.new_zeros((rows, 4))
        mix[:, 0] = 1
        return (
            residual,
            residual.new_full((rows, 4), 0.25),
            torch.eye(4).expand(rows, 4, 4),
            residual[:, 0, :],
            mix,
            self.cast_rows(residual[:, 0, :]),
        )

    def post_pre(self, x, residual, post, comb, fn, scale, base, norm, pre):
        return self.pre(
            residual + x[:, None, :] * 0.25, fn, scale, base, norm, pre
        )

    def cast_rows(self, rows):
        from spark_ds41.tilelang.linear import MXFP8Rows

        return MXFP8Rows(
            rows,
            torch.zeros_like(rows, dtype=torch.uint8),
            torch.zeros((rows.shape[0], 1), dtype=torch.uint8),
        )


class _Attention(nn.Module):
    def __init__(self, index, shared, rows):
        super().__init__()
        self.index, self.shared, self.rows = index, shared, rows

    def ced_sp_saves_bytes(self, sp_rows, replay_rows, hc_mult):
        # This arithmetic stand-in has no compressor or projected-value gather.
        return replay_rows * sp_rows.world_size < sp_rows.num_tokens

    def prepare_global_kv(self, positions, hidden, *, sp_rows=None):
        if sp_rows is not None:
            hidden = sp_rows.gather(hidden)
        self.shared["global"] = hidden.mean(dim=0)
        self.shared["global_rows"] = hidden.shape[0]

    def forward(self, positions, hidden, scaling):
        if self.index == 2 and "global" not in self.shared:
            self.prepare_global_kv(positions, hidden)
        self.rows.append(("attention", self.index, hidden.shape[0]))
        result = hidden + self.index + 1 + positions[:, None].float() * 0.01
        if self.index >= 2:
            result = result + self.shared["global"]
        return result


class _Experts(nn.Module):
    def __init__(self, index, rows):
        super().__init__()
        self.index, self.rows = index, rows
        self.experts = SimpleNamespace(
            router=SimpleNamespace(
                route_local=lambda x, layout, *, input_ids=None: (
                    torch.ones((x.shape[0], 1), dtype=torch.float32),
                    torch.zeros((x.shape[0], 1), dtype=torch.int64),
                )
            )
        )

    def forward(self, hidden, ids):
        self.rows.append(("experts", self.index, hidden.shape[0]))
        return hidden * 0.5 + ids[:, None].float() * 0.02


class _Layer(nn.Module):
    forward = native.DeepseekV4DecoderLayer.forward

    def __init__(self, index, shared, rows):
        super().__init__()
        self.engram = None
        self.hc_mult = 4
        self.mhc = _Mix()
        self.attn = _Attention(index, shared, rows)
        self.ffn = _Experts(index, rows)
        for name in (
            "hc_attn_fn_broadcast",
            "hc_attn_fn",
            "hc_attn_scale",
            "hc_attn_base",
            "hc_ffn_fn",
            "hc_ffn_scale",
            "hc_ffn_base",
        ):
            setattr(self, name, torch.ones(1))
        self.attn_norm = self.ffn_norm = SimpleNamespace(weight=torch.ones(2))


@pytest.mark.parametrize("compact", [False, True])
def test_ced_global_context_and_full_row_output_abi(monkeypatch, compact):
    monkeypatch.setattr(
        native,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    gather_calls: list[int] = []

    def tracked_gather(source, indices):
        gather_calls.append(source.data_ptr())
        return _gather(source, indices)

    monkeypatch.setattr(native, "gather_rows", tracked_gather)
    monkeypatch.setattr(native, "scatter_rows", _scatter)
    # L2 prefetch is on by default on GB10; this stand-in model has no prefetcher.
    monkeypatch.setattr(native.l2_prefetch, "ENABLED", False)
    ids = torch.arange(8)
    positions = torch.arange(100, 108)
    inputs = torch.arange(16, dtype=torch.float32).reshape(8, 2) / 8
    indices = torch.tensor([2, 3, 6, 7, -1, -1]) if compact else None
    shared: dict[str, torch.Tensor | int] = {}
    row_work: list[tuple[str, int, int]] = []
    target = SimpleNamespace(
        embed_input_ids=lambda _: inputs,
        prefill_sp_min_rows=0,
        disk_engram=False,
        engram_hash=None,
        start_layer=0,
        end_layer=4,
        ced_decoder_start=2,
        layers=nn.ModuleList(_Layer(i, shared, row_work) for i in range(4)),
        aux_hidden_state_layers={3, 4},
        # The sink detector's column buffer: none, the detector is off here.
        _sink_columns=None,
        # Graph output buffers: none, nothing is captured here.
        _graph_out=lambda index, rows: None,
        # GLP steering: none, unset here.
        glp=None,
        norm=lambda hidden: hidden,
    )
    output, aux = native.DeepseekV4Model.forward(
        target, ids, positions, None, ced_indices=indices
    )

    # Independent arithmetic oracle; decoder global context includes encoder
    # rows that will never enter decoder attention or experts.
    expected = inputs.clone()
    expected_aux = []
    global_context = None
    for index in range(4):
        if index == 2:
            global_context = expected.mean(dim=0)
        attention = expected + index + 1 + positions[:, None].float() * 0.01
        if index >= 2:
            attention = attention + global_context
        after_attention = expected + attention * 0.25
        expected = (
            after_attention
            + (after_attention * 0.5 + ids[:, None].float() * 0.02) * 0.25
        )
        if index >= 2:
            expected_aux.append(expected.clone())
    if compact:
        assert indices is not None
        keep = torch.zeros(8, dtype=torch.bool)
        keep[indices[indices >= 0]] = True
        expected[~keep] = 0
        for value in expected_aux:
            value[~keep] = 0
    torch.testing.assert_close(output, expected, rtol=1e-6, atol=1e-6)
    for actual, value in zip(aux, expected_aux, strict=True):
        torch.testing.assert_close(actual, value, rtol=1e-6, atol=1e-6)
    assert shared["global_rows"] == 8
    decoder_rows = len(indices) if indices is not None else 8
    assert row_work == [
        (kind, i, 8 if i < 2 else decoder_rows)
        for i in range(4)
        for kind in ("attention", "experts")
    ]
    # Non-final aux layer (layer 2 -> idx+1 == 3) uses fused post_collapse;
    # final aux layer (layer 3 -> idx+1 == 4 == end_layer) uses post + collapse
    # once and reuses final_aux_recon for the head collapse.
    assert target.layers[2].mhc.calls == ["post_collapse"]
    assert target.layers[3].mhc.calls == ["post", "collapse", "collapse"]
    if compact:
        # At the CED boundary, positions and input_ids are gathered once each,
        # not twice (once inside layer 2 and once in DeepseekV4Model.forward).
        assert gather_calls.count(positions.data_ptr()) == 1
        assert gather_calls.count(ids.data_ptr()) == 1


def test_decoder_layer_and_model_release_transient_activations_early(monkeypatch):
    """``DeepseekV4DecoderLayer.forward`` releases ``previous_output`` and
    attention's ``x_q`` before ``mhc.post_pre``, and ``DeepseekV4Model.forward``
    releases non-final ``aux_recon`` tensors before subsequent layers."""
    import weakref
    from spark_ds41.tilelang.linear import MXFP8Rows

    monkeypatch.setattr(
        native,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(native.l2_prefetch, "ENABLED", False)
    refs = {}

    class _TrackingMix(_Mix):
        post_collapse = None

        def pre(self, residual, fn, scale, base, norm, pre, **previous):
            res, post, comb, y, mix, _ = super().pre(
                residual, fn, scale, base, norm, pre, **previous
            )
            y = y.clone()
            values = torch.ones_like(y)
            cast = MXFP8Rows(y, values, torch.ones_like(y))
            refs["attn_cast"] = weakref.ref(values)
            refs["attn_in"] = weakref.ref(y)
            return res, post, comb, y, mix, cast

        def post_pre(self, x, residual, post, comb, fn, scale, base, norm, pre):
            # Attention's x_q, x_in, and the previous layer's output must be
            # released before post_pre allocates the FFN entry buffers.
            assert refs["attn_cast"]() is None
            assert refs["attn_in"]() is None
            if "prev_out" in refs:
                assert refs["prev_out"]() is None
            if "prev_res" in refs:
                assert refs["prev_res"]() is None
            res, post, comb, y, mix, _ = super().post_pre(
                x, residual, post, comb, fn, scale, base, norm, pre
            )
            y = y.clone()
            values = torch.ones_like(y)
            cast = MXFP8Rows(y, values, torch.ones_like(y))
            refs["ffn_cast"] = weakref.ref(values)
            refs["prev_res"] = weakref.ref(res)
            return res, post, comb, y, mix, cast

        def post(self, x, residual, post, comb):
            out = super().post(x, residual, post, comb)
            refs.setdefault("aux_recons", []).append(weakref.ref(out))
            return out

    shared: dict[str, torch.Tensor | int] = {}
    row_work: list[tuple[str, int, int]] = []
    layers = nn.ModuleList(_Layer(i, shared, row_work) for i in range(4))
    for layer in layers:
        layer.mhc = _TrackingMix()

    orig_ffn0_forward = layers[0].ffn.forward

    def tracked_ffn0_forward(hidden, ids):
        out = orig_ffn0_forward(hidden, ids)
        refs["prev_out"] = weakref.ref(out)
        return out

    layers[0].ffn.forward = tracked_ffn0_forward

    orig_layer3_forward = layers[3].forward

    def tracked_layer3_forward(x, *args, **kwargs):
        # Layer 2 (idx=2, idx+1=3 in aux_hidden_state_layers) is not end_layer=4,
        # so its 4-stream aux_recon must already be released when layer 3 runs.
        assert refs["aux_recons"][-1]() is None
        return orig_layer3_forward(x, *args, **kwargs)

    layers[3].forward = tracked_layer3_forward

    inputs = torch.ones((4, 2), dtype=torch.float32)
    target = SimpleNamespace(
        embed_input_ids=lambda _: inputs.clone(),
        use_mega_moe=False,
        use_sequence_parallel=False,
        prefill_sp_min_rows=0,
        disk_engram=False,
        engram_hash=None,
        start_layer=0,
        end_layer=4,
        ced_decoder_start=None,
        layers=layers,
        aux_hidden_state_layers={3, 4},
        _sink_columns=None,
        _graph_out=lambda index, rows: None,
        glp=None,
        norm=lambda hidden: hidden,
    )
    output, aux = native.DeepseekV4Model.forward(
        target, torch.arange(4), torch.arange(4), None
    )
    assert output.shape == (4, 2) and len(aux) == 2
    assert refs["ffn_cast"]() is None


def test_ced_boundary_sync_records_and_synchronizes_before_decoder_layers(monkeypatch):
    monkeypatch.setattr(
        native,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(native.l2_prefetch, "ENABLED", False)
    monkeypatch.setattr(native, "gather_rows", _gather)
    monkeypatch.setattr(native, "scatter_rows", _scatter)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    events_log: list[tuple[str, int]] = []

    class _FakeEvent:
        def __init__(self, blocking: bool = False):
            self.blocking = blocking

        def record(self):
            events_log.append(("record", current_layer[0]))

        def synchronize(self):
            events_log.append(("sync", current_layer[0]))

    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)

    current_layer = [-1]
    shared: dict[str, torch.Tensor | int] = {}
    row_work: list[tuple[str, int, int]] = []
    layers = nn.ModuleList(_Layer(i, shared, row_work) for i in range(4))
    for i, layer in enumerate(layers):
        orig = layer.forward

        def _wrap(*args, _i=i, _orig=orig, **kwargs):
            current_layer[0] = _i
            return _orig(*args, **kwargs)

        layer.forward = _wrap

    class _FakeCudaPositions(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    positions = torch.arange(8).as_subclass(_FakeCudaPositions)
    ids = torch.arange(8)
    inputs = torch.ones((8, 2), dtype=torch.float32)

    def _make_target(encoder_only: bool = False):
        return SimpleNamespace(
            embed_input_ids=lambda _: inputs.clone(),
            prefill_sp_min_rows=0,
            disk_engram=False,
            engram_hash=None,
            start_layer=0,
            end_layer=4,
            ced_decoder_start=2,
            layers=layers,
            aux_hidden_state_layers=set(),
            _sink_columns=None,
            _ced_encoder_only=encoder_only,
            _ced_boundary_event=None,
            _ced_pending_encoder_event=False,
            _max_num_batched_tokens=8,
            _graph_out=lambda index, rows: None,
            glp=None,
            norm=lambda hidden: hidden,
            config=SimpleNamespace(hidden_size=2),
        )

    # Active when full_num_tokens >= threshold and not encoder_only.
    monkeypatch.setenv("VLLM_DS41_CED_BOUNDARY_SYNC", "8")
    events_log.clear()
    target = _make_target(encoder_only=False)
    native.DeepseekV4Model.forward(target, ids, positions, None)
    assert events_log == [("record", 0), ("sync", 1)]
    assert target._ced_boundary_event.blocking is True
    assert target._ced_pending_encoder_event is False

    # Skipped when full_num_tokens < threshold.
    monkeypatch.setenv("VLLM_DS41_CED_BOUNDARY_SYNC", "16")
    events_log.clear()
    native.DeepseekV4Model.forward(_make_target(encoder_only=False), ids, positions, None)
    assert events_log == []

    # Skipped when disabled via env.
    monkeypatch.setenv("VLLM_DS41_CED_BOUNDARY_SYNC", "0")
    events_log.clear()
    native.DeepseekV4Model.forward(_make_target(encoder_only=False), ids, positions, None)
    assert events_log == []

    # On large encoder-only chunks, record at L18 and defer the drain to the
    # start of the next forward (even if the next chunk is below threshold).
    monkeypatch.setenv("VLLM_DS41_CED_BOUNDARY_SYNC", "8")
    events_log.clear()
    enc_target = _make_target(encoder_only=True)
    native.DeepseekV4Model.forward(
        enc_target,
        ids,
        positions,
        None,
        ced_indices=torch.tensor([0, 1]),
    )
    assert events_log == [("record", 0)]
    assert enc_target._ced_pending_encoder_event is True

    # Next forward (e.g. small <2048-token final chunk) drains before layer 0.
    enc_target._ced_encoder_only = False
    monkeypatch.setenv("VLLM_DS41_CED_BOUNDARY_SYNC", "16")
    events_log.clear()
    last_layer[0] = -1
    native.DeepseekV4Model.forward(enc_target, ids, positions, None)
    assert events_log == [("sync", -1)]
    assert enc_target._ced_pending_encoder_event is False
