# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill sequence parallelism: row layout, threshold and CPU collectives.

The collectives are simulated in one process, either by computing every
rank's contribution first or by running the ranks in lockstep threads.
"""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from spark_ds41.model import sp_prefill

WORLD_SIZES = (2, 3, 4)
# T mod 3 = 0, 1, 2 around the 4096-row prefill chunk, plus small edge cases.
TOKEN_COUNTS = (1, 2, 4, 7, 4095, 4096, 4097, 4098)


@pytest.mark.parametrize("world_size", WORLD_SIZES)
@pytest.mark.parametrize("num_tokens", TOKEN_COUNTS)
def test_row_layout_partitions_real_rows(world_size, num_tokens):
    layouts = [
        sp_prefill.SPRows(num_tokens, world_size, rank) for rank in range(world_size)
    ]
    padded = layouts[0].padded_rows
    local = layouts[0].local_rows
    assert padded % world_size == 0
    assert 0 <= padded - num_tokens < world_size
    assert local * world_size == padded
    covered = []
    for rank, layout in enumerate(layouts):
        assert (layout.padded_rows, layout.local_rows) == (padded, local)
        assert layout.start == rank * local
        assert 0 <= layout.real_rows <= local
        covered.extend(range(layout.start, layout.start + layout.real_rows))
        if layout.real_rows < local:
            # Only trailing ranks own padding, and nothing real follows it.
            assert all(later.real_rows == 0 for later in layouts[rank + 1 :])
    assert covered == list(range(num_tokens))
    assert sum(local - layout.real_rows for layout in layouts) == padded - num_tokens


@pytest.mark.parametrize("num_tokens", (4096, 4097, 4098))
def test_row_layout_for_the_prefill_chunk_at_tp3(num_tokens):
    last = sp_prefill.SPRows(num_tokens, 3, 2)
    assert last.padded_rows == 4098
    assert last.local_rows == 1366
    assert last.start == 2732
    assert last.real_rows == num_tokens - 2732


def test_plan_rows_threshold():
    assert sp_prefill.plan_rows(4096, 0, 3, 0) is None
    assert sp_prefill.plan_rows(4096, 2048, 1, 0) is None
    assert sp_prefill.plan_rows(2047, 2048, 3, 0) is None
    assert sp_prefill.plan_rows(2048, 2048, 3, 1) == sp_prefill.SPRows(2048, 3, 1)
    with pytest.raises(ValueError):
        sp_prefill.plan_rows(4096, 2048, 3, 3)


def _config(
    *,
    tp=3,
    capture=48,
    seqs=8,
    spec_tokens=5,
    boundary=False,
    hidden=5120,
):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            get_hidden_size=lambda: hidden, dtype=torch.bfloat16
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=capture),
        scheduler_config=SimpleNamespace(max_num_seqs=seqs),
        max_decode_rows=seqs * (1 + (spec_tokens or 0)),
        speculative_config=(
            None
            if spec_tokens is None
            else SimpleNamespace(num_speculative_tokens=spec_tokens)
        ),
        use_request_boundary_checkpoints=boundary,
    )


@pytest.mark.parametrize("world_size", WORLD_SIZES)
@pytest.mark.parametrize("limit", (1, 10_239, 10_240, 2 * 1024 * 1024, 2_088_960))
def test_rows_above_bytes_is_the_first_scattering_forward(world_size, limit):
    rows = sp_prefill.rows_above_bytes(limit, 10_240, world_size)
    for num_tokens in range(max(1, rows - 2 * world_size), rows + 2 * world_size):
        padded = sp_prefill.SPRows(num_tokens, world_size, 0).padded_rows
        assert (padded * 10_240 > limit) == (num_tokens >= rows), num_tokens


def test_resolve_min_rows_follows_the_one_shot_all_reduce(monkeypatch):
    # A 2 MiB RoCE all-reduce takes 204 rows of 5120 bf16; T = 205 pads to a
    # 207-row message at TP 3, the first one it refuses.
    monkeypatch.setattr(
        sp_prefill, "_prefill_sp_capacity_bytes", lambda: 2 * 1024 * 1024
    )
    assert sp_prefill.resolve_min_rows(_config()) == 205
    assert sp_prefill.resolve_min_rows(_config(tp=2)) == 205
    assert sp_prefill.resolve_min_rows(_config(hidden=4096)) == 256
    # The decode sizes still bound it from below.
    assert sp_prefill.resolve_min_rows(_config(capture=512)) == 513


def test_resolve_min_rows(monkeypatch):
    monkeypatch.setattr(sp_prefill, "_prefill_sp_capacity_bytes", lambda: 0)
    # Without a one-shot all-reduce every reduce-scatter scatters: SP starts
    # above the decode sizes, graphs and max_num_seqs * (1 + k).
    assert sp_prefill.resolve_min_rows(_config()) == 49
    assert sp_prefill.resolve_min_rows(_config(capture=512)) == 513
    assert sp_prefill.resolve_min_rows(_config(capture=None, spec_tokens=None)) == 9
    for disabled in (
        _config(tp=1),
        _config(boundary=True),
    ):
        assert sp_prefill.resolve_min_rows(disabled) == 0
    assert sp_prefill.resolve_min_rows(_config(), static_sequence_parallel=True) == 0


def _simulate_reduce_scatter(monkeypatch, layouts, contributions):
    """Install a reduce-scatter that returns each rank's slice of the sum."""
    total = sum(contributions)
    calls = iter(range(len(layouts)))

    def reduce_scatter(padded, dim):
        rank = next(calls)
        assert dim == 0 and padded is contributions[rank]
        return total.chunk(len(layouts))[rank].clone()

    monkeypatch.setattr(
        sp_prefill, "tensor_model_parallel_reduce_scatter", reduce_scatter
    )


@pytest.mark.parametrize("num_tokens", (9, 10, 11))
def test_reduce_scatter_then_gather_round_trips(monkeypatch, num_tokens):
    world = 3
    full = torch.arange(num_tokens * 2, dtype=torch.float32).reshape(num_tokens, 2)
    layouts = [sp_prefill.SPRows(num_tokens, world, rank) for rank in range(world)]
    # Partial sums whose exact total is `full`, as TP row-parallel outputs.
    contributions = []
    for layout, weight in zip(layouts, (1.0, 2.0, -2.0)):
        padded = layout.empty_padded((2,), torch.float32, torch.device("cpu"))
        assert padded.shape == (layout.padded_rows, 2)
        assert not padded[num_tokens:].any()
        padded[:num_tokens] = full * weight
        contributions.append(padded)
    _simulate_reduce_scatter(monkeypatch, layouts, contributions)
    local = [
        layout.reduce_scatter(padded) for layout, padded in zip(layouts, contributions)
    ]
    for layout, rows in zip(layouts, local):
        assert rows.shape == (layout.local_rows, 2)
        real = layout.real_rows
        torch.testing.assert_close(
            rows[:real], full[layout.start : layout.start + real], rtol=0, atol=0
        )
        assert not rows[real:].any()

    def all_gather(x, dim):
        assert dim == 0
        return torch.cat(local, dim=0)

    monkeypatch.setattr(sp_prefill, "tensor_model_parallel_all_gather", all_gather)
    for layout, rows in zip(layouts, local):
        torch.testing.assert_close(layout.gather(rows), full, rtol=0, atol=0)
    with pytest.raises(ValueError):
        layouts[0].gather(full)
    with pytest.raises(ValueError):
        layouts[0].reduce_scatter(torch.zeros(layouts[0].padded_rows + 1, 2))


def test_embedding_reduce_scatter_has_one_owner_per_token(monkeypatch):
    from vllm.model_executor.layers import vocab_parallel_embedding as embedding

    vocab, width, world = 12, 3, 3
    shard = vocab // world
    table = torch.arange(vocab * width, dtype=torch.float32).reshape(vocab, width)
    table += 1
    ids = torch.tensor([0, 11, 5, 4, 7, 3, 9])
    padded_rows = 9
    buffers = []

    def reduce_scatter(padded, dim):
        assert dim == 0
        buffers.append(padded.clone())
        return padded

    monkeypatch.setattr(
        embedding, "tensor_model_parallel_reduce_scatter", reduce_scatter
    )
    for rank in range(world):
        rows = table[rank * shard : (rank + 1) * shard]
        layer = SimpleNamespace(
            tp_size=world,
            parallel_group=None,
            use_fused_embedding=False,
            shard_indices=SimpleNamespace(
                org_vocab_start_index=rank * shard,
                org_vocab_end_index=(rank + 1) * shard,
                num_org_vocab_padding=0,
                added_vocab_start_index=vocab,
                added_vocab_end_index=vocab,
            ),
            quant_method=SimpleNamespace(
                embedding=lambda _, local_ids, rows=rows: rows[local_ids].clone()
            ),
        )
        embedding.VocabParallelEmbedding.forward_reduce_scatter(layer, ids, padded_rows)
    expected = torch.zeros(padded_rows, width)
    expected[: ids.numel()] = table[ids]
    torch.testing.assert_close(sum(buffers), expected, rtol=0, atol=0)
    with pytest.raises(ValueError):
        embedding.VocabParallelEmbedding.forward_reduce_scatter(layer, ids, 8)


@pytest.mark.parametrize("num_tokens", (9, 10, 11))
def test_local_slice_zero_pads_the_last_rank(num_tokens):
    full = torch.arange(num_tokens * 2, dtype=torch.float32).reshape(num_tokens, 2)
    full += 1
    for rank in range(3):
        layout = sp_prefill.SPRows(num_tokens, 3, rank)
        local = layout.local_slice(full)
        real = layout.real_rows
        assert local.shape == (layout.local_rows, 2)
        torch.testing.assert_close(
            local[:real], full[layout.start : layout.start + real], rtol=0, atol=0
        )
        assert not local[real:].any()
    with pytest.raises(ValueError):
        sp_prefill.SPRows(num_tokens, 3, 0).local_slice(full[1:])


def test_activate_scopes_the_rows():
    outer, inner = sp_prefill.SPRows(9, 3, 0), sp_prefill.SPRows(12, 3, 1)
    assert sp_prefill.current() is None
    with sp_prefill.activate(outer):
        assert sp_prefill.current() is outer
        with pytest.raises(RuntimeError), sp_prefill.activate(inner):
            assert sp_prefill.current() is inner
            raise RuntimeError
        assert sp_prefill.current() is outer
    assert sp_prefill.current() is None


def test_gather_many_groups_pynccl_or_falls_back(monkeypatch):
    layout = sp_prefill.SPRows(10, 3, 2)  # padded=12, local=4, real=2
    assert layout.gather_many() == ()

    a = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    b = torch.arange(12, dtype=torch.int64).reshape(4, 3)

    # Fallback path when pynccl is disabled or absent.
    monkeypatch.setattr(
        sp_prefill,
        "get_tp_group",
        lambda: SimpleNamespace(
            device_communicator=SimpleNamespace(pynccl_comm=None)
        ),
    )
    monkeypatch.setattr(
        sp_prefill,
        "tensor_model_parallel_all_gather",
        lambda x, dim: x.repeat(3, 1),
    )
    out_a, out_b = layout.gather_many(a, b, padded_rows=(64,))
    assert out_a.shape == (64, 2)
    torch.testing.assert_close(out_a[:10], a.repeat(3, 1)[:10], rtol=0, atol=0)
    assert out_b.shape == (10, 3)
    torch.testing.assert_close(out_b, b.repeat(3, 1)[:10], rtol=0, atol=0)

    # Grouped PyNCCL path.
    events = []

    class _Comm:
        disabled = False

        def group_start(self):
            events.append("group_start")

        def all_gather(self, full, local):
            events.append(("all_gather", tuple(full.shape), tuple(local.shape)))
            full.copy_(local.repeat(3, *([1] * (local.ndim - 1))))

        def group_end(self):
            events.append("group_end")

    monkeypatch.setattr(sp_prefill, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(
        sp_prefill,
        "get_tp_group",
        lambda: SimpleNamespace(
            device_communicator=SimpleNamespace(pynccl_comm=_Comm())
        ),
    )
    out_a2, out_b2 = layout.gather_many(a, b, padded_rows=(64,))
    assert events == [
        "group_start",
        ("all_gather", (12, 2), (4, 2)),
        ("all_gather", (12, 3), (4, 3)),
        "group_end",
    ]
    assert out_a2.shape == (64, 2)
    torch.testing.assert_close(out_a2[:10], out_a[:10], rtol=0, atol=0)
    torch.testing.assert_close(out_b2, out_b, rtol=0, atol=0)
    with pytest.raises(ValueError):
        layout.gather_many(torch.zeros(3, 2))


@pytest.mark.parametrize(
    "num_tokens,expected_q_rows", [(10, 64), (70, 128), (131, 131)]
)
def test_gather_mxfp8_gathers_cast_and_extra_tensors(
    monkeypatch, num_tokens, expected_q_rows
):
    from spark_ds41.tilelang.linear import MXFP8Rows

    world = 3
    layouts = [sp_prefill.SPRows(num_tokens, world, rank) for rank in range(world)]
    local = layouts[0].local_rows
    local_q = max(local, 128)
    full_vals = torch.arange(layouts[0].padded_rows * 64, dtype=torch.uint8).reshape(
        layouts[0].padded_rows, 64
    )
    full_scales = torch.arange(layouts[0].padded_rows * 2, dtype=torch.uint8).reshape(
        layouts[0].padded_rows, 2
    )
    full_weights = torch.arange(
        layouts[0].padded_rows * 6, dtype=torch.float32
    ).reshape(layouts[0].padded_rows, 6)
    full_ids = torch.arange(layouts[0].padded_rows * 6, dtype=torch.int64).reshape(
        layouts[0].padded_rows, 6
    )

    rank_0 = layouts[0]
    vals_0 = torch.zeros((local_q, 64), dtype=torch.uint8)
    scales_0 = torch.zeros((local_q, 2), dtype=torch.uint8)
    vals_0[:local] = full_vals[:local]
    scales_0[:local] = full_scales[:local]
    x_q = MXFP8Rows(
        rows=torch.empty((local, 64), dtype=torch.bfloat16),
        values=vals_0,
        scales=scales_0,
    )

    calls = []

    def fake_gather_many(self, *tensors, padded_rows=()):
        calls.append((len(tensors), padded_rows))
        sources = (full_vals, full_scales, full_weights, full_ids)[: len(tensors)]
        outs = []
        for idx, (t, src) in enumerate(zip(tensors, sources)):
            assert t.shape[0] == local
            rows = padded_rows[idx] if idx < len(padded_rows) else self.num_tokens
            if rows > self.num_tokens:
                buf = src.new_zeros((rows, *src.shape[1:]))
                buf[: self.num_tokens] = src[: self.num_tokens]
                outs.append(buf)
            else:
                outs.append(src[: self.num_tokens])
        return tuple(outs)

    monkeypatch.setattr(sp_prefill.SPRows, "gather_many", fake_gather_many)
    gathered_q, weights, ids = rank_0.gather_mxfp8(
        x_q, full_weights[:local], full_ids[:local]
    )
    assert calls == [(4, (expected_q_rows, expected_q_rows))]
    assert gathered_q.rows.shape == (num_tokens, 64)
    assert gathered_q.rows.dtype == torch.bfloat16
    assert gathered_q.values.shape == (expected_q_rows, 64)
    assert gathered_q.scales.shape == (expected_q_rows, 2)
    torch.testing.assert_close(
        gathered_q.values[:num_tokens], full_vals[:num_tokens], rtol=0, atol=0
    )
    torch.testing.assert_close(
        gathered_q.scales[:num_tokens], full_scales[:num_tokens], rtol=0, atol=0
    )
    if expected_q_rows > num_tokens:
        assert not gathered_q.values[num_tokens:].any()
        assert not gathered_q.scales[num_tokens:].any()
    torch.testing.assert_close(weights, full_weights[:num_tokens], rtol=0, atol=0)
    torch.testing.assert_close(ids, full_ids[:num_tokens], rtol=0, atol=0)
    with pytest.raises(ValueError):
        rank_0.gather_mxfp8(
            MXFP8Rows(
                rows=torch.empty((local + 1, 64), dtype=torch.bfloat16),
                values=vals_0,
                scales=scales_0,
            )
        )


def test_sp_moe_inputs_routes_local_rows_and_skips_duplicate_cast():
    from spark_ds41.model import kernels
    from spark_ds41.tilelang.linear import MXFP8Rows, provided_mxfp8
    from spark_ds41.tilelang.router import provided_routes

    layout = sp_prefill.SPRows(10, 3, 0)  # local_rows = 4
    x = torch.randn(4, 64, dtype=torch.bfloat16)
    x_q = MXFP8Rows(
        rows=x,
        values=torch.ones((128, 64), dtype=torch.uint8),
        scales=torch.ones((128, 2), dtype=torch.uint8),
    )
    input_ids = torch.arange(10, dtype=torch.int64)
    local_w = torch.ones((4, 6), dtype=torch.float32)
    local_ids = torch.zeros((4, 6), dtype=torch.int64)
    full_q = MXFP8Rows(
        rows=torch.empty((10, 64), dtype=torch.bfloat16),
        values=torch.ones((128, 64), dtype=torch.uint8),
        scales=torch.ones((128, 2), dtype=torch.uint8),
    )
    full_w = torch.ones((10, 6), dtype=torch.float32)
    full_ids = torch.zeros((10, 6), dtype=torch.int64)
    seen = []

    class _FakeSPRows:
        def gather(self, _):
            raise AssertionError("BF16 gather should not run when x_q is present")

        def gather_mxfp8(self, q, *extra):
            seen.append(("gather_mxfp8", q is x_q, len(extra)))
            return (full_q, full_w, full_ids) if extra else (full_q,)

    fake_sp_rows = _FakeSPRows()

    def route_local(local_x, sp_rows, *, input_ids=None):
        seen.append(("route_local", local_x is x, sp_rows is fake_sp_rows, input_ids))
        return local_w, local_ids

    ffn = SimpleNamespace(
        experts=SimpleNamespace(router=SimpleNamespace(route_local=route_local))
    )
    with kernels.sp_moe_inputs(fake_sp_rows, x, x_q, ffn, input_ids) as rows:
        assert rows is full_q.rows
        assert provided_mxfp8(rows) is full_q
        assert provided_routes(rows) == (full_w, full_ids)
    with pytest.raises(RuntimeError):
        provided_mxfp8(full_q.rows)
    assert provided_routes(full_q.rows) is None
    assert seen == [
        ("route_local", True, True, input_ids),
        ("gather_mxfp8", True, 2),
    ]

    # Neither missing input is a request for an alternate execution path.
    with pytest.raises(ValueError, match="producer-provided MXFP8"):
        with kernels.sp_moe_inputs(fake_sp_rows, x, None, ffn, input_ids):
            pytest.fail("missing cast entered the MoE body")
    ffn_no_router = SimpleNamespace(experts=SimpleNamespace(router=object()))
    with pytest.raises(ValueError, match="router with route_local"):
        with kernels.sp_moe_inputs(fake_sp_rows, x, x_q, ffn_no_router, input_ids):
            pytest.fail("missing router entered the MoE body")


def test_moe_reduce_scatter_sums_shared_and_routed_before_the_scatter(monkeypatch):
    from vllm.model_executor.layers.fused_moe.runner import moe_runner

    events = []

    def reduce_scatter(states, dim):
        events.append(("reduce_scatter", states.clone(), dim))
        return states.chunk(3)[1]

    monkeypatch.setattr(
        moe_runner, "tensor_model_parallel_reduce_scatter", reduce_scatter
    )
    runner = SimpleNamespace(
        moe_config=SimpleNamespace(
            is_sequence_parallel=False,
            skip_final_all_reduce=False,
            in_dtype=torch.float32,
            tp_size=3,
        ),
        router=object(),
        _l2_prefetch_pre_reduce_hook=lambda rows: events.append(("hook", rows)),
    )
    shared = torch.arange(20, dtype=torch.float32).reshape(10, 2)
    fused = torch.full((10, 2), 0.5)
    output = moe_runner.MoERunner._reduce_scatter_final_output(
        runner, shared, fused, 12, None, False
    )
    assert events[0] == ("hook", 10)
    _, states, dim = events[1]
    assert dim == 0 and states.shape == (12, 2)
    torch.testing.assert_close(states[:10], shared + fused, rtol=0, atol=0)
    assert not states[10:].any()
    torch.testing.assert_close(output, states[4:8], rtol=0, atol=0)
    with pytest.raises(NotImplementedError):
        moe_runner.MoERunner._reduce_scatter_final_output(
            runner, shared, fused, 12, None, True
        )


def _hook_runner(events):
    """A runner's attributes for ``_reduce_scatter_final_output`` with the model's
    reduce-scatter hook installed (it records its call and fires ``then``)."""

    def reduce(write, rows, padded_rows, row_shape, dtype, device, then):
        events.append(("reduce", write, rows, padded_rows, tuple(row_shape), dtype))
        then()
        return "parts"

    return dict(
        moe_config=SimpleNamespace(
            is_sequence_parallel=False,
            skip_final_all_reduce=False,
            in_dtype=torch.bfloat16,
            tp_size=3,
        ),
        router=object(),
        _l2_prefetch_pre_reduce_hook=lambda rows: events.append(("hook", rows)),
        _sp_project_reduce_scatter_hook=reduce,
    )


def test_moe_reduce_scatter_hook_writes_with_the_deferred_combine():
    """The model's hook gets the experts' deferred combine as its writer, and
    nothing reads the unwritten output; without a deferred combine it refuses."""
    from vllm.model_executor.layers.fused_moe.runner import moe_runner

    events = []
    runner = SimpleNamespace(**_hook_runner(events))
    unwritten = torch.empty((10, 2), dtype=torch.bfloat16)

    def combine(start, stop, out):
        raise AssertionError("only the hook calls the combine")

    output = moe_runner.MoERunner._reduce_scatter_final_output(
        runner, None, unwritten, 12, None, False, combine
    )
    assert output == "parts"
    assert events == [
        ("reduce", combine, 10, 12, (2,), torch.bfloat16),
        ("hook", 10),
    ]
    with pytest.raises(NotImplementedError):
        moe_runner.MoERunner._reduce_scatter_final_output(
            runner, None, unwritten, 12, None, False
        )


def test_moe_runner_defers_a_folded_combine_to_the_hook(monkeypatch):
    """A folded SP forward with the hook installed asks the experts to defer their
    combine inside the MoE op, hands that combine to the hook, and resets the
    experts' call state after the op; without the hook nothing is deferred."""
    from vllm.model_executor.layers.fused_moe.runner import moe_runner

    monkeypatch.setattr(
        moe_runner, "tensor_model_parallel_reduce_scatter", lambda states, dim: "rs"
    )
    runner_cls = moe_runner.MoERunner
    events = []
    experts = SimpleNamespace(
        fold_shared=False, combine_addend=None, defer_combine=False,
        deferred_combine=None,
    )  # fmt: skip
    seen = []

    def combine(start, stop, out):
        raise AssertionError("only the hook calls the combine")

    def entry(hidden, logits, shared_in, ids, name, unpadded, dtype=None):
        seen.append((experts.fold_shared, experts.defer_combine))
        if experts.defer_combine:
            experts.deferred_combine = combine
        experts.combine_addend = "shared rows"
        return torch.zeros_like(hidden), torch.empty_like(hidden)

    class Runner:
        forward = runner_cls.forward
        apply_routed_input_transform = runner_cls.apply_routed_input_transform
        _maybe_pad_hidden_states = runner_cls._maybe_pad_hidden_states
        _maybe_reduce_routed_output_before_transform = (
            runner_cls._maybe_reduce_routed_output_before_transform
        )
        _maybe_reduce_shared_expert_output = (
            runner_cls._maybe_reduce_shared_expert_output
        )
        _maybe_apply_routed_scale_to_output = (
            runner_cls._maybe_apply_routed_scale_to_output
        )
        _maybe_add_zero_expert_output = runner_cls._maybe_add_zero_expert_output
        apply_routed_output_transform = runner_cls.apply_routed_output_transform
        _reduce_scatter_final_output = runner_cls._reduce_scatter_final_output

    runner = Runner()
    for name, value in _hook_runner(events).items():
        setattr(runner, name, value)
    runner.moe_config.hidden_dim = 2
    runner.routed_input_transform = runner.routed_output_transform = None
    runner.routed_scaling_factor = 1.0
    runner._shared_experts = object()
    runner._quant_method = SimpleNamespace(
        skip_forward_padding=True, has_unpadded_output=False, output_dtype=None
    )
    runner._fused_output_is_reduced = False
    runner._shared_output_fold = lambda shared_in: experts
    runner._forward_entry = entry
    runner._encode_layer_name = lambda: "layer"
    hidden = torch.ones((10, 2), dtype=torch.bfloat16)
    assert runner.forward(hidden, hidden, reduce_scatter_rows=12) == "parts"
    assert seen == [(True, True)]
    assert events == [
        ("reduce", combine, 10, 12, (2,), torch.bfloat16),
        ("hook", 10),
    ]
    assert vars(experts) == dict(
        fold_shared=False, combine_addend=None, defer_combine=False,
        deferred_combine=None,
    )  # fmt: skip
    del runner._sp_project_reduce_scatter_hook
    assert runner.forward(hidden, hidden, reduce_scatter_rows=12) == "rs"
    assert seen[-1] == (True, False)


def test_tilelang_experts_defer_only_a_folded_combine(monkeypatch):
    """With ``defer_combine`` the TileLang experts run their plan without an output
    (everything but the combine), leave ``output`` unwritten and keep the plan's
    deferred combine; an unfolded call is never deferred."""
    from spark_ds41.tilelang import moe_experts as tilelang_experts
    from spark_ds41.tilelang.moe_experts import TileLangExperts

    # The tokens' cast comes from the mHC entry; the stand-in plan reads none.
    monkeypatch.setattr(tilelang_experts, "_provided_mxfp8", lambda rows: rows)
    runs = []

    def run(x, ids, weights, gemm_weights, out, workspace, shared, **_kwargs):
        runs.append((out, shared))
        return "combine" if out is None else out

    experts = SimpleNamespace(
        _plan=SimpleNamespace(run=run),
        _tails=(None, None),
        _bases=(None, None),
        _codes_2bit=(None, None),
        _narrow=(None, None),
        w1_scale=None,
        w2_scale=None,
        fold_shared=True,
        combine_addend="shared rows",
        defer_combine=True,
        deferred_combine=None,
    )
    output = torch.full((4, 2), float("nan"), dtype=torch.bfloat16)
    call = dict(
        output=output,
        hidden_states=torch.zeros((4, 2), dtype=torch.bfloat16),
        w1=None,
        w2=None,
        topk_weights=torch.zeros((4, 6)),
        topk_ids=torch.zeros((4, 6), dtype=torch.int32),
        activation=None,
        global_num_experts=32,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=None,
        workspace2=torch.zeros(16, dtype=torch.bfloat16),
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )
    TileLangExperts.apply(experts, **call)
    assert runs == [(None, "shared rows")]
    assert experts.deferred_combine == "combine"
    assert output.isnan().all()
    experts.defer_combine, experts.deferred_combine = False, None
    TileLangExperts.apply(experts, **call)
    assert runs[-1] == (output, "shared rows") and experts.deferred_combine is None
    experts.fold_shared, experts.defer_combine = False, True
    with pytest.raises(AssertionError):
        TileLangExperts.apply(experts, **call)


def test_engram_gates_only_the_real_local_rows(monkeypatch):
    # The gate is TileLang's.
    pytest.importorskip("tilelang")
    from spark_ds41.model import engram as engram_ops
    from spark_ds41.tilelang import columns
    from spark_ds41.tilelang import engram as tl_engram
    from spark_ds41.tilelang.engram_hash import IMAGE_SENTINEL

    tokens, streams, width = 10, 2, 4

    def gate(state, kv, norm_weights, token_ids, out, eps, hc_mult):
        assert kv.shape[0] == state.shape[0] == out.shape[0]
        assert token_ids.shape == (state.shape[0],)
        text = (token_ids != IMAGE_SENTINEL)[:, None]
        return out.copy_(state + kv[:, : state.shape[1]] * text)

    # The TileLang gate and pass-through copy, stubbed as torch.
    monkeypatch.setattr(tl_engram, "engram_gate", gate)
    monkeypatch.setattr(columns, "copy_columns", lambda src, dst: dst.copy_(src))
    monkeypatch.setattr(engram_ops, "tensor_model_parallel_all_reduce", lambda x: x)
    staged = torch.randn(tokens, 6)
    engram = SimpleNamespace(
        embed_tokens=SimpleNamespace(table_memory="device", columns=None),
        overlap_epochs=None,
        staged_rows=staged,
        wkv=lambda rows: rows.repeat(1, 2),
        l2_prefetch_after_projection=None,
        norm_weights=None,
        eps=1e-6,
        hc_mult=streams,
    )
    hidden = torch.randn(tokens, streams, width)
    hash_ids = torch.zeros(tokens, 24, dtype=torch.int64)
    token_ids = torch.where(torch.arange(tokens) % 3 != 1, 7, IMAGE_SENTINEL)
    full = engram_ops.Engram.forward(engram, hidden, hash_ids, token_ids)
    for rank in range(3):
        layout = sp_prefill.SPRows(tokens, 3, rank)
        local = layout.local_slice(hidden)
        output = engram_ops.Engram.forward(
            engram, local, hash_ids, token_ids, sp_rows=layout
        )
        real = layout.real_rows
        assert output.shape == local.shape
        torch.testing.assert_close(
            output[:real], full[layout.start : layout.start + real], rtol=0, atol=0
        )
        torch.testing.assert_close(output[real:], local[real:], rtol=0, atol=0)


# --- Whole-model dataflow on lockstep CPU ranks -----------------------------

# Rank shares of every TP partial sum; the shares sum to one.
_SHARES = (0.5, 0.25, 0.25)


class _World:
    """Lockstep all-gather and reduce-scatter for ranks run in threads."""

    def __init__(self, size):
        self.size = size
        self.barrier = threading.Barrier(size, timeout=60)
        self.slots = [None] * size
        self.local = threading.local()

    @property
    def rank(self):
        return self.local.rank

    def _exchange(self, x):
        self.slots[self.rank] = x
        self.barrier.wait()
        values = list(self.slots)
        self.barrier.wait()
        return values

    def all_gather(self, x, dim):
        assert dim == 0
        return torch.cat(self._exchange(x), dim=0)

    def reduce_scatter(self, x, dim):
        assert dim == 0
        return sum(self._exchange(x)).chunk(self.size)[self.rank].clone()

    def run(self, fn):
        def rank_main(rank):
            self.local.rank = rank
            return fn(rank)

        with ThreadPoolExecutor(self.size) as pool:
            futures = [pool.submit(rank_main, rank) for rank in range(self.size)]
            return [future.result() for future in futures]


class _Mix:
    """Row-wise stand-in for the native mHC kernels."""

    def collapse(self, hidden, mix=None):
        if mix is None:
            return hidden.mean(dim=1)
        return (hidden * mix[:, :, None]).sum(dim=1)

    def post(self, x, residual, post, comb):
        return residual + x[:, None, :] * 0.25

    def pre(self, residual, fn, scale, base, norm, pre, **previous):
        if previous.get("previous_output") is not None:
            residual = self.post(previous["previous_output"], residual, None, None)
        if residual.ndim == 2:
            residual = residual[:, None, :].expand(-1, 4, -1).clone()
        rows = residual.shape[0]
        mix = residual.new_zeros((rows, 4))
        mix[:, 0] = 0.75
        mix[:, 1] = 0.25
        normalized = residual[:, 0, :] * 0.5 + residual[:, 1, :] * 0.5
        return (
            residual,
            residual.new_full((rows, 4), 0.25),
            torch.eye(4).expand(rows, 4, 4),
            normalized,
            mix,
            self.cast_rows(normalized),
        )

    def post_pre(self, x, residual, post, comb, fn, scale, base, norm, pre):
        return self.pre(self.post(x, residual, post, comb), fn, scale, base, norm, pre)

    def cast_rows(self, rows):
        from spark_ds41.tilelang.linear import MXFP8Rows

        # The CPU projections read real-valued rows. Carry the same cast
        # interface as mHC; actual packed-byte math has separate kernel tests.
        return MXFP8Rows(
            rows,
            torch.zeros_like(rows, dtype=torch.uint8),
            torch.zeros((rows.shape[0], 1), dtype=torch.uint8),
        )


def _simulated_mxfp8_gather(layout, x_q, *extra):
    # Match the grouped cast-and-route gather contract, while CPU stand-in
    # projections consume the gathered real-valued rows instead of GPU bytes.
    rows, *gathered = layout.gather_many(x_q.rows, *extra)
    return (_Mix().cast_rows(rows), *gathered)


def _cpu_route_local(x, layout, *, input_ids=None):
    return (
        torch.ones((x.shape[0], 1), dtype=torch.float32),
        torch.zeros((x.shape[0], 1), dtype=torch.int64),
    )


def _partial(world, rows, result):
    """This rank's zero-padded TP share of ``result``, reduce-scattered."""
    padded = result.new_zeros((rows, *result.shape[1:]))
    padded[: result.shape[0]] = result * _SHARES[world.rank]
    return world.reduce_scatter(padded, 0)


class _Attention(nn.Module):
    """Honors the SP contract of DeepseekV4Attention._forward."""

    def __init__(self, index, world, local_rows):
        super().__init__()
        self.index, self.world, self.local_rows = index, world, local_rows

    def forward(self, positions, hidden, scaling):
        rows = sp_prefill.current()
        if rows is not None:
            self.local_rows.append(hidden.shape[0])
            hidden = rows.gather(hidden)
        # The cross-row term shows whether attention saw every row.
        result = (
            hidden * 0.5
            + hidden.mean(dim=0)
            + positions[:, None].float() * 0.01
            + self.index
        )
        if rows is None:
            return result
        return _partial(self.world, rows.padded_rows, result)


class _Experts(nn.Module):
    def __init__(self, world):
        super().__init__()
        self.world = world
        self.experts = SimpleNamespace(
            router=SimpleNamespace(route_local=_cpu_route_local)
        )

    def forward(self, hidden, ids, *, reduce_scatter_rows=None):
        result = hidden * 0.25 + hidden.sum(dim=0) * 0.01 + ids[:, None].float() * 0.02
        if reduce_scatter_rows is None:
            return result
        return _partial(self.world, reduce_scatter_rows, result)


class _Layer(nn.Module):
    def __init__(self, index, world, local_rows):
        super().__init__()
        self.engram = None
        self.hc_mult = 4
        self.mhc = _Mix()
        self.attn = _Attention(index, world, local_rows)
        self.ffn = _Experts(world)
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

    def forward(self, *args, **kwargs):
        from spark_ds41.model import model as native

        return native.DeepseekV4DecoderLayer.forward(self, *args, **kwargs)


class _Embedding:
    """Vocabulary-parallel embedding: rank r owns ids with id % N == r."""

    def __init__(self, table, world):
        self.table, self.world = table, world
        self.tp_size = world.size

    def forward_reduce_scatter(self, ids, padded_rows):
        owned = (ids % self.world.size == self.world.rank)[:, None]
        padded = self.table.new_zeros((padded_rows, self.table.shape[1]))
        padded[: ids.numel()] = self.table[ids] * owned
        return self.world.reduce_scatter(padded, 0)


@pytest.mark.parametrize("num_tokens", (9, 10, 11))
@pytest.mark.parametrize("use_embeds", (False, True))
def test_model_forward_matches_full_rows(monkeypatch, num_tokens, use_embeds):
    from spark_ds41.model import model as native

    monkeypatch.setattr(
        sp_prefill.SPRows, "gather_mxfp8", _simulated_mxfp8_gather
    )
    world = _World(3)
    monkeypatch.setattr(native, "get_tensor_model_parallel_world_size", lambda: 3)
    monkeypatch.setattr(native, "get_tensor_model_parallel_rank", lambda: world.rank)
    monkeypatch.setattr(native.l2_prefetch, "ENABLED", False)
    monkeypatch.setattr(
        sp_prefill, "tensor_model_parallel_all_gather", world.all_gather
    )
    monkeypatch.setattr(
        sp_prefill, "tensor_model_parallel_reduce_scatter", world.reduce_scatter
    )
    # Float64 keeps the reordered TP partial sums well inside the tolerance.
    table = torch.randn(16, 2, dtype=torch.float64)
    ids = (torch.arange(num_tokens) * 7) % 16
    positions = torch.arange(100, 100 + num_tokens)

    def run(min_rows, local_rows):
        target = SimpleNamespace(
            embed_input_ids=lambda input_ids: table[input_ids],
            embed_tokens=_Embedding(table, world),
            prefill_sp_min_rows=min_rows,
            prefill_sp_unreduced=False,
            disk_engram=False,
            engram_hash=None,
            start_layer=0,
            end_layer=3,
            ced_decoder_start=None,
            layers=nn.ModuleList(_Layer(i, world, local_rows) for i in range(3)),
            aux_hidden_state_layers={2, 3},
            # L2 prefetch is on by default on SM121; its plans are built.
            _l2pf_ready=True,
            # The sink detector's column buffer: none, the detector is off here.
            _sink_columns=None,
            # Graph output buffers: none, nothing is captured here.
            _graph_out=lambda index, rows: None,
            # GLP steering: none, unset here.
            glp=None,
            norm=lambda hidden: hidden * 2,
        )
        output, aux = native.DeepseekV4Model.forward(
            target,
            ids,
            positions,
            None,
            inputs_embeds=table[ids] if use_embeds else None,
        )
        return output, aux

    expected, expected_aux = run(0, [])
    local_rows = [[] for _ in range(3)]
    results = world.run(lambda rank: run(4, local_rows[rank]))
    layout = sp_prefill.SPRows(num_tokens, 3, 0)
    for rank, (output, aux) in enumerate(results):
        # Attention received only this rank's rows in every layer.
        assert local_rows[rank] == [layout.local_rows] * 3
        torch.testing.assert_close(output, expected, rtol=1e-9, atol=1e-9)
        assert len(aux) == len(expected_aux) == 2
        for actual, value in zip(aux, expected_aux):
            torch.testing.assert_close(actual, value, rtol=1e-9, atol=1e-9)


def test_overlap_halves_keep_mhc_chunks_whole():
    from spark_ds41.model import kernels
    from spark_ds41.tilelang import mhc

    chunk = mhc._L2_CHUNK_ROWS
    assert kernels._MHC_CHUNK_ROWS == chunk
    launches = lambda rows: -(-rows // chunk)
    for local in range(2048, 9217, chunk):
        qa = kernels.ab_ffn_split(local)
        assert launches(qa) + launches(local - qa) == launches(local), local
        # Half A still does the larger share, and Half B enough to hide AG(A).
        assert local - qa <= qa <= 2 * (local - qa), local
    assert kernels.ab_ffn_split(4096) == 2560
    assert kernels.ab_ffn_split(4608) == 3072
    # A prompt's last chunk is rarely a whole number of chunks: as before.
    assert kernels.ab_ffn_split(4032) == 2304
    assert kernels.ab_ffn_split(3977) == 2304
    assert kernels.ab_ffn_split(1024) == 512


class _LoadedVector:
    """A loaded GLP vector: every layer, and the attention write too."""

    steer_attn_enabled = True
    layers = (0, 1, 2)

    def __init__(self, step_active):
        self.step_active = step_active
        self.steered = []

    def step_rows(self, num_tokens):
        return torch.zeros(num_tokens, dtype=torch.int32)

    def steer_attn(self, layer, hidden_states, rows):
        self.steered.append(("attn", layer))

    def steer(self, layer, hidden_states, residual, post_mix, res_mix, rows):
        self.steered.append(("fold", layer))


@pytest.mark.parametrize("step_active", (False, True))
def test_a_loaded_vector_costs_an_unsteered_prefill_nothing(monkeypatch, step_active):
    """The half-A/half-B overlap asks whether the step steers, not whether a vector
    is loaded, and an unsteered step never reads the layers' writes for steering."""
    from spark_ds41.model import model as native

    monkeypatch.setattr(sp_prefill.SPRows, "gather_mxfp8", _simulated_mxfp8_gather)
    world = _World(3)
    monkeypatch.setattr(native, "get_tensor_model_parallel_world_size", lambda: 3)
    monkeypatch.setattr(native, "get_tensor_model_parallel_rank", lambda: world.rank)
    monkeypatch.setattr(native.l2_prefetch, "ENABLED", False)
    monkeypatch.setattr(
        sp_prefill, "tensor_model_parallel_all_gather", world.all_gather
    )
    monkeypatch.setattr(
        sp_prefill, "tensor_model_parallel_reduce_scatter", world.reduce_scatter
    )
    # Asked only when nothing else rules the overlap out; False keeps this CPU
    # model on the path it can run.
    asked = [0, 0, 0]

    def can_overlap(sp_rows, mhc, ffn, residual):
        asked[sp_rows.rank] += 1
        return False

    monkeypatch.setattr(native.kernels, "can_ab_ffn_sp", can_overlap)
    table = torch.randn(16, 2, dtype=torch.float64)
    ids = (torch.arange(11) * 7) % 16
    positions = torch.arange(100, 111)

    def run(vector):
        target = SimpleNamespace(
            embed_input_ids=lambda input_ids: table[input_ids],
            embed_tokens=_Embedding(table, world),
            prefill_sp_min_rows=4,
            prefill_sp_unreduced=False,
            disk_engram=False,
            engram_hash=None,
            start_layer=0,
            end_layer=3,
            ced_decoder_start=None,
            layers=nn.ModuleList(_Layer(i, world, []) for i in range(3)),
            aux_hidden_state_layers=set(),
            _l2pf_ready=True,
            _sink_columns=None,
            _graph_out=lambda index, rows: None,
            glp=vector,
            norm=lambda hidden: hidden * 2,
        )
        return native.DeepseekV4Model.forward(target, ids, positions, None)

    expected = world.run(lambda rank: run(None))
    assert asked == [3, 3, 3]
    asked[:] = [0, 0, 0]
    vectors = [_LoadedVector(step_active) for _ in range(3)]
    actual = world.run(lambda rank: run(vectors[rank]))
    assert asked == ([0, 0, 0] if step_active else [3, 3, 3])
    steered = [(kind, layer) for layer in range(3) for kind in ("attn", "fold")]
    for vector in vectors:
        assert vector.steered == (steered if step_active else [])
    for output, reference in zip(actual, expected):
        torch.testing.assert_close(output, reference, rtol=0, atol=0)


def test_dspark_fused_greedy_enabled_at_every_tp_size(monkeypatch):
    from spark_ds41.model import dspark

    monkeypatch.setattr(dspark, "get_tensor_model_parallel_world_size", lambda: 1)
    assert dspark._vocab_parallel_greedy()
    monkeypatch.setattr(dspark, "get_tensor_model_parallel_world_size", lambda: 4)
    assert dspark._vocab_parallel_greedy()
    assert not hasattr(dspark, "_use_sequence_parallel")


def test_model_forward_sp_sink_columns_with_rank_order_parts(monkeypatch):
    from spark_ds41.model import model as native
    from spark_ds41.tilelang.collectives import RankOrderParts

    monkeypatch.setattr(
        sp_prefill.SPRows, "gather_mxfp8", _simulated_mxfp8_gather
    )
    world = _World(3)
    monkeypatch.setattr(native, "get_tensor_model_parallel_world_size", lambda: 3)
    monkeypatch.setattr(native, "get_tensor_model_parallel_rank", lambda: world.rank)
    monkeypatch.setattr(native.l2_prefetch, "ENABLED", False)
    monkeypatch.setattr(
        sp_prefill, "tensor_model_parallel_all_gather", world.all_gather
    )
    monkeypatch.setattr(
        sp_prefill, "tensor_model_parallel_reduce_scatter", world.reduce_scatter
    )
    table = torch.randn(16, 2, dtype=torch.float32)
    ids = torch.arange(9)

    def run(_rank):
        layers = nn.ModuleList(_Layer(i, world, []) for i in range(2))
        orig_ffn = layers[-1].ffn.forward
        layers[-1].ffn.forward = lambda hidden, i, **kw: RankOrderParts(
            orig_ffn(hidden, i, **kw).unsqueeze(0)
        )

        def post_collapse_norm(
            x, residual, post, comb, pre, weight, eps, *, columns=None, column=0, out=None
        ):
            if isinstance(x, RankOrderParts):
                x = x.packed.sum(dim=0)
            recon = layers[-1].mhc.post(x, residual, post, comb)
            if columns is not None:
                columns.copy_(recon[:, :, column].float())
            return layers[-1].mhc.collapse(recon, pre) * 2

        layers[-1].mhc.post_collapse_norm = post_collapse_norm
        sink = torch.zeros((16, 4), dtype=torch.float32)
        target = SimpleNamespace(
            embed_input_ids=lambda input_ids: table[input_ids],
            embed_tokens=_Embedding(table, world),
            prefill_sp_min_rows=4,
            prefill_sp_unreduced=False,
            disk_engram=False,
            engram_hash=None,
            start_layer=0,
            end_layer=2,
            ced_decoder_start=None,
            layers=layers,
            aux_hidden_state_layers=set(),
            _l2pf_ready=True,
            _sink_columns=sink,
            _sink_column=0,
            hc_mult=4,
            rms_norm_eps=1e-6,
            _graph_out=lambda index, rows: None,
            glp=None,
            norm=SimpleNamespace(weight=torch.ones(2)),
        )
        out = native.DeepseekV4Model.forward(target, ids, ids, None)
        return out, sink[:9].clone()

    results = world.run(run)
    for out, sink in results:
        assert out.shape == (9, 2)
        assert sink.abs().sum() > 0



def test_engram_slices():
    assert sp_prefill.engram_slices(2048) == 1
    assert sp_prefill.engram_slices(6143) == 1
    assert sp_prefill.engram_slices(6144) == 2
    assert sp_prefill.engram_slices(8192) == 2
    assert sp_prefill.engram_slices(16384) == 2


class _RowExchangeFabric:
    """Lockstep multi-rank PyNcclCommunicator harness for CPU threads."""

    def __init__(self, world: int):
        import collections

        self.world = world
        self.barrier = threading.Barrier(world, timeout=30)
        self.ops: list[list] = [[] for _ in range(world)]
        self.pairs: set[frozenset] = set()
        self._collections = collections

    def comm(self, rank: int, events: list | None = None):
        from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

        comm = PyNcclCommunicator.__new__(PyNcclCommunicator)
        comm.disabled, comm.world_size, comm.rank = False, self.world, rank
        comm.group_start = lambda: None
        comm.send = lambda t, peer, stream: self.ops[rank].append(("send", peer, t))
        comm.recv = lambda t, peer, stream: self.ops[rank].append(("recv", peer, t))
        comm.group_end = lambda: self._end(rank)
        orig_a2a = comm.all_to_all_rows

        def tracked_a2a(output, input_, rows, stream=None, *, copy_self=True):
            assert not copy_self, "project_exchange_rows must pass copy_self=False"
            lo = output.storage_offset() // output.stride(1)
            hi = lo + output.shape[1]
            if events is not None:
                events.append(("exchange", lo, hi))
            return orig_a2a(output, input_, rows, stream=stream or object(), copy_self=copy_self)

        comm.all_to_all_rows = tracked_a2a
        return comm

    def _end(self, rank: int) -> None:
        self.barrier.wait()
        if rank == 0:
            sends = self._collections.defaultdict(self._collections.deque)
            for source, ops in enumerate(self.ops):
                for kind, peer, tensor in ops:
                    if kind == "send":
                        sends[(source, peer)].append(tensor.clone())
            for destination, ops in enumerate(self.ops):
                for kind, peer, tensor in ops:
                    if kind == "recv":
                        sent = sends[(peer, destination)].popleft()
                        assert sent.shape == tensor.shape, (peer, destination)
                        tensor.copy_(sent)
                        self.pairs.add(frozenset((peer, destination)))
            assert not any(sends.values()), "a send nobody received"
            self.ops = [[] for _ in range(self.world)]
        self.barrier.wait()


@pytest.mark.parametrize("topology", [None, "direct"])
@pytest.mark.parametrize("world", [3, 4])
@pytest.mark.parametrize("short", [0, 3, 9, 10, 25])
@pytest.mark.parametrize("slices", [1, 2, 3])
def test_project_exchange_rows_bit_identical_and_overlapped(
    monkeypatch, topology, world, short, slices
):
    """``SPRows.project_exchange_rows`` projects only real rows, exchanges each slice's
    peer blocks before projecting this rank's own block directly into ``out[rank]``
    with ``copy_self=False``, runs ``then()`` after the last projection, and yields
    bit-identical BF16 blocks to a full-row projection + ``all_to_all_rows`` across
    TP3 and TP4 (both ring4 relay and direct topologies, including padded/empty tail
    blocks)."""
    from vllm.distributed.device_communicators.pynccl import ring4_relay

    if topology is None:
        monkeypatch.delenv("SPARKNET_ROCE_TOPOLOGY", raising=False)
    else:
        monkeypatch.setenv("SPARKNET_ROCE_TOPOLOGY", topology)
    ring4_relay.cache_clear()

    rows_per_rank = 10
    total = max(1, world * rows_per_rank - short)
    block_cols = 6
    gen = torch.Generator().manual_seed(100 + world * 17 + short * 3 + slices)
    inputs = [
        torch.randn((total, block_cols), generator=gen, dtype=torch.bfloat16)
        for _ in range(world)
    ]
    fabric = _RowExchangeFabric(world)
    local_comm = threading.local()
    monkeypatch.setattr(
        sp_prefill,
        "get_tp_group",
        lambda: SimpleNamespace(
            device_communicator=SimpleNamespace(
                pynccl_comm=local_comm.comm, roce_ar_comm=None
            )
        ),
    )

    outputs: list[torch.Tensor | None] = [None] * world
    events_by_rank: list[list] = [[] for _ in range(world)]
    then_at: list[int] = [-1] * world
    errors = []

    def run(rank: int) -> None:
        try:
            events = events_by_rank[rank]
            local_comm.comm = fabric.comm(rank, events)
            sp = sp_prefill.SPRows(num_tokens=total, world_size=world, rank=rank)

            def project(start: int, stop: int, out: torch.Tensor) -> None:
                events.append(("project", start, stop))
                out.copy_(inputs[rank][start:stop])

            outputs[rank] = sp.project_exchange_rows(
                project,
                (block_cols,),
                torch.bfloat16,
                torch.device("cpu"),
                slices=slices,
                then=lambda: then_at.__setitem__(rank, len(events)),
            )
        except BaseException as exc:
            errors.append((rank, exc))
            fabric.barrier.abort()

    threads = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ring4_relay.cache_clear()
    assert not errors, errors

    for me in range(world):
        sp = sp_prefill.SPRows(num_tokens=total, world_size=world, rank=me)
        local = sp.local_rows
        real = sp.real_rows
        got = outputs[me]
        assert got is not None and got.dtype == torch.bfloat16
        assert got.shape == (world, local, block_cols)
        for source in range(world):
            expected = inputs[source][me * local : me * local + real]
            assert torch.equal(got[source, :real].view(torch.int16), expected.view(torch.int16))
        events = events_by_rank[me]
        calls = [(s, e) for kind, s, e in events if kind == "project"]
        projected = sorted(i for s, e in calls for i in range(s, e))
        assert projected == list(range(total))
        assert then_at[me] == len(events)
        for kind, lo, hi in events:
            if kind != "exchange":
                continue
            at = events.index((kind, lo, hi))
            for owner in range(world):
                start = owner * local + lo
                stop = min(owner * local + hi, total)
                if stop > start:
                    idx = events.index(("project", start, stop))
                    assert (idx > at) == (owner == me), (me, owner, lo, hi)


@pytest.mark.parametrize("world", [3, 4])
@pytest.mark.parametrize("tokens", [5, 10, 12])
@pytest.mark.parametrize("blocked_wkv", [False, True])
@pytest.mark.parametrize("with_previous_output", [False, True])
def test_engram_sp_forward_bit_identical_blocked_and_replicated(
    monkeypatch, world, tokens, blocked_wkv, with_previous_output
):
    """Under ``sp_rows``, ``Engram.forward`` produces bit-identical BF16 outputs to
    the full-row non-SP forward across TP3 and TP4 in both blocked column-parallel
    mode (``_PaddedColumnParallelLinear`` via ``project_exchange_rows``) and
    replicated mode, with and without ``previous_output=RankOrderParts``, including
    padded and wholly empty tail ranks and ``IMAGE_SENTINEL`` tokens."""
    from spark_ds41.model import engram as engram_ops
    from spark_ds41.tilelang import columns
    from spark_ds41.tilelang import engram as tl_engram
    from spark_ds41.tilelang import mhc as tl_mhc
    from spark_ds41.tilelang.collectives import RankOrderParts
    from spark_ds41.tilelang.engram_hash import IMAGE_SENTINEL

    streams, width = 2, 4
    in_cols = 6
    block_cols = 4
    logical_cols = world * block_cols

    def gate_ref(state, kv_rows, token_ids):
        text = (token_ids != IMAGE_SENTINEL)[:, None].to(state.dtype)
        return (state.float() + kv_rows[:, : state.shape[1]].float() * text.float()).to(
            torch.bfloat16
        )

    def fake_gate(state, kv, norm_weights, token_ids, out, eps, hc_mult):
        assert state.dtype == torch.bfloat16 and kv.dtype == torch.bfloat16
        out.copy_(gate_ref(state, kv, token_ids))

    def fake_gate_blocked(state, kv, norm_weights, token_ids, out, eps, hc_mult):
        assert state.dtype == torch.bfloat16 and kv.dtype == torch.bfloat16
        n = state.shape[0]
        flat_kv = (
            kv[:, :n, :]
            .permute(1, 0, 2)
            .contiguous()
            .view(n, world * block_cols)[:, :logical_cols]
        )
        out.copy_(gate_ref(state, flat_kv, token_ids))

    def fake_mhc_post(prev, res, post_m, res_m, out):
        if prev.ndim == 3:
            prev = prev.float().sum(dim=0).to(torch.bfloat16)
        recon = (
            res.float() * res_m[:, :, 0:1]
            + prev[:, None, :].float() * post_m[:, :, None]
        ).to(torch.bfloat16)
        out.copy_(recon)

    def fake_post_gate(
        prev, res, post_m, res_m, kv, norm_weights, token_ids, out, eps, hc_mult
    ):
        recon = torch.empty_like(res)
        fake_mhc_post(prev, res, post_m, res_m, recon)
        fake_gate(
            recon.flatten(1),
            kv,
            norm_weights,
            token_ids,
            out.view(-1, streams * width),
            eps,
            hc_mult,
        )

    def fake_post_gate_blocked(
        prev, res, post_m, res_m, kv, norm_weights, token_ids, out, eps, hc_mult
    ):
        recon = torch.empty_like(res)
        fake_mhc_post(prev, res, post_m, res_m, recon)
        fake_gate_blocked(
            recon.flatten(1),
            kv,
            norm_weights,
            token_ids,
            out.view(-1, streams * width),
            eps,
            hc_mult,
        )

    monkeypatch.setattr(tl_engram, "engram_gate", fake_gate)
    monkeypatch.setattr(tl_engram, "engram_gate_blocked", fake_gate_blocked)
    monkeypatch.setattr(tl_engram, "engram_post_gate", fake_post_gate)
    monkeypatch.setattr(tl_engram, "engram_post_gate_blocked", fake_post_gate_blocked)
    monkeypatch.setattr(tl_mhc, "_mhc_post", fake_mhc_post)
    monkeypatch.setattr(columns, "copy_columns", lambda src, dst: dst.copy_(src))
    monkeypatch.setattr(engram_ops, "tensor_model_parallel_all_reduce", lambda x: x)
    monkeypatch.setattr(sp_prefill, "ENGRAM_SLICE_TOKENS", 4)

    gen = torch.Generator().manual_seed(200 + world * 13 + tokens)
    staged = torch.randn((tokens, in_cols), generator=gen, dtype=torch.bfloat16)
    weight_full = torch.randn(
        (logical_cols, in_cols), generator=gen, dtype=torch.bfloat16
    )
    hidden = torch.randn((tokens, streams, width), generator=gen, dtype=torch.bfloat16)
    prev_a = torch.randn((tokens, width), generator=gen, dtype=torch.bfloat16)
    prev_b = torch.randn((tokens, width), generator=gen, dtype=torch.bfloat16)
    prev_sum = (prev_a.float() + prev_b.float()).to(torch.bfloat16)
    post_mix = torch.rand((tokens, streams), generator=gen, dtype=torch.float32)
    res_mix = torch.rand((tokens, streams, streams), generator=gen, dtype=torch.float32)
    hash_ids = torch.zeros((tokens, 24), dtype=torch.int64)
    token_ids = torch.where(
        torch.arange(tokens) % 3 != 1,
        torch.tensor(7, dtype=torch.int32),
        torch.tensor(IMAGE_SENTINEL, dtype=torch.int32),
    )

    ref_engram = SimpleNamespace(
        embed_tokens=SimpleNamespace(table_memory="device", columns=None),
        staged_rows=staged,
        wkv=lambda r: (r.float() @ weight_full.float().T).to(torch.bfloat16),
        l2_prefetch_after_projection=None,
        norm_weights=None,
        eps=1e-6,
        hc_mult=streams,
    )
    if with_previous_output:
        full = engram_ops.Engram.forward(
            ref_engram,
            hidden,
            hash_ids,
            token_ids,
            previous_output=prev_sum,
            post_mix=post_mix,
            res_mix=res_mix,
        )
    else:
        full = engram_ops.Engram.forward(ref_engram, hidden, hash_ids, token_ids)

    if not blocked_wkv:
        for rank in range(world):
            layout = sp_prefill.SPRows(tokens, world, rank)
            wkv_rows_seen = []
            prefetch_seen = []

            def rep_wkv(r, seen=wkv_rows_seen):
                seen.append(r.shape[0])
                return (r.float() @ weight_full.float().T).to(torch.bfloat16)

            engram = SimpleNamespace(
                embed_tokens=SimpleNamespace(table_memory="device", columns=None),
                staged_rows=staged,
                wkv=rep_wkv,
                l2_prefetch_after_projection=lambda n, ps=prefetch_seen: ps.append(n),
                norm_weights=None,
                eps=1e-6,
                hc_mult=streams,
            )
            local_h = layout.local_slice(hidden)
            if with_previous_output:
                local_parts = RankOrderParts(
                    torch.stack(
                        (layout.local_slice(prev_a), layout.local_slice(prev_b))
                    )
                )
                local_post = layout.local_slice(post_mix)
                local_res = layout.local_slice(res_mix)
                out = engram_ops.Engram.forward(
                    engram,
                    local_h,
                    hash_ids,
                    token_ids,
                    sp_rows=layout,
                    previous_output=local_parts,
                    post_mix=local_post,
                    res_mix=local_res,
                )
            else:
                out = engram_ops.Engram.forward(
                    engram, local_h, hash_ids, token_ids, sp_rows=layout
                )
            real = layout.real_rows
            assert out.dtype == torch.bfloat16 and out.shape == local_h.shape
            assert torch.equal(
                out[:real].view(torch.int16),
                full[layout.start : layout.start + real].view(torch.int16),
            )
            if real > 0:
                assert wkv_rows_seen == [real]
                assert prefetch_seen == [real]
            else:
                assert wkv_rows_seen == []
                assert prefetch_seen == [0]
        return

    # Blocked column-parallel mode across lockstep ranks.
    fabric = _RowExchangeFabric(world)
    local_comm = threading.local()
    monkeypatch.setattr(
        sp_prefill,
        "get_tp_group",
        lambda: SimpleNamespace(
            device_communicator=SimpleNamespace(
                pynccl_comm=local_comm.comm, roce_ar_comm=None
            )
        ),
    )

    class _FakeBlockedWKV(engram_ops._PaddedColumnParallelLinear):
        def __init__(self, rank: int):
            nn.Module.__init__(self)
            self.output_size_per_partition = block_cols
            self.logical_output_size = logical_cols
            self.padded_output_size = logical_cols
            self.weight = nn.Parameter(
                weight_full[rank * block_cols : (rank + 1) * block_cols],
                requires_grad=False,
            )
            self.direct_into_calls = 0

        def local_product(self, input_, out=None):
            prod = (input_.float() @ self.weight.float().T).to(torch.bfloat16)
            if out is not None:
                self.direct_into_calls += 1
                out.copy_(prod)
                return out
            return prod

    outputs: list[torch.Tensor | None] = [None] * world
    direct_calls: list[int] = [0] * world
    prefetch_calls: list[list[int]] = [[] for _ in range(world)]
    errors = []

    def run_blocked(rank: int) -> None:
        try:
            local_comm.comm = fabric.comm(rank)
            layout = sp_prefill.SPRows(tokens, world, rank)
            wkv = _FakeBlockedWKV(rank)
            engram = SimpleNamespace(
                embed_tokens=SimpleNamespace(table_memory="device", columns=None),
                staged_rows=staged,
                wkv=wkv,
                l2_prefetch_after_projection=lambda n, r=rank: prefetch_calls[r].append(
                    n
                ),
                norm_weights=None,
                eps=1e-6,
                hc_mult=streams,
            )
            local_h = layout.local_slice(hidden)
            if with_previous_output:
                local_parts = RankOrderParts(
                    torch.stack(
                        (layout.local_slice(prev_a), layout.local_slice(prev_b))
                    )
                )
                local_post = layout.local_slice(post_mix)
                local_res = layout.local_slice(res_mix)
                out = engram_ops.Engram.forward(
                    engram,
                    local_h,
                    hash_ids,
                    token_ids,
                    sp_rows=layout,
                    previous_output=local_parts,
                    post_mix=local_post,
                    res_mix=local_res,
                )
            else:
                out = engram_ops.Engram.forward(
                    engram, local_h, hash_ids, token_ids, sp_rows=layout
                )
            outputs[rank] = out
            direct_calls[rank] = wkv.direct_into_calls
        except BaseException as exc:
            errors.append((rank, exc))
            fabric.barrier.abort()

    threads = [threading.Thread(target=run_blocked, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors

    for rank in range(world):
        layout = sp_prefill.SPRows(tokens, world, rank)
        real = layout.real_rows
        out = outputs[rank]
        assert out is not None and out.dtype == torch.bfloat16
        assert torch.equal(
            out[:real].view(torch.int16),
            full[layout.start : layout.start + real].view(torch.int16),
        )
        assert direct_calls[rank] > 0
        assert prefetch_calls[rank] == [tokens]
        if real < layout.local_rows:
            local_h = layout.local_slice(hidden)
            if with_previous_output:
                expected_pad = torch.empty_like(local_h[real:])
                fake_mhc_post(
                    layout.local_slice(prev_sum)[real:],
                    local_h[real:],
                    layout.local_slice(post_mix)[real:],
                    layout.local_slice(res_mix)[real:],
                    expected_pad,
                )
                assert torch.equal(
                    out[real:].view(torch.int16), expected_pad.view(torch.int16)
                )
            else:
                assert torch.equal(
                    out[real:].view(torch.int16), local_h[real:].view(torch.int16)
                )


@pytest.mark.parametrize("tokens", [16, 13])
def test_engram_takes_the_bands_before_its_collectives_reuse_their_memory(
    monkeypatch, tokens
):
    """The previous layer's column bands lie in DirectMesh's exchange arena. With
    the table in memory (six to eight ranks) Engram's all-reduce and row exchange
    are staged in the same arena, so the bands must be summed first, and no rank
    may start the all-reduce before every rank has summed its own."""
    pytest.importorskip("tilelang")
    from spark_ds41.model import engram as engram_ops
    from spark_ds41.tilelang import engram as tl_engram
    from spark_ds41.tilelang import mhc as tl_mhc
    from spark_ds41.tilelang.collectives import RankOrderParts

    world, bands, band_width, block_cols, streams = 8, 2, 4, 3, 2
    layout = sp_prefill.SPRows(tokens, world, 6)  # one pad row at 13 tokens
    local, real = layout.local_rows, layout.real_rows
    gen = torch.Generator().manual_seed(tokens)
    arena = torch.randn(
        (bands, world, local, band_width), generator=gen, dtype=torch.bfloat16
    )
    expected = RankOrderParts(arena.clone()).sum()
    events = []

    def collective(name, result):
        # This rank's staging and the peers' writes both land on the bands.
        events.append(name)
        arena.fill_(float("nan"))
        return result

    def exchange_async(send_off, recv_off, peer_bytes, peer_stride, stream=None):
        assert not arena.isnan().any()
        events.append(f"signal, {peer_bytes} bytes")
        return lambda stream=None: events.append("wait for every rank")

    mesh = SimpleNamespace(exchange_arena_base=4096, exchange_async=exchange_async)
    monkeypatch.setattr(sp_prefill, "_tp_direct_mesh", lambda: mesh)
    monkeypatch.setattr(sp_prefill, "_tp_pynccl_comm", lambda: None)
    monkeypatch.setattr(sp_prefill, "_tp_roce_comm", lambda: None)
    monkeypatch.setattr(
        engram_ops,
        "tensor_model_parallel_all_reduce",
        lambda x: collective("all-reduce", x),
    )
    monkeypatch.setattr(
        sp_prefill,
        "tensor_model_parallel_all_to_all_rows",
        lambda x, rows: collective(
            "row exchange", x.new_zeros((world, rows, *x.shape[1:]))
        ),
    )

    gated, padded = [], []

    def post_gate_blocked(previous, *args):
        gated.append(previous.clone())

    def mhc_post(previous, *args):
        padded.append(previous.clone())

    monkeypatch.setattr(tl_engram, "engram_post_gate_blocked", post_gate_blocked)
    monkeypatch.setattr(tl_mhc, "_mhc_post", mhc_post)

    class _WKV(engram_ops._PaddedColumnParallelLinear):
        def __init__(self):
            nn.Module.__init__(self)
            self.output_size_per_partition = block_cols

        def local_product(self, input_, out=None):
            return out.zero_()

    engram = SimpleNamespace(
        embed_tokens=SimpleNamespace(table_memory="device", columns=None),
        staged_rows=torch.zeros((tokens, 6), dtype=torch.bfloat16),
        wkv=_WKV(),
        l2_prefetch_after_projection=None,
        norm_weights=None,
        eps=1e-6,
        hc_mult=streams,
    )
    engram_ops.Engram.forward(
        engram,
        torch.zeros((local, streams, bands * band_width), dtype=torch.bfloat16),
        torch.zeros((tokens, 24), dtype=torch.int64),
        sp_rows=layout,
        previous_output=RankOrderParts(
            arena, finish_tail=lambda: events.append("last band")
        ),
        post_mix=torch.zeros((local, streams)),
        res_mix=torch.zeros((local, streams, streams)),
    )

    assert events == [
        "last band",
        "signal, 0 bytes",
        "wait for every rank",
        "all-reduce",
        "row exchange",
    ]
    assert len(gated) == 1 and gated[0].shape[0] == real
    assert len(padded) == (real < local)
    taken = torch.cat((*gated, *padded))
    assert torch.equal(taken.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("world", [3, 4, 5])
@pytest.mark.parametrize("tokens", [9, 7, 5])
def test_interleaved_sp_rows_matches_interleaved_rows_slice(
    monkeypatch, world: int, tokens: int
) -> None:
    """Exchanging gathered disk hash columns by row block and interleaving only
    each rank's local rows matches slicing the full ``interleaved_rows`` result
    bit for bit across TP3, TP4, and TP5 (including ``24 % tp != 0`` and empty
    trailing ranks)."""
    from spark_ds41.model import engram as engram_ops

    max_cols = (24 + world - 1) // world
    gen = torch.Generator().manual_seed(700 + 31 * world + tokens)
    rank_locals = [
        torch.randn((tokens, max_cols * 256), generator=gen, dtype=torch.bfloat16)
        for _ in range(world)
    ]

    # Reference: full interleaved_rows via dim=-1 all-gather.
    gathered_flat = torch.cat(
        [loc.view(-1, 256) for loc in rank_locals], dim=-1
    )
    full_rows = gathered_flat.view(tokens, -1)[:, : 24 * 256].contiguous()

    def fake_all_to_all_rows(tensor: torch.Tensor, local_rows: int) -> torch.Tensor:
        raise AssertionError("handled per-rank via exchange_rows")

    for rank in range(world):
        layout = sp_prefill.SPRows(tokens, world, rank)
        real = layout.real_rows

        def exchange_for_rank(
            _self, _tensor: torch.Tensor, r: int = rank, l: int = layout.local_rows
        ) -> torch.Tensor:
            out = torch.zeros(
                (world, l, max_cols * 256), dtype=torch.bfloat16
            )
            rr = sp_prefill.SPRows(tokens, world, r).real_rows
            start = r * l
            if rr > 0:
                for s in range(world):
                    out[s, :rr].copy_(rank_locals[s][start : start + rr])
            return out

        monkeypatch.setattr(sp_prefill.SPRows, "exchange_rows", exchange_for_rank)
        local_interleaved = engram_ops.interleaved_sp_rows(
            rank_locals[rank], layout
        )
        expected = full_rows[layout.start : layout.start + real]
        assert local_interleaved.shape == (real, 24 * 256)
        assert local_interleaved.dtype == torch.bfloat16
        assert torch.equal(
            local_interleaved.view(torch.int16), expected.view(torch.int16)
        )


@pytest.mark.parametrize("world", [3, 4])
@pytest.mark.parametrize("tokens", [9, 5])
@pytest.mark.parametrize("with_previous_output", [False, True])
def test_engram_forward_sp_disk_columns_local_sp_product_bit_exact(
    monkeypatch, world: int, tokens: int, with_previous_output: bool
) -> None:
    """With disk hash-column sharding and gathered ``wkv`` SP shards, ``Engram.forward``
    exchanges only the gathered hash columns (one collective per layer, zero after
    ``wkv``), projects only ``sp_rows.real_rows`` rows locally, and matches full-row
    ``Engram.forward`` bit for bit across TP3 and TP4."""
    from spark_ds41.model import engram as engram_ops
    from spark_ds41.tilelang import columns as tl_columns
    from spark_ds41.tilelang import engram as tl_engram
    from spark_ds41.tilelang import mhc as tl_mhc
    from spark_ds41.tilelang.collectives import RankOrderParts

    gen = torch.Generator().manual_seed(
        900 + 29 * world + 7 * tokens + int(with_previous_output)
    )
    streams, dim = 4, 8
    max_cols = (24 + world - 1) // world
    block_cols = 32
    logical_cols = (streams + 1) * dim

    rank_staged = [
        torch.randn((tokens, max_cols * 256), generator=gen, dtype=torch.bfloat16)
        for _ in range(world)
    ]
    full_rows = (
        torch.cat([loc.view(-1, 256) for loc in rank_staged], dim=-1)
        .view(tokens, -1)[:, : 24 * 256]
        .contiguous()
    )

    hidden = torch.randn((tokens, streams, dim), generator=gen, dtype=torch.bfloat16)
    prev_a = torch.randn((tokens, dim), generator=gen, dtype=torch.bfloat16)
    prev_b = torch.randn((tokens, dim), generator=gen, dtype=torch.bfloat16)
    prev_sum = (prev_a.float() + prev_b.float()).to(torch.bfloat16)
    post_mix = torch.randn((tokens, streams), generator=gen, dtype=torch.float32)
    res_mix = torch.randn((tokens, streams, streams), generator=gen, dtype=torch.float32)
    hash_ids = torch.zeros((tokens, 24), dtype=torch.int64)
    token_ids = torch.arange(tokens, dtype=torch.int32)
    if tokens >= 3:
        token_ids[2] = tl_engram.IMAGE_SENTINEL

    weight_full = torch.randn(
        (world * block_cols, 24 * 256), generator=gen, dtype=torch.bfloat16
    )

    def fake_mhc_post(l_out, x_in, p_mix, r_mix, out):
        if l_out.ndim == 3:
            l_out = l_out.float().sum(dim=0).to(torch.bfloat16)
        mixed = torch.einsum("tsr,trd->tsd", r_mix, x_in.float())
        mixed = mixed + p_mix.unsqueeze(-1) * l_out.float().unsqueeze(1)
        out.copy_(mixed.to(torch.bfloat16))

    def fake_gate(state, kv, _nw, mask, out, _eps, _hc):
        s2d = state.view(state.shape[0], -1)
        gated = s2d.float() + kv[:, : s2d.shape[1]].float() * 0.125
        res = gated.to(torch.bfloat16)
        if mask is not None:
            keep = (mask == tl_engram.IMAGE_SENTINEL).unsqueeze(-1)
            res = torch.where(keep, s2d, res)
        out.view_as(s2d).copy_(res)

    def fake_gate_blocked(state, kv_blocks, _nw, mask, out, _eps, _hc):
        real = state.shape[0]
        kv_cat = kv_blocks[:, :real, :].permute(1, 0, 2).reshape(real, -1)
        fake_gate(state, kv_cat[:, : logical_cols], _nw, mask, out, _eps, _hc)

    def fake_post_gate(prev, res_in, p_mix, r_mix, kv, _nw, mask, out, _eps, _hc):
        rec = torch.empty_like(res_in)
        fake_mhc_post(prev, res_in, p_mix, r_mix, rec)
        fake_gate(rec, kv, _nw, mask, out, _eps, _hc)

    def fake_post_gate_blocked(
        prev, res_in, p_mix, r_mix, kv_blocks, _nw, mask, out, _eps, _hc
    ):
        rec = torch.empty_like(res_in)
        fake_mhc_post(prev, res_in, p_mix, r_mix, rec)
        fake_gate_blocked(rec, kv_blocks, _nw, mask, out, _eps, _hc)

    monkeypatch.setattr(tl_mhc, "_mhc_post", fake_mhc_post)
    monkeypatch.setattr(
        tl_columns, "copy_columns", lambda src, dst: dst.copy_(src)
    )
    monkeypatch.setattr(tl_engram, "engram_gate", fake_gate)
    monkeypatch.setattr(tl_engram, "engram_gate_blocked", fake_gate_blocked)
    monkeypatch.setattr(tl_engram, "engram_post_gate", fake_post_gate)
    monkeypatch.setattr(
        tl_engram, "engram_post_gate_blocked", fake_post_gate_blocked
    )

    # Full-row reference output.
    kv_full = (
        (full_rows.float() @ weight_full.float().T)
        .to(torch.bfloat16)[:, :logical_cols]
        .contiguous()
    )
    expected_full = torch.empty_like(hidden)
    if with_previous_output:
        fake_post_gate(
            prev_sum,
            hidden,
            post_mix,
            res_mix,
            kv_full,
            None,
            token_ids,
            expected_full,
            1e-6,
            streams,
        )
    else:
        fake_gate(
            hidden.flatten(1),
            kv_full,
            None,
            token_ids,
            expected_full.flatten(1),
            1e-6,
            streams,
        )

    class _FakeQuantMethod:
        def __init__(self):
            self.cast_rows: list[int] = []

        def apply_shards(self, _layer, x, shards, out):
            self.cast_rows.append(x.shape[0])
            for s, shard in enumerate(shards):
                w_s = shard[0] if isinstance(shard, tuple) else shard
                out[s, : x.shape[0]].copy_(
                    (x.float() @ w_s.float().T).to(torch.bfloat16)
                )
            return out

    class _FakeSPShardedWKV(engram_ops._PaddedColumnParallelLinear):
        def __init__(self, rank: int):
            nn.Module.__init__(self)
            self.tp_size = world
            self.tp_rank = rank
            self.output_size_per_partition = block_cols
            self.logical_output_size = logical_cols
            self.padded_output_size = world * block_cols
            self.weight = nn.Parameter(
                weight_full[rank * block_cols : (rank + 1) * block_cols].clone(),
                requires_grad=False,
            )
            self.tilelang_weight = self.weight.data
            self.tilelang_weight_sf = torch.full(
                (block_cols // 32, 48), rank + 1, dtype=torch.uint32
            )
            self.quant_method = _FakeQuantMethod()
            self.sp_shards = None

    # Verify gather_sp_shards aliases local shard and clones remote shards.
    gather_rank = SimpleNamespace(val=0)
    all_w_stack = torch.stack(
        [weight_full[r * block_cols : (r + 1) * block_cols] for r in range(world)],
        dim=0,
    )
    all_sf_stack = torch.stack(
        [
            torch.full((block_cols // 32, 48), r + 1, dtype=torch.uint32)
            for r in range(world)
        ],
        dim=0,
    )

    def fake_all_gather(tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
        assert dim == 0
        if tensor.dtype == torch.uint32:
            return all_sf_stack.clone()
        return all_w_stack.clone()

    import vllm.distributed as vllm_dist

    monkeypatch.setattr(vllm_dist, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(
        engram_ops, "tensor_model_parallel_all_gather", fake_all_gather
    )

    exchange_calls: list[list[tuple[int, ...]]] = [[] for _ in range(world)]
    prefetch_calls: list[list[int]] = [[] for _ in range(world)]

    for rank in range(world):
        layout = sp_prefill.SPRows(tokens, world, rank)
        wkv = _FakeSPShardedWKV(rank)
        engram = SimpleNamespace(
            embed_tokens=SimpleNamespace(
                table_memory="device",
                columns=tuple(range(rank, 24, world)),
                caps=SimpleNamespace(max_tokens=64),
                open_disk_rows=lambda: None,
            ),
            staged_rows=rank_staged[rank],
            wkv=wkv,
            q_weight=torch.ones((streams, dim), dtype=torch.bfloat16),
            k_weight=torch.ones((streams, dim), dtype=torch.bfloat16),
            norm_weights=torch.empty(streams * dim, dtype=torch.float32),
            prefill_sp_min_rows=1,
            l2_prefetch_after_projection=lambda n, r=rank: prefetch_calls[r].append(n),
            eps=1e-6,
            hc_mult=streams,
        )
        engram_ops.Engram.process_weights_after_loading(engram)
        assert wkv.sp_shards is not None and len(wkv.sp_shards) == world
        # Own shard must alias in place (0 extra bytes).
        assert wkv.sp_shards[rank][0].data_ptr() == wkv.tilelang_weight.data_ptr()
        assert (
            wkv.sp_shards[rank][1].data_ptr() == wkv.tilelang_weight_sf.data_ptr()
        )

        def fake_exchange(
            _self, tensor: torch.Tensor, r: int = rank, l: int = layout.local_rows
        ) -> torch.Tensor:
            exchange_calls[r].append(tuple(tensor.shape))
            out = torch.zeros(
                (world, l, max_cols * 256), dtype=torch.bfloat16
            )
            rr = sp_prefill.SPRows(tokens, world, r).real_rows
            start = r * l
            if rr > 0:
                for s in range(world):
                    out[s, :rr].copy_(rank_staged[s][start : start + rr])
            return out

        monkeypatch.setattr(sp_prefill.SPRows, "exchange_rows", fake_exchange)

        local_h = layout.local_slice(hidden)
        if with_previous_output:
            local_parts = RankOrderParts(
                torch.stack((layout.local_slice(prev_a), layout.local_slice(prev_b)))
            )
            out = engram_ops.Engram.forward(
                engram,
                local_h,
                hash_ids,
                token_ids,
                sp_rows=layout,
                previous_output=local_parts,
                post_mix=layout.local_slice(post_mix),
                res_mix=layout.local_slice(res_mix),
            )
        else:
            out = engram_ops.Engram.forward(
                engram, local_h, hash_ids, token_ids, sp_rows=layout
            )

        real = layout.real_rows
        assert out.dtype == torch.bfloat16
        assert torch.equal(
            out[:real].view(torch.int16),
            expected_full[layout.start : layout.start + real].view(torch.int16),
        )
        # Exactly one collective (staged_rows exchange) and zero after wkv!
        assert exchange_calls[rank] == [(tokens, max_cols * 256)]
        assert prefetch_calls[rank] == [tokens]
        if real > 0:
            assert wkv.quant_method.cast_rows == [real]
        else:
            assert wkv.quant_method.cast_rows == []
        if real < layout.local_rows:
            if with_previous_output:
                expected_pad = torch.empty_like(local_h[real:])
                fake_mhc_post(
                    layout.local_slice(prev_sum)[real:],
                    local_h[real:],
                    layout.local_slice(post_mix)[real:],
                    layout.local_slice(res_mix)[real:],
                    expected_pad,
                )
                assert torch.equal(
                    out[real:].view(torch.int16), expected_pad.view(torch.int16)
                )
            else:
                assert torch.equal(
                    out[real:].view(torch.int16), local_h[real:].view(torch.int16)
                )


@pytest.mark.parametrize("world", [3, 4])
@pytest.mark.parametrize("rows", [1, 6, 65])
def test_tilelang_linear_apply_shards_single_cast_and_bit_exact(
    monkeypatch, world: int, rows: int
) -> None:
    """``TileLangFP8LinearMethod.apply_shards`` casts the local ``rows`` to MXFP8
    only once and invokes the exact same GEMM arithmetic per shard as ``apply``."""
    from spark_ds41.tilelang import linear as tl_linear

    k, n_shard = 64, 32
    gen = torch.Generator().manual_seed(1100 + 19 * world + rows)
    x = torch.randn((rows, k), generator=gen, dtype=torch.bfloat16)
    weights = [
        torch.randn((n_shard, k), generator=gen, dtype=torch.bfloat16).to(
            torch.float8_e4m3fn
        )
        for _ in range(world)
    ]
    scales = [
        torch.randint(1, 200, (n_shard // 32, 2), generator=gen, dtype=torch.uint32)
        for _ in range(world)
    ]
    shards = tuple((weights[r], scales[r]) for r in range(world))

    cast_calls: list[int] = []

    def fake_scratch(specs, _scratch):
        return tuple(torch.zeros(shape, dtype=dtype) for shape, dtype in specs)

    def fake_per_token_cast(inp, _fmt, _blk, *, round_sf, use_packed_ue8m0, out):
        assert round_sf and use_packed_ue8m0
        cast_calls.append(inp.shape[0])
        xq, sf = out
        xq.copy_(inp.to(torch.float8_e4m3fn))
        sf.fill_(127)

    def fake_gemm(xq, w, sf_u32, w_sf, out):
        m = out.shape[0]
        prod = (xq[:m].float() @ w.float().T) * (
            (sf_u32[:m, :1].float() + w_sf[:, :1].float().T) * 1e-3
        )
        out.copy_(prod.to(torch.bfloat16))

    monkeypatch.setattr(tl_linear, "_scratch", fake_scratch)
    monkeypatch.setattr(tl_linear.pdl, "per_token_cast", fake_per_token_cast)

    method = tl_linear.TileLangFP8LinearMethod(SimpleNamespace(weight_block_size=[32, 32], scale_fmt="ue8m0"))
    decode_table = {b: fake_gemm for b in (16, 32, 64)}

    # Reference: run apply() per shard independently.
    expected = torch.empty((world, rows, n_shard), dtype=torch.bfloat16)
    for r in range(world):
        layer_r = SimpleNamespace(
            weight=weights[r],
            tilelang_weight=weights[r],
            tilelang_weight_sf=scales[r],
            tilelang_groups=1,
            tilelang_mxfp8_input=False,
            tilelang_shards=1,
            tilelang_split_rows=0,
            tilelang_decode_rows=64,
            tilelang_wide={},
            tilelang_prefill=fake_gemm,
            tilelang_decode=decode_table,
        )
        expected[r].copy_(method.apply(layer_r, x))

    cast_calls.clear()
    layer0 = SimpleNamespace(
        weight=weights[0],
        tilelang_weight=weights[0],
        tilelang_weight_sf=scales[0],
        tilelang_groups=1,
        tilelang_mxfp8_input=False,
        tilelang_shards=1,
        tilelang_split_rows=0,
        tilelang_decode_rows=64,
        tilelang_wide={},
        tilelang_prefill=fake_gemm,
        tilelang_decode=decode_table,
    )
    actual = torch.empty((world, rows + 3, n_shard), dtype=torch.bfloat16)
    method.apply_shards(layer0, x, shards, actual)

    assert cast_calls == [rows]
    assert torch.equal(
        actual[:, :rows].view(torch.int16), expected.view(torch.int16)
    )


def test_gather_many_keeps_grouped_pynccl_beside_roce(monkeypatch):
    """With ``roce_ar_comm`` active and accepting every tensor, ``gather_many``
    still gathers them in one grouped ``pynccl_comm`` collective: the one-shot
    all-gather is not faster for these gathers."""
    layout = sp_prefill.SPRows(10, 3, 2)  # padded=12, local=4, real=2
    vals = torch.arange(4 * 1024, dtype=torch.uint8).reshape(4, 1024)
    scales = torch.arange(4 * 32, dtype=torch.uint8).reshape(4, 32)
    weights = torch.arange(4 * 6, dtype=torch.float32).reshape(4, 6)
    ids = torch.arange(4 * 6, dtype=torch.int32).reshape(4, 6)
    calls = []

    class _Roce:
        disabled = False
        _runtime = SimpleNamespace(topology="ring4")

        def should_all_gather(self, inp, dim=0):
            return True

        def all_gather(self, inp, dim=0):
            raise AssertionError("gather_many took the one-shot all-gather")

    class _PyNccl:
        disabled = False

        def group_start(self):
            calls.append("group_start")

        def all_gather(self, full, local):
            calls.append(("all_gather", tuple(full.shape), tuple(local.shape)))
            full.copy_(local.repeat(3, *([1] * (local.ndim - 1))))

        def group_end(self):
            calls.append("group_end")

    monkeypatch.setattr(sp_prefill, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(
        sp_prefill,
        "get_tp_group",
        lambda: SimpleNamespace(
            device_communicator=SimpleNamespace(
                roce_ar_comm=_Roce(), pynccl_comm=_PyNccl()
            )
        ),
    )
    out_v, out_s, out_w, out_i = layout.gather_many(
        vals, scales, weights, ids, padded_rows=(64, 64)
    )
    assert calls == [
        "group_start",
        ("all_gather", (12, 1024), (4, 1024)),
        ("all_gather", (12, 32), (4, 32)),
        ("all_gather", (12, 6), (4, 6)),
        ("all_gather", (12, 6), (4, 6)),
        "group_end",
    ]
    assert out_v.shape == (64, 1024) and out_s.shape == (64, 32)
    torch.testing.assert_close(out_v[:12], vals.repeat(3, 1), rtol=0, atol=0)
    torch.testing.assert_close(out_s[:12], scales.repeat(3, 1), rtol=0, atol=0)
    torch.testing.assert_close(out_w, weights.repeat(3, 1)[:10], rtol=0, atol=0)
    torch.testing.assert_close(out_i, ids.repeat(3, 1)[:10], rtol=0, atol=0)


def test_project_exchange_rows_roce_and_pynccl_coexistence(monkeypatch):
    """When ``roce_ar_comm`` is present alongside ``pynccl_comm``:
    - ``_tp_pynccl_comm()`` remains available for multi-slice exchanges;
    - at ``slices == 1``, ``project_exchange_rows`` projects all rows in one call,
      runs ``then()`` and then the TP group's row exchange (``exchange_rows``, here
      ``roce_ar_comm.all_to_all_rows``, whose ``should_all_to_all_rows`` is True);
    - at ``slices == 2`` (``T >= ENGRAM_SLICE_TOKENS``), ``project_exchange_rows`` uses
      the sliced ``copy_self=False`` exchange via ``pynccl_comm``."""
    world, total, block_cols = 3, 10, 4
    gen = torch.Generator().manual_seed(42)
    inputs = [
        torch.randn((total, block_cols), generator=gen, dtype=torch.bfloat16)
        for _ in range(world)
    ]

    # Case 1: slices == 1 is one projection call, then(), then the row exchange.
    proj_calls = [[] for _ in range(world)]
    roce_a2a_calls = [0] * world

    for rank in range(world):
        sp = sp_prefill.SPRows(num_tokens=total, world_size=world, rank=rank)
        local = sp.local_rows
        real = sp.real_rows

        class _RoceComm:
            disabled = False

            def should_all_to_all_rows(self, x, l_rows):
                return l_rows == local and x.shape == (total, block_cols)

            def all_to_all_rows(self, x, l_rows):
                roce_a2a_calls[rank] += 1
                out = torch.zeros((world, l_rows, block_cols), dtype=x.dtype)
                for s in range(world):
                    out[s, :real].copy_(inputs[s][rank * l_rows : rank * l_rows + real])
                return out

        roce = _RoceComm()
        steps = []

        def all_to_all_rows(x, n, rc=roce, steps=steps):  # the TP group's exchange
            steps.append("exchange")
            assert rc.should_all_to_all_rows(x, n)
            return rc.all_to_all_rows(x, n)

        monkeypatch.setattr(
            sp_prefill,
            "get_tp_group",
            lambda rc=roce: SimpleNamespace(
                device_communicator=SimpleNamespace(
                    roce_ar_comm=rc, pynccl_comm=SimpleNamespace(disabled=False)
                )
            ),
        )
        monkeypatch.setattr(
            sp_prefill, "tensor_model_parallel_all_to_all_rows", all_to_all_rows
        )
        assert sp_prefill._tp_pynccl_comm() is not None
        assert sp_prefill._tp_roce_comm() is not None
        got = sp.project_exchange_rows(
            lambda start, stop, dst, r=rank: (
                proj_calls[r].append((start, stop)),
                dst.copy_(inputs[r][start:stop]),
            )[-1],
            (block_cols,),
            torch.bfloat16,
            torch.device("cpu"),
            slices=1,
            then=lambda steps=steps: steps.append("then"),
        )
        assert proj_calls[rank] == [(0, total)]
        assert roce_a2a_calls[rank] == 1
        assert steps == ["then", "exchange"]
        for s in range(world):
            assert torch.equal(
                got[s, :real].view(torch.int16),
                inputs[s][rank * local : rank * local + real].view(torch.int16),
            )

    # Case 2: slices == 2 with active roce_ar_comm still routes sliced copy_self=False via pynccl_comm.
    fabric = _RowExchangeFabric(world)
    local_comm = threading.local()

    class _RoceNoA2A:
        disabled = False

        def should_all_to_all_rows(self, x, l_rows):
            return False

        def all_to_all_rows(self, x, l_rows):
            raise AssertionError("should not call roce all_to_all_rows when False")

    monkeypatch.setattr(
        sp_prefill,
        "get_tp_group",
        lambda: SimpleNamespace(
            device_communicator=SimpleNamespace(
                pynccl_comm=local_comm.comm, roce_ar_comm=_RoceNoA2A()
            )
        ),
    )
    outputs: list[torch.Tensor | None] = [None] * world
    errors = []

    def run(rank: int) -> None:
        try:
            local_comm.comm = fabric.comm(rank)
            sp = sp_prefill.SPRows(num_tokens=total, world_size=world, rank=rank)
            outputs[rank] = sp.project_exchange_rows(
                lambda start, stop, dst: dst.copy_(inputs[rank][start:stop]),
                (block_cols,),
                torch.bfloat16,
                torch.device("cpu"),
                slices=2,
            )
        except BaseException as exc:
            errors.append((rank, exc))
            fabric.barrier.abort()

    threads = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    for me in range(world):
        sp = sp_prefill.SPRows(num_tokens=total, world_size=world, rank=me)
        for s in range(world):
            assert torch.equal(
                outputs[me][s, : sp.real_rows].view(torch.int16),
                inputs[s][sp.start : sp.start + sp.real_rows].view(torch.int16),
            )


def test_exchange_into_passes_send_and_recv_to_should_exchange(monkeypatch):
    sp = sp_prefill.SPRows(num_tokens=8, world_size=4, rank=1)
    send = torch.ones((4, 2, 4), dtype=torch.bfloat16)
    recv = torch.zeros((4, 2, 4), dtype=torch.bfloat16)
    seen = []

    class _RoceEx:
        disabled = False

        def should_exchange(self, inp, out):
            seen.append(("should_exchange", inp is send, out is recv))
            return True

        def exchange_into(self, inp, out):
            seen.append(("exchange_into", inp is send, out is recv))
            out.copy_(inp)

    monkeypatch.setattr(
        sp_prefill,
        "get_tp_group",
        lambda: SimpleNamespace(
            device_communicator=SimpleNamespace(
                pynccl_comm=None, roce_ar_comm=_RoceEx()
            )
        ),
    )
    sp.exchange_into(send, recv)
    assert seen == [
        ("should_exchange", True, True),
        ("exchange_into", True, True),
    ]
    assert torch.equal(recv, send)


def test_sp_moe_inputs_overlaps_local_shared_and_provides_span():
    """With replicated local SP shared weights, ``sp_moe_inputs`` runs
    ``forward_sp_local`` between ``gather_mxfp8_async`` and ``wait_xq`` and
    exposes the precomputed local rows + span to ``DeepseekV4MLP`` and combine."""
    from spark_ds41.model import kernels, moe as moe_mod
    from spark_ds41.tilelang.linear import MXFP8Rows

    events: list[str] = []
    local_rows, total_rows, hidden = 4, 15, 8
    x = torch.randn((local_rows, hidden), dtype=torch.bfloat16)
    x_q = MXFP8Rows(
        x,
        torch.zeros((local_rows, hidden), dtype=torch.float8_e4m3fn),
        torch.zeros((local_rows, 4), dtype=torch.uint8),
    )
    gathered_q = MXFP8Rows(
        torch.empty((total_rows, hidden), dtype=torch.bfloat16),
        torch.zeros((total_rows, hidden), dtype=torch.float8_e4m3fn),
        torch.zeros((total_rows, 4), dtype=torch.uint8),
    )

    class _FakeSPRows:
        num_tokens = total_rows
        world_size = 4
        rank = 3
        unreduced = True
        local_rows = 4
        start = 12
        real_rows = 3

        def can_gather_mxfp8_async(self, device):
            return True

        def gather_mxfp8_async(self, q):
            events.append("gather_xq_start")

            def _wait():
                events.append("gather_xq_wait")

            return (gathered_q,), _wait

        def gather_many_async(self, *tensors):
            events.append("gather_routes_start")
            return tuple(tensors), (lambda: events.append("gather_routes_wait"))

    local_out = torch.ones((3, hidden), dtype=torch.bfloat16)

    class _FakeShared(torch.nn.Module):
        has_sp_local_weights = True

        def forward_sp_local(self, q, real_rows, local_rows=None):
            events.append(f"local_shared:{real_rows}")
            assert q is x_q
            return local_out

    class _FakeRouter:
        def route_local(self, x_in, sp_rows, input_ids=None):
            events.append("route_local")
            return (
                torch.ones((local_rows, 2), dtype=torch.float32),
                torch.zeros((local_rows, 2), dtype=torch.int32),
            )

    shared_mod = _FakeShared()
    ffn = SimpleNamespace(
        shared_experts=shared_mod,
        experts=SimpleNamespace(router=_FakeRouter()),
        _zero_ffn_shard=False,
    )
    with kernels.sp_moe_inputs(_FakeSPRows(), x, x_q, ffn, None) as rows:
        assert rows is gathered_q.rows
        entry = moe_mod.provided_local_sp_shared(shared_mod)
        assert entry is not None and entry.tensor is local_out
        assert (entry.start, entry.stop) == (12, 15)
        assert moe_mod.provided_local_sp_shared_span(local_out) == (12, 15)
    assert moe_mod.provided_local_sp_shared(shared_mod) is None
    assert moe_mod.provided_local_sp_shared_span(local_out) is None
    assert events == [
        "gather_xq_start",
        "route_local",
        "gather_routes_start",
        "local_shared:3",
        "gather_xq_wait",
        "gather_routes_wait",
    ]


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 12,
    reason="requires SM12x CUDA device",
)
def test_mhc_async_sinkhorn_prefill_rows_exact_bit_match():
    """Async Sinkhorn split matches synchronous ``_finalize`` bit-for-bit at
    prefill row counts (``M = 512``) for both ``write_bf16=True`` and ``False``."""
    from spark_ds41.tilelang import linear, mhc
    from vllm.v1.worker.workspace import init_workspace_manager

    device = torch.device("cuda")
    init_workspace_manager(device)
    torch.manual_seed(7)
    tokens, hidden = 512, 5120
    residual = torch.randn((tokens, mhc.MULT, hidden), dtype=torch.bfloat16, device=device)
    fn = torch.randn((mhc.MIXES, mhc.MULT * hidden), dtype=torch.float32, device=device)
    scale = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device=device)
    base = torch.randn((mhc.MIXES,), dtype=torch.float32, device=device) * 0.1
    norm = torch.randn((hidden,), dtype=torch.bfloat16, device=device)
    pre_in = torch.full((tokens, mhc.MULT), 0.25, dtype=torch.float32, device=device)

    def _run(use_async: bool, write_bf16: bool):
        y = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
        yq = linear.empty_mxfp8(y)
        post = torch.empty((tokens, mhc.MULT), dtype=torch.float32, device=device)
        comb = torch.empty((tokens, mhc.MULT, mhc.MULT), dtype=torch.float32, device=device)
        pre_out = torch.empty((tokens, mhc.MULT), dtype=torch.float32, device=device)
        with mhc.async_sinkhorn(use_async):
            mhc._mhc_pre(
                residual,
                fn,
                scale,
                base,
                norm,
                pre_in,
                None,
                y,
                yq.values,
                yq.scales,
                post,
                comb,
                pre_out,
                1e-6,
                1e-6,
                20,
                write_bf16=write_bf16,
            )
            mhc.wait_sinkhorn(device)
        return y, yq.values, yq.scales, post, comb, pre_out

    ref = _run(False, True)
    async_t = _run(True, True)
    async_f = _run(True, False)
    for a, b in zip(ref, async_t):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    for a, b in zip(ref[1:], async_f[1:]):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    assert torch.count_nonzero(async_f[0]) == 0


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 12,
    reason="requires SM12x CUDA device",
)
def test_sp_local_shared_combine_skips_peer_shared_and_matches_reference():
    """Deferred combine with ``shared_span`` folds local shared output on the
    owning rank's block and rounds peer blocks directly to BF16 without reading
    ``shared``, matching exact per-rank FP32 combine arithmetic."""
    from spark_ds41.tilelang import moe as tl_moe

    device = torch.device("cuda")
    torch.manual_seed(11)
    rows, hidden, topk = 19, 5120, 6
    plan = tl_moe.MoeDispatchV41Plan(
        num_experts=16,
        topk=topk,
        block_M=16,
        hidden=hidden,
        idx_dtype=torch.int32,
        out_dtype=torch.float32,
    )
    plan.bind()
    topk_ids = torch.randint(0, 16, (rows, topk), dtype=torch.int32, device=device)
    topk_weights = torch.ones((rows, topk), dtype=torch.float32, device=device)
    specs = plan.workspace_specs(rows)
    ws = torch.empty(tl_moe.workspace_bytes(specs), dtype=torch.uint8, device=device)
    layout = plan.dispatch(topk_ids, topk_weights, tl_moe.carve(ws, specs))
    layout_rows = int(layout["order"].shape[0])
    y = torch.randn((layout_rows, hidden), dtype=torch.bfloat16, device=device) * 0.2
    local_start, local_stop = 5, 10
    local_shared = (
        torch.randn((local_stop - local_start, hidden), dtype=torch.bfloat16, device=device)
        * 0.2
    )

    out_local = torch.empty((local_stop - local_start, hidden), dtype=torch.bfloat16, device=device)
    plan.combine(
        y,
        layout,
        out_local,
        shared=local_shared,
        start=local_start,
        stop=local_stop,
        shared_offset=0,
    )
    out_peer = torch.empty((5, hidden), dtype=torch.bfloat16, device=device)
    plan.combine(
        y,
        layout,
        out_peer,
        shared=None,
        start=0,
        stop=5,
        allow_unshared_fold=True,
    )

    full_fp32 = torch.empty((rows, hidden), dtype=torch.float32, device=device)
    plan.combine(y, layout, full_fp32)
    ref_local = (full_fp32[local_start:local_stop] + local_shared.float()).to(torch.bfloat16)
    ref_peer = full_fp32[0:5].to(torch.bfloat16)
    assert torch.equal(out_local.view(torch.int16), ref_local.view(torch.int16))
    assert torch.equal(out_peer.view(torch.int16), ref_peer.view(torch.int16))


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 12,
    reason="requires SM12x CUDA device",
)
def test_sp_local_shared_dn_round_shards_matches_tp_reduce():
    """Full-width local ``down_proj`` with ``shards=tp_size, round_shards=True``
    matches four TP-sharded ``down_proj`` GEMMs summed in rank order bit-for-bit."""
    from spark_ds41.model import moe as moe_mod
    from spark_ds41.tilelang import gemm, linear

    device = torch.device("cuda")
    torch.manual_seed(17)
    rows, hidden, full_inter, tp_size = 137, 5120, 2304, 4
    local_inter = full_inter // tp_size

    x_bf16 = torch.randn((rows, full_inter), dtype=torch.bfloat16, device=device) * 0.25
    x_q = linear.cast_mxfp8(x_bf16)

    w_shards = [
        torch.randn((hidden, local_inter), dtype=torch.float32, device=device).to(
            torch.float8_e4m3fn
        )
        for _ in range(tp_size)
    ]
    sf_shards_raw = [
        torch.randint(120, 134, (hidden // 32, local_inter // 32), dtype=torch.uint8, device=device)
        for _ in range(tp_size)
    ]
    w_full = torch.cat(w_shards, dim=1).contiguous()
    sf_full = gemm.pack_scale_words(torch.cat(sf_shards_raw, dim=1).contiguous())

    out_local = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    moe_mod._sp_shared_dn_kernel(hidden, full_inter, tp_size)(
        x_q.values[:rows],
        w_full,
        x_q.scales[:rows].view(torch.uint32),
        sf_full,
        out_local,
    )

    shard_kernel = gemm.mxfp8_gemm(
        hidden, local_inter, block_M=128, block_N=128, block_K=64, num_stages=2, swizzle_panel=0
    )
    acc = torch.zeros((rows, hidden), dtype=torch.float32, device=device)
    for r in range(tp_size):
        sub_q = linear.cast_mxfp8(
            x_bf16[:, r * local_inter : (r + 1) * local_inter].contiguous()
        )
        part = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
        shard_kernel(
            sub_q.values[:rows],
            w_shards[r].contiguous(),
            sub_q.scales[:rows].view(torch.uint32),
            gemm.pack_scale_words(sf_shards_raw[r].contiguous()),
            part,
        )
        acc = part.float() if r == 0 else acc + part.float()
    ref = acc.to(torch.bfloat16)
    assert torch.equal(out_local.view(torch.int16), ref.view(torch.int16))


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 12,
    reason="requires SM12x CUDA device",
)
def test_mhc_post_pre_rank_order_parts_with_addend_matches_decode():
    """``TileLangMHC.post_pre`` (and ``post`` / ``post_collapse``) with
    ``RankOrderParts(packed, addend=shared)`` matches decode's
    ``routed_sum + shared`` bit-for-bit."""
    from spark_ds41.tilelang import collectives, mhc
    from vllm.v1.worker.workspace import init_workspace_manager

    device = torch.device("cuda")
    init_workspace_manager(device)
    torch.manual_seed(23)
    tokens, hidden, world = 64, 5120, 4
    layer_mhc = mhc.TileLangMHC(
        SimpleNamespace(
            hc_mult=mhc.MULT,
            hidden_size=hidden,
            rms_norm_eps=1e-6,
            hc_eps=1e-6,
            hc_sinkhorn_iters=20,
        )
    )

    packed = torch.randn((world, tokens, hidden), dtype=torch.bfloat16, device=device) * 0.2
    addend = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.2
    residual = torch.randn((tokens, mhc.MULT, hidden), dtype=torch.bfloat16, device=device)
    post_mix = torch.randn((tokens, mhc.MULT), dtype=torch.float32, device=device) * 0.2
    res_mix = torch.randn((tokens, mhc.MULT, mhc.MULT), dtype=torch.float32, device=device) * 0.2
    pre_in = torch.full((tokens, mhc.MULT), 0.25, dtype=torch.float32, device=device)
    fn = torch.randn((mhc.MIXES, mhc.MULT * hidden), dtype=torch.float32, device=device)
    scale = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device=device)
    base = torch.randn((mhc.MIXES,), dtype=torch.float32, device=device) * 0.1
    norm = torch.randn((hidden,), dtype=torch.bfloat16, device=device)

    parts = collectives.RankOrderParts(packed, addend=addend)
    routed_sum = packed.float().sum(dim=0).to(torch.bfloat16)
    expected_x = routed_sum + addend
    assert torch.equal(parts.sum().view(torch.int16), expected_x.view(torch.int16))

    aux_a = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    aux_b = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    res_a = layer_mhc.post_pre(
        parts, residual, post_mix, res_mix, fn, scale, base, norm, pre_in, aux_out=aux_a
    )
    res_b = layer_mhc.post_pre(
        expected_x, residual, post_mix, res_mix, fn, scale, base, norm, pre_in, aux_out=aux_b
    )
    for a, b in zip(res_a[:5], res_b[:5]):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    assert torch.equal(res_a[5].values.view(torch.uint8), res_b[5].values.view(torch.uint8))
    assert torch.equal(res_a[5].scales.view(torch.uint8), res_b[5].scales.view(torch.uint8))
    assert torch.equal(aux_a.view(torch.int16), aux_b.view(torch.int16))

    post_a = layer_mhc.post(parts, residual, post_mix, res_mix)
    post_b = layer_mhc.post(expected_x, residual, post_mix, res_mix)
    assert torch.equal(post_a.view(torch.int16), post_b.view(torch.int16))

    pc_a = layer_mhc.post_collapse(parts, residual, post_mix, res_mix, pre_in)
    pc_b = layer_mhc.post_collapse(expected_x, residual, post_mix, res_mix, pre_in)
    assert torch.equal(pc_a.view(torch.int16), pc_b.view(torch.int16))


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 12,
    reason="requires SM12x CUDA device",
)
def test_mhc_post_pre_banded_rank_order_parts_matches_unbanded():
    """4D column-banded ``RankOrderParts`` ``(4, world, T, H // 4)`` matches 3D
    ``RankOrderParts`` ``(world, T, H)`` bit-for-bit in ``post_pre`` (with and
    without ``addend`` and ``aux_out``) and in ``sum()``."""
    from spark_ds41.tilelang import collectives, mhc
    from vllm.v1.worker.workspace import init_workspace_manager

    device = torch.device("cuda")
    init_workspace_manager(device)
    torch.manual_seed(29)
    tokens, hidden, world, bands = 64, 5120, 4, 5
    band_h = hidden // bands
    layer_mhc = mhc.TileLangMHC(
        SimpleNamespace(
            hc_mult=mhc.MULT,
            hidden_size=hidden,
            rms_norm_eps=1e-6,
            hc_eps=1e-6,
            hc_sinkhorn_iters=20,
        )
    )
    packed_3d = (
        torch.randn((world, tokens, hidden), dtype=torch.bfloat16, device=device) * 0.2
    )
    packed_4d = (
        packed_3d.view(world, tokens, bands, band_h)
        .permute(2, 0, 1, 3)
        .contiguous()
    )
    addend = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.2
    residual = torch.randn(
        (tokens, mhc.MULT, hidden), dtype=torch.bfloat16, device=device
    )
    post_mix = torch.randn((tokens, mhc.MULT), dtype=torch.float32, device=device) * 0.2
    res_mix = (
        torch.randn((tokens, mhc.MULT, mhc.MULT), dtype=torch.float32, device=device)
        * 0.2
    )
    pre_in = torch.full((tokens, mhc.MULT), 0.25, dtype=torch.float32, device=device)
    fn = torch.randn((mhc.MIXES, mhc.MULT * hidden), dtype=torch.float32, device=device)
    scale = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device=device)
    base = torch.randn((mhc.MIXES,), dtype=torch.float32, device=device) * 0.1
    norm = torch.randn((hidden,), dtype=torch.bfloat16, device=device)

    for use_add in (False, True):
        add = addend if use_add else None
        p3 = collectives.RankOrderParts(packed_3d, addend=add)
        p4 = collectives.RankOrderParts(packed_4d, addend=add)
        assert p4.bands == bands and p4.world == world and p4.shape == (tokens, hidden)
        assert torch.equal(p4.sum().view(torch.int16), p3.sum().view(torch.int16))
        for use_aux in (False, True):
            aux3 = (
                torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
                if use_aux
                else None
            )
            aux4 = (
                torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
                if use_aux
                else None
            )
            r3 = layer_mhc.post_pre(
                p3, residual, post_mix, res_mix, fn, scale, base, norm, pre_in, aux_out=aux3
            )
            r4 = layer_mhc.post_pre(
                p4, residual, post_mix, res_mix, fn, scale, base, norm, pre_in, aux_out=aux4
            )
            for a, b in zip(r3[:5], r4[:5]):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            assert torch.equal(r3[5].values.view(torch.uint8), r4[5].values.view(torch.uint8))
            assert torch.equal(r3[5].scales.view(torch.uint8), r4[5].scales.view(torch.uint8))
            if use_aux:
                assert torch.equal(aux3.view(torch.int16), aux4.view(torch.int16))


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 12,
    reason="requires SM12x CUDA device",
)
def test_banded_moe_down_and_combine_matches_full_width():
    """4-band column-banded ``W2`` + unshared BF16 combine produces bit-exact
    outputs matching full-width ``W2`` + unshared combine."""
    from spark_ds41.tilelang import linear, moe as tl_moe

    device = torch.device("cuda")
    torch.manual_seed(31)
    num_experts, hidden, inter, topk = 8, 5120, 576, 6
    rows = 2048  # hits prefill_block_M=64 tier
    plan = tl_moe.MoeExpertsV41Plan(
        num_experts=num_experts,
        hidden=hidden,
        intermediate=inter,
        topk=topk,
        idx_dtypes=(torch.int32,),
        out_dtype=torch.float32,
        narrow_codes=True,
        swiglu_limit=7.0,
    )
    for name, call in plan.kernels().items():
        fn, args, kwargs = call
        setattr(plan, name, fn(*args, **kwargs))
    for dispatch in plan._dispatches():
        dispatch.bind()

    bands = tl_moe.default_moe_bands(hidden)
    assert plan.can_run_banded(rows, bands)
    x = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.2
    x_q = linear.cast_mxfp8(x)
    topk_ids = torch.randint(0, num_experts, (rows, topk), dtype=torch.int32, device=device)
    topk_weights = torch.rand((rows, topk), dtype=torch.float32, device=device)
    w13 = torch.randint(-128, 127, (num_experts, 2 * inter, hidden // 2), dtype=torch.int8, device=device)
    w13_sf = torch.randint(120, 132, (num_experts, 2 * inter, hidden // 32), dtype=torch.uint8, device=device)
    w2 = torch.randint(-128, 127, (num_experts, hidden, inter // 2), dtype=torch.int8, device=device)
    w2_sf = torch.randint(120, 132, (num_experts, hidden, inter // 32), dtype=torch.uint8, device=device)
    weights = plan.prepare_weights(w13, w13_sf, w2, w2_sf)

    ref = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    plan.run(x_q, topk_ids, topk_weights, weights, ref, skip_shared=True)

    run_band = plan.run_banded(x_q, topk_ids, topk_weights, weights, bands=bands)
    band_h = hidden // bands
    banded_out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    for b in range(bands):
        cb = run_band(b)
        part = torch.empty((rows, band_h), dtype=torch.bfloat16, device=device)
        cb(0, rows, part)
        banded_out[:, b * band_h : (b + 1) * band_h].copy_(part)

    assert torch.equal(banded_out.view(torch.int16), ref.view(torch.int16))


@pytest.mark.parametrize("world", [2, 3, 6, 8])
def test_exchange_many_ring4_phased_returns_none_for_non_tp4(world):
    """Non-TP4 shapes (TP2/TP3/TP6/TP8) safely fall back from ring4 phased exchange."""
    sp = sp_prefill.SPRows(num_tokens=1024, world_size=world, rank=0)
    send = torch.zeros((world, 16, 4), dtype=torch.bfloat16)
    recv = torch.zeros_like(send)
    assert sp.exchange_many_ring4_phased(None, (send, recv)) is None

def test_exchange_many_ring4_phased_returns_none_when_pynccl_disabled(monkeypatch):
    """Under RoCE-only (pynccl disabled), TP4 safely returns None."""
    from spark_ds41.tilelang import collectives

    class _DisabledComm:
        disabled = True

    class _DevComm:
        pynccl_comm = _DisabledComm()

    class _Group:
        device_communicator = _DevComm()

    monkeypatch.setattr(sp_prefill, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(sp_prefill, "get_tp_group", lambda: _Group())
    monkeypatch.setattr(sp_prefill, "_tp_roce_comm", lambda: None)
    monkeypatch.setattr(collectives, "ring4_relay", lambda: True)

    sp = sp_prefill.SPRows(num_tokens=1024, world_size=4, rank=0)
    send = torch.zeros((4, 16, 4), dtype=torch.bfloat16)
    recv = torch.zeros_like(send)
    assert sp.exchange_many_ring4_phased(None, (send, recv)) is None


def test_unbanded_moe_slices_use_the_active_profile(monkeypatch):
    from spark_ds41 import cluster_features

    config = {}
    monkeypatch.setattr(cluster_features, "get_additional_config", lambda _: config)
    assert sp_prefill.moe_slices(16384) == 4
    config["sp_prefill"] = {"moe_slice_tokens": 16384}
    assert sp_prefill.moe_slices(4096) == 1
    assert sp_prefill.moe_slices(16384) == 1
    assert sp_prefill.moe_slices(32768) == 2


class _ArenaMesh:
    """DirectMesh's gather arena on the CPU: a gather fills the peers' rows when it
    is awaited, with byte ``16 * (peer + 1) + segment``."""

    def __init__(self, rank, world, nbytes):
        self.rank, self.world = rank, world
        self.allgather_arena_bytes = nbytes
        self.arena = torch.zeros(nbytes, dtype=torch.uint8)

    def _alloc_ag_block(self, nbytes):
        return 0

    def view(self, offset, shape, dtype):
        count = dtype.itemsize
        for size in shape:
            count *= size
        return self.arena[offset : offset + count].view(dtype).view(shape)

    def allgather_async(self, segments, stream=None):
        def wait(_stream=None):
            for index, (_send, recv, nbytes, stride) in enumerate(segments):
                for peer in range(self.world):
                    if peer != self.rank:
                        start = recv + peer * stride
                        self.arena[start : start + nbytes] = 16 * (peer + 1) + index

        return wait


class _OverlapShared:
    """Shared experts that record where the rows they read live."""

    def __init__(self, reads):
        from spark_ds41.tilelang.linear import MXFP8Rows, optional_provided_mxfp8

        def gate_up(rows):
            reads.append(optional_provided_mxfp8(rows))
            return rows, None

        self._layer = SimpleNamespace(
            gate_up_proj=gate_up,
            act_fn=SimpleNamespace(
                forward_mxfp8=lambda rows: MXFP8Rows(rows, rows, rows)
            ),
            down_proj=SimpleNamespace(
                quant_method=SimpleNamespace(
                    apply_into=lambda down, rows, out: out.fill_(1)
                )
            ),
        )
        self._output, self._output_idx = [None], 0
        self.forward = self._determine_shared_experts_order = lambda *args: None


def test_overlapped_experts_read_device_rows(monkeypatch):
    """The gather lands in the mesh arena; the shared and routed experts read a
    device copy with the same bytes, in the halves' order."""
    from contextlib import nullcontext

    from spark_ds41.model import kernels
    from spark_ds41.tilelang.linear import optional_provided_mxfp8
    from spark_ds41.tilelang.router import provided_routes

    rank, world, local, hidden, top_k = 1, 2, 4096, 128, 2
    tokens = world * local
    mesh = _ArenaMesh(rank, world, 8 << 20)
    stream = SimpleNamespace(wait_event=lambda _: None, wait_stream=lambda _: None)
    monkeypatch.setattr(sp_prefill, "_tp_direct_mesh", lambda: mesh)
    monkeypatch.setattr(kernels, "_AB_SCRATCH", {})
    monkeypatch.setattr(kernels, "_get_ab_bg_stream", lambda _: stream)
    monkeypatch.setattr(
        kernels, "_get_ab_shb_event", lambda _: SimpleNamespace(record=lambda _: None)
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())

    def post_pre(*_args, out_buffers):
        cast = out_buffers[-1]
        cast.values.view(torch.uint8).fill_(7)
        cast.scales.fill_(9)

    reads, routed = [], []

    def ffn(rows, _ids, *, reduce_scatter_rows):
        assert reduce_scatter_rows == tokens
        routed.append((optional_provided_mxfp8(rows), provided_routes(rows)))
        return torch.zeros(local, hidden)

    ffn.experts = SimpleNamespace(
        router=SimpleNamespace(
            top_k=top_k,
            route_local=lambda rows, layout, input_ids=None: (
                torch.full((rows.shape[0], top_k), 0.5),
                torch.full((rows.shape[0], top_k), 3),
            ),
        ),
        _shared_experts=_OverlapShared(reads),
    )
    residual = torch.zeros(local, 4, hidden, dtype=torch.bfloat16)
    kernels.run_ab_ffn_sp(
        SimpleNamespace(
            padded_rows=tokens,
            num_tokens=tokens,
            local_rows=local,
            world_size=world,
            rank=rank,
            unreduced=False,
        ),
        torch.zeros(local, hidden),
        residual,
        torch.zeros(local, 4),
        torch.zeros(local, 4, 4),
        None,
        SimpleNamespace(post_pre=post_pre),
        None,
        None,
        None,
        None,
        ffn,
        None,
    )

    arena = range(
        mesh.arena.data_ptr(), mesh.arena.data_ptr() + mesh.arena.numel()
    )
    (gathered, (weights, ids)), = routed
    qa = kernels.ab_ffn_split(local)
    assert [read.rows.shape[0] for read in reads] == [world * qa, world * (local - qa)]
    for cast in (*reads, gathered):
        assert cast.values.data_ptr() not in arena
        assert cast.scales.data_ptr() not in arena
    # Half A's rows of both ranks, then Half B's; rank 0 is the peer.
    owners = [0] * qa + [1] * qa + [0] * (local - qa) + [1] * (local - qa)
    peer = torch.tensor(owners) != rank
    values = gathered.values.view(torch.uint8)
    assert torch.equal(values, torch.where(peer, 16, 7)[:, None].expand_as(values))
    scales = gathered.scales
    assert torch.equal(scales, torch.where(peer, 17, 9)[:, None].expand_as(scales))
    assert weights.data_ptr() in arena and ids.data_ptr() in arena
    assert (weights[~peer] == 0.5).all() and (ids[~peer] == 3).all()
