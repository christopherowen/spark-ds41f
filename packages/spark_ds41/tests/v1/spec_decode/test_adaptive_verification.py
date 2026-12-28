# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from spark_ds41.spec_decode import adaptive_verification as adaptive_module
from spark_ds41.spec_decode.adaptive_verification import (
    AdaptiveVerificationManager,
    maybe_create_adaptive_verification_manager,
    resolve_adaptive_cudagraph_mode,
)
from spark_ds41.spec_decode.request_calibration import RequestCalibration
from vllm.config import SpeculativeConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.worker.gpu.attn_utils import AttentionCGSupportInfo


def make_manager(
    confidences: np.ndarray,
    row_cost: float = 0.02,
    *,
    single_req_calibrated_row_cost_scale: float | None = None,
    online_row_cost: bool = False,
    c1_concave: bool = False,
) -> AdaptiveVerificationManager:
    num_reqs, num_steps = confidences.shape
    manager = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    manager.num_speculative_steps = num_steps
    manager._stale_confidences = [SimpleNamespace(np=confidences)]
    manager._stale_idx = 0
    manager.req_states = SimpleNamespace(
        req_id_to_index={"low": 0, "high": 1},
        num_computed_tokens_np=np.ones(num_reqs, dtype=np.int32),
        prefill_len=SimpleNamespace(np=np.ones(num_reqs, dtype=np.int32)),
    )
    manager._max_total_logits = 1 << 30
    manager.num_bonus_tokens = 1
    manager.row_cost = row_cost
    if single_req_calibrated_row_cost_scale is not None:
        manager.single_req_calibrated_row_cost_scale = float(
            single_req_calibrated_row_cost_scale
        )
    manager.c1_concave = bool(c1_concave)
    if online_row_cost and row_cost > 0.0:
        manager._online_cost = adaptive_module.OnlineStepCostModel(row_cost)
    manager._pending_live_rows = None
    manager._step_cutoff = None
    return manager


@pytest.mark.parametrize(
    ("mode", "piecewise_capture_available", "expected"),
    [
        ("FULL_DECODE_ONLY", True, "FULL_DECODE_ONLY"),
        ("FULL_DECODE_ONLY", False, "FULL_DECODE_ONLY"),
        ("FULL", True, "FULL_AND_PIECEWISE"),
        ("FULL", False, "FULL_DECODE_ONLY"),
        ("FULL_AND_PIECEWISE", True, "FULL_AND_PIECEWISE"),
        ("FULL_AND_PIECEWISE", False, "FULL_DECODE_ONLY"),
    ],
)
def test_resolve_adaptive_cudagraph_mode(mode, piecewise_capture_available, expected):
    assert (
        resolve_adaptive_cudagraph_mode(
            CUDAGraphMode[mode], piecewise_capture_available=piecewise_capture_available
        )
        == CUDAGraphMode[expected]
    )


@pytest.mark.parametrize("world_size,expected_budget", [(1, 0), (2, 1)])
def test_confidence_snapshot_agrees_before_cpu_and_gpu_budgeting(
    monkeypatch, world_size, expected_budget
):
    # One FP32 ULP across the budget's decision changes the graph's token count:
    # at row cost 1 one draft pays exactly when its survival exceeds 0.5.
    local = torch.tensor([[np.nextafter(np.float32(0.5), np.float32(0.0))]])
    leader = torch.tensor([[np.nextafter(np.float32(0.5), np.float32(1.0))]])
    manager = make_manager(local.numpy().copy(), row_cost=1.0)
    manager.req_states.device = torch.device("cpu")
    # Without copy drafts the planned confidences are the current ones.
    manager._confidence_buffer = torch.empty((1, *local.shape))
    manager._confidence_probs = manager._confidence_buffer[0]
    manager._planned_probs = manager._confidence_buffer[-1]
    manager._pending_resets = []

    class CopyBuffer:
        """Hold the D2H source until the producer has reused its buffer."""

        def __init__(self):
            self.np = np.ones((1, 1), dtype=np.float32)
            self.gpu = torch.empty_like(local)
            self.cpu = self

        def __getitem__(self, _):
            return self

        def copy_(self, source, non_blocking):
            assert non_blocking
            self.pending = source

        def finish(self):
            self.np[:] = self.pending.numpy()

    manager._stale_confidences = [CopyBuffer(), CopyBuffer()]
    manager._copy_events = [
        SimpleNamespace(synchronize=lambda: None, record=lambda: None) for _ in range(2)
    ]
    manager._copy_stream = SimpleNamespace(wait_stream=lambda _stream: None)
    calls = []

    def broadcast(tensor, src):
        assert src == 0
        calls.append(tensor)
        tensor.copy_(leader)

    monkeypatch.setattr(
        adaptive_module,
        "get_tp_group",
        lambda: SimpleNamespace(world_size=world_size, broadcast=broadcast),
    )
    monkeypatch.setattr(adaptive_module, "gpu_sync_allowed", nullcontext)
    monkeypatch.setattr(adaptive_module.torch.cuda, "current_stream", lambda _: None)
    monkeypatch.setattr(adaptive_module, "stream", lambda *_: nullcontext())

    def scatter_rows(idx_mapping, source, state, gather=False):
        """The TileLang row scatter (its own GPU test) as torch, on the host."""
        state[idx_mapping, : source.shape[1]] = source

    monkeypatch.setattr(adaptive_module.tilelang_inputs, "scatter_rows", scatter_rows)
    batch = SimpleNamespace(num_reqs=1, idx_mapping=torch.tensor([0]))

    # Delay each DMA read until after the next producer write.
    manager.record_confidences(local, batch)
    first = manager._stale_confidences[manager._last_write_idx]
    expected = leader if world_size > 1 else local
    torch.testing.assert_close(manager._confidence_probs, expected, rtol=0, atol=0)
    manager.record_confidences(local, batch)
    manager._planned_probs.zero_()
    first.finish()
    np.testing.assert_array_equal(
        manager._stale_confidences[manager._stale_idx].np, expected.numpy()
    )
    assert manager.get_num_tokens({"low": 2}, {"low": [7]}) == 1 + expected_budget
    assert len(calls) == (2 if world_size > 1 else 0)
    assert local.item() < 0.5  # The caller's proposal confidence is not mutated.


def test_planned_confidences_reach_the_budget_and_the_current_the_ranking(
    monkeypatch,
):
    """Copy drafts: the host budget reads a later proposal's planned confidences,
    the device ranking the current ones; one broadcast keeps both TP-wide, and a
    new request's planned row starts at 1 like its current one."""
    steps = 4
    current = torch.tensor([[0.9, 0.9, 0.0, 0.0]])
    planned = torch.tensor([[0.9, 0.9, 0.9, 0.9]])
    manager = make_manager(np.ones((2, steps), dtype=np.float32))
    manager.req_states.device = torch.device("cpu")
    manager._confidence_buffer = torch.full((2, 2, steps), -1.0)
    manager._confidence_probs = manager._confidence_buffer[0]
    manager._planned_probs = manager._confidence_buffer[-1]
    manager._pending_resets = []
    manager._new_rows = []

    class CopyBuffer:
        def __init__(self):
            self.np = np.ones((2, steps), dtype=np.float32)
            self.gpu = torch.empty((2, steps))

        def copy_to_cpu(self):
            self.np[:] = self.gpu.numpy()

    manager._stale_confidences = [CopyBuffer(), CopyBuffer()]
    manager._stale_idx = 0
    manager._copy_events = [
        SimpleNamespace(synchronize=lambda: None, record=lambda: None) for _ in range(2)
    ]
    manager._copy_stream = SimpleNamespace(wait_stream=lambda _stream: None)
    broadcasts = []
    monkeypatch.setattr(
        adaptive_module,
        "get_tp_group",
        lambda: SimpleNamespace(
            world_size=2, broadcast=lambda t, src: broadcasts.append(t)
        ),
    )
    monkeypatch.setattr(adaptive_module, "gpu_sync_allowed", nullcontext)
    monkeypatch.setattr(adaptive_module.torch.cuda, "current_stream", lambda _: None)
    monkeypatch.setattr(adaptive_module, "stream", lambda *_: nullcontext())

    def scatter_rows(idx_mapping, source, state, gather=False):
        state[idx_mapping, : source.shape[1]] = source

    def fill_rows(rows, state, value):
        state[rows] = value

    monkeypatch.setattr(adaptive_module.tilelang_inputs, "scatter_rows", scatter_rows)
    monkeypatch.setattr(adaptive_module.tilelang_inputs, "fill_rows", fill_rows)
    monkeypatch.setattr(
        adaptive_module, "async_tensor_h2d", lambda v, **_: torch.tensor(v)
    )
    batch = SimpleNamespace(num_reqs=1, idx_mapping=torch.tensor([0]))
    for _ in range(2):
        manager.record_confidences(current, batch, planned=planned)
    assert [t is manager._confidence_buffer for t in broadcasts] == [True, True]
    torch.testing.assert_close(manager._confidence_probs[0], current[0])
    np.testing.assert_array_equal(
        manager._stale_confidences[manager._stale_idx].np[0], planned[0].numpy()
    )
    # A request takes slot 1: both of its rows start at 1.
    manager.add_request(1)
    manager.apply_staged_writes()
    assert (manager._confidence_buffer[:, 1] == 1).all()


@pytest.mark.parametrize(
    ("tp_invariant_confidence", "rank_order_reduce_scatter", "expected_broadcasts"),
    [
        (False, False, 1),
        (False, True, 1),
        (True, False, 1),
        (True, True, 0),
    ],
)
def test_tp_invariant_confidence_elides_broadcast_only_when_rank_ordered(
    monkeypatch,
    tp_invariant_confidence,
    rank_order_reduce_scatter,
    expected_broadcasts,
):
    local = torch.tensor([[0.75]], dtype=torch.float32)
    manager = make_manager(local.numpy().copy(), row_cost=0.1)
    manager.tp_invariant_confidence = tp_invariant_confidence
    manager.req_states.device = torch.device("cpu")
    manager._confidence_buffer = torch.zeros_like(local).unsqueeze(0)
    manager._confidence_probs = manager._confidence_buffer[0]
    manager._planned_probs = manager._confidence_buffer[-1]
    manager._pending_resets = []
    manager._stale_confidences = [
        SimpleNamespace(
            np=np.ones((1, 1), dtype=np.float32),
            gpu=torch.empty_like(local),
            copy_to_cpu=lambda: None,
        )
        for _ in range(2)
    ]
    manager._copy_events = [
        SimpleNamespace(synchronize=lambda: None, record=lambda: None) for _ in range(2)
    ]
    manager._copy_stream = SimpleNamespace(wait_stream=lambda _stream: None)
    calls = []

    def broadcast(tensor, src):
        assert src == 0
        calls.append(tensor)

    monkeypatch.setattr(
        adaptive_module,
        "get_tp_group",
        lambda: SimpleNamespace(
            world_size=2,
            broadcast=broadcast,
            device_communicator=SimpleNamespace(
                rank_order_reduce_scatter=rank_order_reduce_scatter
            ),
        ),
    )
    monkeypatch.setattr(adaptive_module, "gpu_sync_allowed", nullcontext)
    monkeypatch.setattr(adaptive_module.torch.cuda, "current_stream", lambda _: None)
    monkeypatch.setattr(adaptive_module, "stream", lambda *_: nullcontext())
    monkeypatch.setattr(
        adaptive_module.tilelang_inputs,
        "scatter_rows",
        lambda idx_mapping, source, state, gather=False: state.__setitem__(
            (idx_mapping, slice(0, source.shape[1])), source
        ),
    )
    batch = SimpleNamespace(num_reqs=1, idx_mapping=torch.tensor([0]))
    manager.record_confidences(local, batch)
    assert len(calls) == expected_broadcasts
    torch.testing.assert_close(manager._confidence_probs, local, rtol=0, atol=0)


@pytest.mark.parametrize(
    "target_support,varlen_decode,allowed",
    [
        (AttentionCGSupport.ALWAYS, False, True),
        (AttentionCGSupport.UNIFORM_BATCH, True, True),
        (AttentionCGSupport.UNIFORM_BATCH, False, False),
        (AttentionCGSupport.NEVER, True, False),
    ],
)
def test_manager_scopes_varlen_check_without_weakening_runner_cg_mode(
    monkeypatch, target_support, varlen_decode, allowed
):
    class Backend:
        @classmethod
        def supports_device_cpu_query_lens_mismatch(cls):
            return True

    class Builder:
        supports_varlen_decode_cudagraph = varlen_decode

        def __init__(self, support):
            self.support = support

        def get_cudagraph_support(self, *_args):
            return self.support

    def group(layer_name, support):
        builder = Builder(support)
        return SimpleNamespace(
            layer_names=[layer_name],
            backend=Backend,
            kv_cache_spec=None,
            metadata_builders=[builder],
            get_metadata_builder=lambda _index=0: builder,
        )

    groups = [
        [
            group("target", target_support),
            group("draft", AttentionCGSupport.UNIFORM_BATCH),
        ]
    ]
    runner_support = AttentionCGSupportInfo(
        AttentionCGSupport.UNIFORM_BATCH, "DraftBackend"
    )
    created = object()
    monkeypatch.setattr(
        adaptive_module,
        "AdaptiveVerificationManager",
        lambda *_args, **_kwargs: created,
    )

    kwargs = dict(
        enable_adaptive_verification=True,
        attn_groups=groups,
        attn_cg_support=runner_support,
        req_states=object(),
        query_start_loc=object(),
        num_bonus_tokens=1,
        max_total_logits=1,
        vllm_config=None,
        target_layer_names={"target"},
    )

    if allowed:
        assert maybe_create_adaptive_verification_manager(**kwargs) is created
    else:
        with pytest.raises(ValueError, match="variable-length decode"):
            maybe_create_adaptive_verification_manager(**kwargs)
    assert runner_support.min_cg_support == AttentionCGSupport.UNIFORM_BATCH


def test_compact_batch_preserves_totals_and_bounds():
    # The CPU placeholder layout must keep the batch total equal to the GPU
    # total and every verification row within decode_query_len, or downstream
    # CPU metadata desyncs from the reallocated GPU boundaries.
    manager = make_manager(
        np.array([[0.9, 0.9], [0.9, 0.9], [1.0, 1.0]], dtype=np.float32),
    )
    manager.req_states.req_id_to_index["prefill"] = 2
    manager.req_states.num_computed_tokens_np = np.zeros(3, dtype=np.int32)
    manager.req_states.prefill_len.np = np.array([0, 0, 60], dtype=np.int32)
    num_tokens = manager.get_num_tokens(
        {"low": 3, "high": 3, "prefill": 40},
        {"low": [1, 2], "high": [3, 4]},
    )
    scheduled = np.array([3, 3, 40], dtype=np.int32)
    drafts = np.array([2, 2, 0], dtype=np.int32)
    cu_num_logits_np = np.array([0, 3, 6, 7], dtype=np.int32)
    compacted, _ = manager.compact_batch(drafts, scheduled, cu_num_logits_np)

    assert int(compacted.sum()) == num_tokens
    num_steps = manager.num_speculative_steps
    assert (compacted[:2] <= 1 + num_steps).all()
    assert compacted[2] == 40


def test_budget_caps_at_one_rejection_sampler_chunk():
    # The chunked verification path cannot address the compacted logits
    # layout, so the budget must keep total logits within a single chunk.
    manager = make_manager(
        np.array([[0.9, 0.9], [0.9, 0.9]], dtype=np.float32),
    )
    manager._max_total_logits = 3  # 2 bonus logits + at most 1 draft
    manager.get_num_tokens(
        {"low": 3, "high": 3},
        {"low": [1, 2], "high": [3, 4]},
    )
    _, _, draft_budget = manager._batch_budget
    assert draft_budget <= 1


def test_zero_budget_rebuilds_cpu_cu_num_logits():
    # When one bonus row per request already overflows a verification chunk, the
    # budget clamps to zero but the batch still needs chunking. Every capacity is
    # zeroed on device, so the CPU can name that layout exactly -- and must, since
    # _iter_request_chunks slices the compacted logits with these offsets.
    #
    # The third request is a chunked prefill (no drafts, still mid-prompt). The
    # runner gives *every* request num_bonus_tokens logits rows regardless
    # (num_logits = num_draft_tokens_per_req + num_bonus_tokens), so the rebuilt
    # offsets stay uniform rather than skipping non-verification rows.
    manager = make_manager(
        np.array([[0.9, 0.9], [0.9, 0.9], [1.0, 1.0]], dtype=np.float32),
    )
    manager.req_states.req_id_to_index["prefill"] = 2
    manager.req_states.num_computed_tokens_np = np.zeros(3, dtype=np.int32)
    manager.req_states.prefill_len.np = np.array([0, 0, 60], dtype=np.int32)
    manager._max_total_logits = 2  # < 3 requests * 1 bonus token

    manager.get_num_tokens(
        {"low": 3, "high": 3, "prefill": 40},
        {"low": [1, 2], "high": [3, 4]},
    )
    _, _, draft_budget = manager._batch_budget
    assert draft_budget == 0

    scheduled = np.array([3, 3, 40], dtype=np.int32)
    drafts = np.array([2, 2, 0], dtype=np.int32)
    scheduled_cu_num_logits = np.array([0, 3, 6, 7], dtype=np.int32)
    compacted, cu_num_logits_np = manager.compact_batch(
        drafts, scheduled, scheduled_cu_num_logits
    )

    # One bonus row per request, matching cumsum(capacities + num_bonus_tokens)
    # with every capacity zeroed -- the prefill row included.
    expected = np.arange(4, dtype=np.int32) * manager.num_bonus_tokens
    assert np.array_equal(cu_num_logits_np, expected)
    assert cu_num_logits_np.dtype == scheduled_cu_num_logits.dtype
    # The prefill keeps its scheduled tokens; only drafts are dropped.
    assert np.array_equal(compacted, np.array([1, 1, 40], dtype=np.int32))


def test_zero_budget_keeps_one_grammar_row_per_scheduled_draft():
    from vllm.v1.worker.gpu.structured_outputs import _build_grammar_mapping

    # The scheduler sizes the grammar bitmask from the *scheduled* drafts
    # (len(drafts) + 1 rows per request), but a zero budget rewrites
    # cu_num_logits_np to bonus-only. Deriving the bitmask -> logits mapping
    # from those rewritten offsets drops rows and trips the
    # `num_masks == len(mapping)` assert in apply_grammar_bitmask.
    manager = make_manager(
        np.array([[0.9, 0.9], [0.9, 0.9], [1.0, 1.0]], dtype=np.float32),
    )
    manager.req_states.req_id_to_index["prefill"] = 2
    manager.req_states.num_computed_tokens_np = np.zeros(3, dtype=np.int32)
    manager.req_states.prefill_len.np = np.array([0, 0, 60], dtype=np.int32)
    manager._max_total_logits = 2  # < 3 requests * 1 bonus token

    scheduled_spec_decode_tokens = {"low": [1, 2], "high": [3, 4]}
    manager.get_num_tokens(
        {"low": 3, "high": 3, "prefill": 40}, scheduled_spec_decode_tokens
    )
    assert manager._batch_budget[2] == 0

    req_ids = ["low", "high", "prefill"]
    num_draft_tokens_per_req = np.array([2, 2, 0], dtype=np.int32)
    _, cu_num_logits_np = manager.compact_batch(
        num_draft_tokens_per_req,
        np.array([3, 3, 40], dtype=np.int32),
        np.array([0, 3, 6, 7], dtype=np.int32),
    )

    mask_stride = manager.num_speculative_steps + manager.num_bonus_tokens
    mapping = _build_grammar_mapping(
        req_ids,
        req_ids,
        cu_num_logits_np,
        num_draft_tokens_per_req,
        manager.num_bonus_tokens,
        mask_stride,
    )

    num_bitmask_rows = sum(
        len(scheduled_spec_decode_tokens.get(req_id, ())) + 1 for req_id in req_ids
    )
    assert len(mapping) == num_bitmask_rows
    # (request, position) keys, so the kernel can mask rows the compacted
    # device layout no longer has room for.
    assert mapping == [0, 1, 2, 3, 4, 5, 6]


def test_fixed_stride_grammar_bitmask_handles_prefill_and_invalid_drafts():
    from vllm.v1.worker.gpu.structured_outputs import _build_grammar_mapping

    # Canonical StructuredOutputManager.grammar_bitmask and warmup_kernels
    # emit fixed-width blocks of `mask_stride` rows per grammar request.
    prefill_mapping = _build_grammar_mapping(
        ["r0", "r1"],
        ["r0", "r1"],
        np.array([0, 1, 2], dtype=np.int32),
        None,
        1,
        6,
        fixed_stride=True,
    )
    assert len(prefill_mapping) == 12
    assert prefill_mapping == list(range(12))

    # With invalid draft suffixes (2 invalid drafts out of 4 drafted + 1 bonus),
    # positions 3 and 4 are negated while padded row 5 stays positive.
    invalid_mapping = _build_grammar_mapping(
        ["r0", "r1"],
        ["r0", "r1"],
        np.array([0, 5, 6], dtype=np.int32),
        np.array([4, 0], dtype=np.int32),
        1,
        6,
        {"r0": 2},
        fixed_stride=True,
    )
    assert len(invalid_mapping) == 12
    assert invalid_mapping[:6] == [0, 1, 2, -4, -5, 5]
    assert invalid_mapping[6:] == [6, 7, 8, 9, 10, 11]


def _run_tp_confidence_consistency(rank, port):
    import torch
    import torch.distributed as dist

    from tests.utils import init_test_distributed_environment
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        get_tp_group,
    )

    device = torch.device("cuda", rank)
    torch.accelerator.set_device_index(rank)
    with set_current_vllm_config(VllmConfig()), torch.no_grad():
        try:
            init_test_distributed_environment(2, 1, rank, str(port), local_rank=rank)
            state = SimpleNamespace(
                device=device,
                max_num_reqs=2,
                num_speculative_steps=5,
                req_id_to_index={"r": 0, "s": 1},
                num_computed_tokens_np=np.array([100, 100], dtype=np.int32),
                prefill_len=SimpleNamespace(np=np.ones(2, dtype=np.int32)),
            )
            manager = AdaptiveVerificationManager(
                state,
                torch.zeros(3, dtype=torch.int32, device=device),
                num_bonus_tokens=1,
                max_total_logits=6,
                # The third draft pays exactly when its survival exceeds 0.24.
                row_cost=0.24 / 1.56,
            )
            manager.add_request(0)
            manager.add_request(1)
            # The runner applies the new requests' confidences after adding them.
            manager.apply_staged_writes()
            batch = SimpleNamespace(
                num_reqs=1,
                idx_mapping=torch.tensor([0], dtype=torch.int32, device=device),
            )
            confidence = torch.tensor(
                [[0.8, 0.6, 0.502 if rank == 0 else 0.498, 0.2, 0.2]],
                dtype=torch.float32,
                device=device,
            )
            # Publish through the real GPU/D2H path twice to consume a landed
            # stale slot. Small rank-local differences straddle a graph budget.
            for _ in range(2):
                manager.record_confidences(confidence, batch)
            tokens = manager.get_num_tokens({"r": 6}, {"r": [1] * 5})
            counts = [None, None]
            dist.all_gather_object(counts, tokens, group=get_tp_group().cpu_group)
            assert counts == [4, 4], counts
            manager.reallocate_drafts(["r"], batch.idx_mapping)
            torch.accelerator.synchronize(device)
            assert manager.query_start_loc[:2].tolist() == [0, 4]

            # A shared total is insufficient: each request's GPU allocation
            # must agree too, even when local confidence rankings are reversed.
            manager._max_total_logits = 3
            batch = SimpleNamespace(
                num_reqs=2,
                idx_mapping=torch.tensor([0, 1], dtype=torch.int32, device=device),
            )
            confidence = torch.tensor(
                [[0.9, 0.1, 0.1, 0.1, 0.1], [0.4, 0.1, 0.1, 0.1, 0.1]]
                if rank == 0
                else [[0.1, 0.1, 0.1, 0.1, 0.1], [0.9, 0.1, 0.1, 0.1, 0.1]],
                dtype=torch.float32,
                device=device,
            )
            for _ in range(2):
                manager.record_confidences(confidence, batch)
            assert (
                manager.get_num_tokens({"r": 6, "s": 6}, {"r": [1] * 5, "s": [1] * 5})
                == 3
            )
            manager.reallocate_drafts(["r", "s"], batch.idx_mapping)
            torch.accelerator.synchronize(device)
            boundaries = [None, None]
            dist.all_gather_object(
                boundaries,
                manager.query_start_loc.tolist(),
                group=get_tp_group().cpu_group,
            )
            assert boundaries == [[0, 2, 3], [0, 2, 3]]
        finally:
            torch.accelerator.synchronize(device)
            destroy_model_parallel()
            destroy_distributed_environment()


@pytest.mark.distributed(num_gpus=2)
def test_tp_confidence_publication_keeps_graph_and_request_budgets_consistent():
    import torch

    from tests.utils import get_open_port

    if not torch.accelerator.is_available() or torch.accelerator.device_count() < 2:
        pytest.skip("requires two CUDA devices")
    torch.multiprocessing.spawn(
        _run_tp_confidence_consistency, args=(get_open_port(),), nprocs=2, join=True
    )


def test_budget_probes_after_steps_without_drafts():
    """An estimator that stopped trusting the drafter must keep being graded.

    Confidences learned only from admitted drafts cannot recover once no draft
    is admitted, so after EXPLORE_AFTER_IDLE_STEPS empty budgets one step
    verifies a draft per request, then budgeting resumes as before.
    """
    manager = make_manager(
        np.array([[1e-9, 1e-9]], dtype=np.float32),
    )
    idle = getattr(adaptive_module, "EXPLORE_AFTER_IDLE_STEPS", 32)
    budgets = []
    for _ in range(2 * idle):
        manager.get_num_tokens({"low": 3}, {"low": [1, 2]})
        budgets.append(manager._batch_budget[2])
    assert budgets == ([0] * (idle - 1) + [1]) * 2


def test_budget_admits_the_drafts_that_pay_for_their_rows():
    # Survival is the running product of a request's confidences: low 0.1, 0.01;
    # high 0.9, 0.81. Two sampling requests, two non-draft rows; at row cost 0.2
    # expected tokens per unit cost peak with the high request's two drafts.
    manager = make_manager(
        np.array([[0.1, 0.1], [0.9, 0.9]], dtype=np.float32), row_cost=0.2
    )

    manager.get_num_tokens(
        {"low": 3, "high": 3},
        {"low": [1, 2], "high": [3, 4]},
    )
    valid_drafts, num_non_draft_tokens, draft_budget = manager._batch_budget

    assert draft_budget == 2
    assert valid_drafts == {"low": 2, "high": 2}
    assert num_non_draft_tokens == {"low": 1, "high": 1}


@pytest.mark.parametrize(("row_cost", "budget"), [(0.02, 2), (5.0, 1), (20.0, 0)])
def test_row_cost_alone_sets_the_budget(row_cost, budget):
    manager = make_manager(np.array([[0.9, 0.9]], dtype=np.float32), row_cost)
    tokens = manager.get_num_tokens({"low": 3}, {"low": [1, 2]})
    assert manager._batch_budget[2] == budget
    assert tokens == 1 + budget


@pytest.mark.parametrize("row_cost", [0.0, -0.5, 1.0, 1.5])
def test_adaptive_verification_row_cost_is_a_fraction(row_cost):
    with pytest.raises(ValidationError):
        SpeculativeConfig(
            method="ngram",
            num_speculative_tokens=1,
            adaptive_verification_row_cost=row_cost,
        )


def test_adaptive_verification_row_cost_requires_adaptive_dspark():
    with pytest.raises(
        ValueError,
        match="requires DSpark adaptive verification",
    ):
        SpeculativeConfig(
            method="ngram",
            num_speculative_tokens=1,
            adaptive_verification_row_cost=0.03,
        )


def test_warm_tail_shapes_runs_each_eager_size_once_untimed(monkeypatch):
    manager = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    manager.req_states = SimpleNamespace(max_num_batched_tokens=1024)
    runs = []
    flushes = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: flushes.append("sync"))
    monkeypatch.setattr(
        torch.accelerator, "empty_cache", lambda: flushes.append("empty")
    )
    manager.warm_tail_shapes(lambda **kwargs: runs.append(kwargs), [1, 2, 8])
    assert runs == [{"num_tokens": n} for n in (12, 16, 32, 64, 128, 256, 512, 1024)]
    assert flushes == ["sync", "empty"] * 8


def test_live_rejected_clamps_dead_rows_out_of_estimator_observation():
    # Request 0: capacity=5 (from 1-step stale budget), dead_row_cut=2, and all 2
    # live drafts are accepted (num_sampled=3, num_rejected=3). Without clamping,
    # step 2 (a dead row skipped by MoE) is graded as a false rejection.
    # Request 1: capacity=5, dead_row_cut=2, 1 live draft accepted and 1 live
    # draft rejected (num_sampled=2, num_rejected=4) -> 1 live rejection.
    # Request 2: capacity=5, dead_row_cut=0, 0 live drafts (num_sampled=1,
    # num_rejected=5) -> 0 live rejections.
    dead_row_cut = torch.tensor([2, 2, 0], dtype=torch.int32)
    num_sampled = torch.tensor([3, 2, 1], dtype=torch.int32)
    num_rejected = torch.tensor([3, 4, 5], dtype=torch.int32)
    live_rejected = (dead_row_cut - (num_sampled - 1).clamp_min(0)).clamp_min(0)
    observed_rejected = torch.minimum(num_rejected, live_rejected)
    assert observed_rejected.tolist() == [0, 1, 0]


def test_the_budget_takes_the_schedulers_drafts():
    # Step t reported alloc=16 and planned_confidences[0:16]=0.95, so the
    # scheduler laid out 16 draft placeholders for Step t+2. Whatever Step t+1
    # proposes, the budget takes the scheduler's 16 (the rows past a narrower
    # proposal verify its -1 placeholders, which verification rejects): no rank's
    # own view of the latest proposal enters the step's layout.
    manager = make_manager(
        np.full((2, 16), 0.95, dtype=np.float32),
        row_cost=0.02,
    )
    manager.num_draft_steps = 5

    tokens = manager.get_num_tokens(
        {"low": 17},
        {"low": [-1] * 16},
    )
    valid_drafts, num_non_draft_tokens, draft_budget = manager._batch_budget
    assert valid_drafts == {"low": 16}
    assert num_non_draft_tokens == {"low": 1}
    assert draft_budget == 16
    assert tokens == 17


def test_mid_prefill_chunks_keep_initial_unit_confidence_until_prefill_completes(
    monkeypatch,
):
    steps = 3
    manager = make_manager(np.ones((2, steps), dtype=np.float32), row_cost=0.02)
    manager.req_states.device = torch.device("cpu")
    manager._confidence_buffer = torch.ones((2, 2, steps), dtype=torch.float32)
    manager._confidence_probs = manager._confidence_buffer[0]
    manager._planned_probs = manager._confidence_buffer[-1]
    manager._pending_resets = []
    manager._new_rows = []

    class CopyBuffer:
        def __init__(self):
            self.np = np.ones((2, steps), dtype=np.float32)
            self.gpu = torch.ones((2, steps), dtype=torch.float32)

        def copy_to_cpu(self):
            self.np[:] = self.gpu.numpy()

    manager._stale_confidences = [CopyBuffer(), CopyBuffer()]
    manager._stale_idx = 0
    manager._copy_events = [
        SimpleNamespace(synchronize=lambda: None, record=lambda: None) for _ in range(2)
    ]
    manager._copy_stream = SimpleNamespace(wait_stream=lambda _stream: None)
    monkeypatch.setattr(
        adaptive_module,
        "get_tp_group",
        lambda: SimpleNamespace(world_size=1, broadcast=lambda *_a, **_k: None),
    )
    monkeypatch.setattr(adaptive_module, "gpu_sync_allowed", nullcontext)
    monkeypatch.setattr(adaptive_module.torch.cuda, "current_stream", lambda _: None)
    monkeypatch.setattr(adaptive_module, "stream", lambda *_: nullcontext())
    monkeypatch.setattr(
        adaptive_module.tilelang_inputs,
        "scatter_rows",
        lambda idx, src, state, gather=False: state.__setitem__(
            (idx, slice(None, src.shape[1])), src
        ),
    )
    monkeypatch.setattr(
        adaptive_module.tilelang_inputs,
        "fill_rows",
        lambda rows, state, value: state.__setitem__(rows, value),
    )
    monkeypatch.setattr(
        adaptive_module, "async_tensor_h2d", lambda v, **_: torch.tensor(v)
    )

    manager.add_request(0)
    manager.add_request(1)
    manager.apply_staged_writes()

    # Slot 0 decodes with 0.8 confidence; slot 1 runs two mid-prefill chunks with
    # garbage 0.01 mid-prompt confidences before completing prefill on chunk 3.
    mid_probs = torch.tensor([[0.8, 0.8, 0.8], [0.01, 0.01, 0.01]])
    for computed in (0, 20):
        batch = SimpleNamespace(
            num_reqs=2,
            idx_mapping=torch.tensor([0, 1]),
            idx_mapping_np=np.array([0, 1], dtype=np.intp),
            has_prefill=True,
            num_computed_prefill_tokens_np=np.array([10, computed], dtype=np.int32),
            num_scheduled_tokens=np.array([1, 20], dtype=np.int32),
            prefill_len_np=np.array([10, 60], dtype=np.int32),
        )
        manager.record_confidences(mid_probs, batch, planned=mid_probs)
        assert (manager._confidence_buffer[:, 1] == 1.0).all()
        np.testing.assert_array_equal(
            manager._stale_confidences[manager._stale_idx].np[1],
            np.ones(steps, dtype=np.float32),
        )

    # Chunk 3 completes slot 1's prefill (40 + 20 == 60) and emits its first real
    # draft confidences (0.7). Slot 1's first decode step still sees 1.0 on the
    # host, and the next step sees 0.7.
    final_probs = torch.tensor([[0.8, 0.8, 0.8], [0.7, 0.7, 0.7]])
    final_batch = SimpleNamespace(
        num_reqs=2,
        idx_mapping=torch.tensor([0, 1]),
        idx_mapping_np=np.array([0, 1], dtype=np.intp),
        has_prefill=True,
        num_computed_prefill_tokens_np=np.array([10, 40], dtype=np.int32),
        num_scheduled_tokens=np.array([1, 20], dtype=np.int32),
        prefill_len_np=np.array([10, 60], dtype=np.int32),
    )
    manager.record_confidences(final_probs, final_batch, planned=final_probs)
    torch.testing.assert_close(manager._confidence_probs[1], torch.full((steps,), 0.7))
    np.testing.assert_array_equal(
        manager._stale_confidences[manager._stale_idx].np[1],
        np.ones(steps, dtype=np.float32),
    )

    decode_batch = SimpleNamespace(
        num_reqs=2,
        idx_mapping=torch.tensor([0, 1]),
        idx_mapping_np=np.array([0, 1], dtype=np.intp),
        has_prefill=False,
    )
    manager.record_confidences(final_probs, decode_batch, planned=final_probs)
    np.testing.assert_allclose(
        manager._stale_confidences[manager._stale_idx].np[1],
        np.full(steps, 0.7, dtype=np.float32),
    )


def test_one_stream_admits_every_draft_and_cuts_on_device():
    """One stream leaves the cut to the device, which has this step's confidences;
    several streams, and copies past the drafter's depth, are budgeted on the host."""
    low = np.array([[0.45, 0.40, 0.30, 0.30, 0.30]], dtype=np.float32)
    manager = make_manager(low, row_cost=0.035)
    manager.req_states.req_id_to_index = {"r0": 0}
    manager.calibrated_confidence = True
    assert manager.get_num_tokens({"r0": 6}, {"r0": [1, 2, 3, 4, 5]}) == 6
    assert manager._batch_budget[2] == 5
    manager._confidence_probs = torch.from_numpy(low.copy())
    manager._dead_row_cut = torch.empty((1,), dtype=torch.int32)
    # Nothing past the anchor pays here but the first draft: (1 + 0.45) tokens over
    # a step of two rows, at the part of the one-stream price a dead row saves.
    price = 0.035 * adaptive_module.SINGLE_REQ_CALIBRATED_ROW_COST_SCALE
    dead = manager.dead_row_args(torch.zeros(6, dtype=torch.bool), 1)
    survival = np.cumprod(low[0].astype(np.float64))
    rate = max(
        (1.0 + survival[:k].sum()) / (1.0 + price * (1 + k)) for k in range(6)
    )
    assert np.exp(dead.log_tau) == pytest.approx(
        rate * price * adaptive_module.DEAD_ROW_SAVING
    )

    # Several streams are cut on the host too.
    both = make_manager(np.repeat(low, 2, axis=0), row_cost=0.035)
    both.req_states.req_id_to_index = {"r0": 0, "r1": 1}
    both.calibrated_confidence = True
    both.get_num_tokens(
        {"r0": 6, "r1": 6}, {"r0": [1, 2, 3, 4, 5], "r1": [1, 2, 3, 4, 5]}
    )
    assert both._batch_budget[2] == 4

    # A copy past the drafter's depth keeps the host's budget at one stream.
    wide = make_manager(np.full((1, 16), 0.95, dtype=np.float32), row_cost=0.035)
    wide.req_states.req_id_to_index = {"r0": 0}
    wide.num_draft_steps = 5
    wide.calibrated_confidence = True
    wide.get_num_tokens({"r0": 17}, {"r0": list(range(16))})
    assert wide._batch_budget[2] == 15


@pytest.mark.parametrize("price", [0.0875, 0.16, 0.30])
def test_one_stream_cutoff_reaches_the_best_long_run_rate(price):
    """Weak and strong steps in turn: no other pair of cuts returns more tokens for
    the time than the one the averaged break-even settles on."""
    weak = np.array([[0.50, 0.40, 0.35, 0.35, 0.35]], dtype=np.float32)
    strong = np.array([[0.95, 0.90, 0.85, 0.80, 0.75]], dtype=np.float32)
    manager = make_manager(
        weak.copy(), row_cost=price, single_req_calibrated_row_cost_scale=1.0
    )
    manager.req_states.req_id_to_index = {"r0": 0}
    manager.calibrated_confidence = True
    stale = manager._stale_confidences[0].np
    for step in range(400):
        stale[:] = (weak, strong)[step % 2]
        manager.get_num_tokens({"r0": 6}, {"r0": [1, 2, 3, 4, 5]})
    cutoff = manager._step_cutoff

    tokens = [
        np.concatenate(([1.0], 1.0 + np.cumsum(np.cumprod(c[0].astype(np.float64)))))
        for c in (weak, strong)
    ]

    # A dead row is laid out all the same, and costs what it does not save.
    kept = 1.0 - adaptive_module.DEAD_ROW_SAVING

    def rate(cuts):
        return sum(t[k] for t, k in zip(tokens, cuts, strict=True)) / sum(
            1.0 + price * (1 + k + kept * (5 - k)) for k in cuts
        )

    chosen = tuple(
        int(np.count_nonzero(np.cumprod(c[0].astype(np.float64)) >= cutoff))
        for c in (weak, strong)
    )
    best = max(rate((a, b)) for a in range(6) for b in range(6))
    assert rate(chosen) == pytest.approx(best, rel=1e-3)


def test_several_streams_cut_at_the_step_break_even_up_to_the_cap():
    """Each step's cutoff is its own tokens per unit of cost times what a dead row
    saves, without the rounding to whole waves, and never above BATCH_CUTOFF_CAP."""
    cond = np.array([[0.58, 0.44, 0.38, 0.35, 0.33]], dtype=np.float32)
    cutoffs = {}
    for conc in (2, 8, 32):
        mgr = make_manager(np.repeat(cond, conc, axis=0), row_cost=0.035)
        mgr.req_states.req_id_to_index = {f"r{i}": i for i in range(conc)}
        mgr.calibrated_confidence = True
        mgr.get_num_tokens(
            {f"r{i}": 6 for i in range(conc)},
            {f"r{i}": [1, 2, 3, 4, 5] for i in range(conc)},
        )
        cutoffs[conc] = mgr._step_cutoff
    assert 0.0 < cutoffs[2] < cutoffs[8] <= cutoffs[32]
    assert cutoffs[32] == adaptive_module.BATCH_CUTOFF_CAP


def test_uncalibrated_confidences_have_no_cutoff():
    """Raw confidences are no survival, so nothing is cut on them but by lite."""
    confs = np.full((1, 5), 0.4, dtype=np.float32)
    mgr = make_manager(confs, row_cost=0.035)
    mgr.req_states.req_id_to_index = {"r0": 0}
    mgr.calibrated_confidence = False
    mgr._confidence_probs = torch.from_numpy(confs.copy())
    mgr._dead_row_cut = torch.zeros(1, dtype=torch.int32)
    mgr.get_num_tokens({"r0": 6}, {"r0": [1, 2, 3, 4, 5]})
    assert mgr.dead_row_args(torch.zeros(6, dtype=torch.uint8), 1) is None

    mgr.lite_dead_rows_tau = 0.30
    mgr._lite_req_ids = {"r0"}
    mgr.get_num_tokens({"r0": 6}, {"r0": [1, 2, 3, 4, 5]})
    dead = mgr.dead_row_args(torch.zeros(6, dtype=torch.uint8), 1)
    assert np.exp(dead.log_tau) == pytest.approx(0.30)


def test_get_verified_draft_counts_clamps_to_dead_row_cut_and_clears_when_no_drafts():
    """get_verified_draft_counts must clamp to live rows and dead_row_args must
    return None when a step admitted zero drafts."""
    manager = make_manager(np.ones((2, 5), dtype=np.float32), row_cost=0.035)
    manager._batch_draft_capacity = torch.tensor([5, 4, 3], dtype=torch.int32)
    manager._confidence_probs = torch.ones((3, 5), dtype=torch.float32)
    manager._dead_row_cut = torch.tensor([3, 5, 1], dtype=torch.int32)

    manager._has_admitted_drafts = False
    assert manager.dead_row_args(torch.zeros(12, dtype=torch.bool), 2) is None

    manager._has_admitted_drafts = True
    dead = manager.dead_row_args(torch.zeros(12, dtype=torch.bool), 2)
    assert dead is not None

    verified = manager.get_verified_draft_counts(2, dead.cut)
    assert verified.tolist() == [3, 4]
    assert manager._batch_draft_capacity[:2].tolist() == [3, 4]


def test_high_concurrency_row_cost_knee_admits_coalesced_drafts():
    """Above the 16-row Tensor Core MMA tile knee, coalesced rows face a lower
    marginal cost and admit profitable medium-confidence draft slots."""
    confidences = np.tile(
        np.array([[0.78, 0.72, 0.71, 0.71, 0.73]], dtype=np.float32), (8, 1)
    )
    manager = make_manager(confidences, row_cost=0.035)
    req_ids = [f"r{i}" for i in range(8)]
    manager.req_states.req_id_to_index = {rid: i for i, rid in enumerate(req_ids)}

    num_tokens_per_req = {rid: 6 for rid in req_ids}
    draft_tokens = {rid: [1, 2, 3, 4, 5] for rid in req_ids}

    # Under a flat linear slope (scale=1.0), only 3 drafts per request (24 total)
    # pass the linear cost threshold at c8.
    manager.high_row_cost_scale = 1.0
    manager.get_num_tokens(num_tokens_per_req, draft_tokens)
    _, _, flat_budget = manager._batch_budget
    assert flat_budget == 24

    # With the 16-row Tensor Core tile knee (scale=0.55), positions 0..3 across
    # all 8 requests (32 draft rows, total 40 rows) are admitted.
    manager.high_row_cost_scale = 0.55
    total = manager.get_num_tokens(num_tokens_per_req, draft_tokens)
    _, _, knee_budget = manager._batch_budget
    assert knee_budget == 32
    assert total == 40


def test_sampling_states_unseeded_requests_stay_lockstep_across_tp_ranks():
    """Unseeded temperature > 0 requests must draw identical per-request seeds on
    every TP rank even when rank-local callers perturb the global NumPy RNG."""
    from spark_ds41.sampling.states import SamplingStates
    from vllm.sampling_params import SamplingParams

    np.random.seed(101)
    rank0 = SamplingStates.__new__(SamplingStates)
    rank0.max_num_reqs = 8
    rank0.vocab_size = 1024
    rank0.temperature = SimpleNamespace(np=np.zeros(8, dtype=np.float32))
    rank0.top_p = SimpleNamespace(np=np.ones(8, dtype=np.float32))
    rank0.top_k = SimpleNamespace(np=np.full(8, 1024, dtype=np.int32))
    rank0.min_p = SimpleNamespace(np=np.zeros(8, dtype=np.float32))
    rank0.seeds = SimpleNamespace(np=np.zeros(8, dtype=np.int64))
    rank0.seeds_set = np.zeros(8, dtype=bool)
    rank0.num_logprobs = np.full(8, -1, dtype=np.int32)
    rank0._seed_rng = np.random.default_rng(0)

    # Perturb the global NumPy RNG asymmetrically on rank 1 before and between requests.
    np.random.seed(99999)
    _ = np.random.randint(0, 1000, size=37)
    rank1 = SamplingStates.__new__(SamplingStates)
    rank1.max_num_reqs = 8
    rank1.vocab_size = 1024
    rank1.temperature = SimpleNamespace(np=np.zeros(8, dtype=np.float32))
    rank1.top_p = SimpleNamespace(np=np.ones(8, dtype=np.float32))
    rank1.top_k = SimpleNamespace(np=np.full(8, 1024, dtype=np.int32))
    rank1.min_p = SimpleNamespace(np=np.zeros(8, dtype=np.float32))
    rank1.seeds = SimpleNamespace(np=np.zeros(8, dtype=np.int64))
    rank1.seeds_set = np.zeros(8, dtype=bool)
    rank1.num_logprobs = np.full(8, -1, dtype=np.int32)
    rank1._seed_rng = np.random.default_rng(0)

    for slot in range(8):
        params = SamplingParams(temperature=0.8, top_p=0.95, seed=None)
        rank0.add_request(slot, params)
        _ = np.random.random(13)
        rank1.add_request(slot, params)

    np.testing.assert_array_equal(rank0.seeds.np, rank1.seeds.np)
    assert not rank0.seeds_set.any()
    assert len(set(rank0.seeds.np.tolist())) == 8


def test_sampler_multi_rank_tp_disables_unseeded_flashinfer_rng(monkeypatch):
    """When TP > 1, top-k/top-p sampling must route through the counter-based
    seeded sampler rather than FlashInfer's rank-local device RNG."""
    import vllm.distributed.parallel_state as parallel_state
    from spark_ds41.sampling.sampler import Sampler

    sampler = Sampler.__new__(Sampler)
    sampler.use_flashinfer = True
    sampler.logprobs_mode = "raw_logprobs"
    sampler.needs_logits_processing = np.array([True], dtype=bool)
    sampler.needs_non_temperature_logits_processing = np.array([True], dtype=bool)
    sampler.sampling_states = SimpleNamespace(
        get_top_k_top_p=lambda expanded, idx_np: (torch.tensor([16]), None),
        any_greedy=lambda idx_np: False,
        any_explicit_seed=lambda idx_np: False,
    )
    sampler.apply_sampling_params = lambda logits, *args, **kwargs: logits
    recorded_use_fi = []

    def fake_sample_random(
        processed_logits,
        expanded_idx_mapping,
        idx_mapping_np,
        pos,
        top_k,
        top_p,
        use_flashinfer,
        apply_temperature=False,
    ):
        recorded_use_fi.append(bool(use_flashinfer))
        return torch.zeros(1, dtype=torch.int64), processed_logits

    sampler._sample_random = fake_sample_random
    logits = torch.zeros((1, 32), dtype=torch.float32)
    idx = torch.zeros(1, dtype=torch.int32)
    idx_np = np.array([0], dtype=np.int32)
    pos = torch.zeros(1, dtype=torch.int64)
    input_ids = torch.zeros(1, dtype=torch.int64)

    monkeypatch.setattr(parallel_state, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(
        parallel_state, "get_tensor_model_parallel_world_size", lambda: 1
    )
    sampler.sample(logits, idx, idx, idx_np, pos, input_ids, idx)

    monkeypatch.setattr(
        parallel_state, "get_tensor_model_parallel_world_size", lambda: 4
    )
    sampler.sample(logits, idx, idx, idx_np, pos, input_ids, idx)

    assert recorded_use_fi == [True, False]


def test_draft_model_speculator_tp_invariant_confidence_tracks_estimator():
    """DraftModelSpeculator and DFlashSpeculator report tp_invariant_confidence
    when OnlineAcceptanceEstimator is active."""
    from spark_ds41.spec_decode.acceptance_estimator import (
        OnlineAcceptanceEstimator,
    )
    from spark_ds41.spec_decode.dflash import DFlashSpeculator
    from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

    assert OnlineAcceptanceEstimator.tp_invariant is True
    spec = DFlashSpeculator.__new__(DFlashSpeculator)
    spec.acceptance_estimator = None
    assert spec.tp_invariant_confidence is False
    assert DraftModelSpeculator.tp_invariant_confidence.fget(spec) is False

    spec.acceptance_estimator = SimpleNamespace(tp_invariant=True)
    assert spec.tp_invariant_confidence is True
    assert DraftModelSpeculator.tp_invariant_confidence.fget(spec) is True

    dflash = DFlashSpeculator.__new__(DFlashSpeculator)
    dflash.acceptance_estimator = SimpleNamespace(tp_invariant=True)
    assert dflash.tp_invariant_confidence is True


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="SamplingStates keeps UVA buffers"
)
def test_unseeded_request_seeds_follow_configured_seed_across_tp_ranks():
    """Unseeded requests' seeds come from a stream keyed by the configured seed
    (ModelConfig.seed): ranks built with the same seed assign the same seeds however
    each perturbs the global NumPy RNG, a different seed gives different seeds, and no
    configured seed is vLLM's default seed 0."""
    from spark_ds41.sampling.states import SamplingStates
    from vllm.sampling_params import SamplingParams

    def unseeded_seeds(seed, perturb):
        np.random.seed(perturb)
        _ = np.random.randint(0, 1000, size=perturb % 41 + 1)
        states = SamplingStates(8, 1024, seed=seed)
        for slot in range(8):
            states.add_request(slot, SamplingParams(temperature=0.8, seed=None))
            _ = np.random.random(perturb % 7 + 1)
        assert not states.seeds_set.any()
        return states.seeds.np.copy()

    rank0 = unseeded_seeds(1234, perturb=1)
    rank1 = unseeded_seeds(1234, perturb=99999)
    np.testing.assert_array_equal(rank0, rank1)
    assert len(set(rank0.tolist())) == 8

    other_seed = unseeded_seeds(4321, perturb=1)
    assert set(rank0.tolist()).isdisjoint(other_seed.tolist())
    np.testing.assert_array_equal(other_seed, unseeded_seeds(4321, perturb=12345))

    np.testing.assert_array_equal(unseeded_seeds(None, 5), unseeded_seeds(0, 7))


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Sampler keeps UVA buffers"
)
def test_sampler_hands_configured_seed_to_sampling_states():
    """The model runner's sampler kwargs carry ModelConfig.seed; the Sampler must
    key its unseeded-request seeds by it."""
    from spark_ds41.sampling.sampler import Sampler
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu.states import RequestState

    device = torch.device("cuda")

    def first_unseeded_seed(seed):
        req_states = RequestState(
            max_num_reqs=4,
            max_model_len=64,
            max_num_batched_tokens=16,
            num_speculative_steps=1,
            vocab_size=128,
            device=device,
        )
        sampler = Sampler(
            max_num_reqs=4,
            vocab_size=128,
            device=device,
            req_states=req_states,
            seed=seed,
        )
        sampler.add_request(0, 1, SamplingParams(temperature=0.8, seed=None))
        return int(sampler.sampling_states.seeds.np[0])

    assert first_unseeded_seed(7) == first_unseeded_seed(7)
    assert first_unseeded_seed(7) != first_unseeded_seed(8)


def test_single_request_tile_spill_caps_16th_copy_draft_at_16_rows() -> None:
    # Single-request (c1) initial copy proposal at 0.95 confidence across 16 drafts:
    # capping at 15 drafts (16 rows = 1 MMA tile) beats spilling 1 row into a 2nd MMA tile.
    mgr_c1 = make_manager(np.full((1, 16), 0.95, dtype=np.float32), row_cost=0.035)
    mgr_c1.req_states.req_id_to_index = {"r0": 0}
    mgr_c1.num_draft_steps = 5
    total_c1 = mgr_c1.get_num_tokens({"r0": 17}, {"r0": list(range(16))})
    assert mgr_c1._batch_budget[2] == 15
    assert total_c1 == 16

    # Once online copy accuracy reaches >= 0.97 on a sustained streak, or when 2 requests
    # share the batch, all 16 copy drafts per request are admitted.
    mgr_c1_hi = make_manager(np.full((1, 16), 0.97, dtype=np.float32), row_cost=0.035)
    mgr_c1_hi.req_states.req_id_to_index = {"r0": 0}
    mgr_c1_hi.num_draft_steps = 5
    total_c1_hi = mgr_c1_hi.get_num_tokens({"r0": 17}, {"r0": list(range(16))})
    assert mgr_c1_hi._batch_budget[2] == 16
    assert total_c1_hi == 17

    mgr_c2 = make_manager(np.full((2, 16), 0.95, dtype=np.float32), row_cost=0.035)
    mgr_c2.req_states.req_id_to_index = {"r0": 0, "r1": 1}
    mgr_c2.num_draft_steps = 5
    total_c2 = mgr_c2.get_num_tokens(
        {"r0": 17, "r1": 17},
        {"r0": list(range(16)), "r1": list(range(16))},
    )
    assert mgr_c2._batch_budget[2] == 32
    assert total_c2 == 34


def test_mixed_prefill_decode_step_isolates_decode_draft_utility():
    # A large concurrent mid-prefill chunk must not sink decode draft utility
    # into admitting sub-break-even draft rows or collapsing the cutoff.
    typical = np.array(
        [
            [0.68, 0.55, 0.50, 0.48, 0.46],
            [1.0, 1.0, 1.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    manager = make_manager(typical, row_cost=0.035)
    manager.req_states.req_id_to_index = {"dec0": 0, "prefill": 1}
    manager.req_states.num_computed_tokens_np = np.array([100, 0], dtype=np.int32)
    manager.req_states.prefill_len = SimpleNamespace(
        np=np.array([100, 12000], dtype=np.int32)
    )
    manager.calibrated_confidence = True
    manager._confidence_probs = torch.ones((2, 5), dtype=torch.float32)
    manager._dead_row_cut = torch.empty((2,), dtype=torch.int32)

    total = manager.get_num_tokens(
        {"dec0": 6, "prefill": 6144},
        {"dec0": [1, 2, 3, 4, 5]},
    )
    _, _, draft_budget = manager._batch_budget
    assert draft_budget == 3
    assert total == 6145 + 3

    dead = manager.dead_row_args(torch.zeros(total, dtype=torch.bool), 2)
    assert dead is not None
    # What one dead draft row saves alone, whatever the chunk beside it costs.
    price = (
        0.035
        * adaptive_module.SINGLE_REQ_CALIBRATED_ROW_COST_SCALE
        * adaptive_module.DEAD_ROW_SAVING
    )
    assert np.exp(dead.log_tau) > 1.5 * price

    # Multi-stream decode beside a 6K prefill chunk keeps c4 marginal break-even.
    conf4 = np.vstack(
        [
            np.tile(
                np.array([[0.68, 0.548, 0.504, 0.511, 0.552]], dtype=np.float32),
                (4, 1),
            ),
            np.ones((1, 5), dtype=np.float32),
        ]
    )
    mgr4 = make_manager(conf4, row_cost=0.049)
    mgr4.single_req_calibrated_row_cost_scale = 1.79
    mgr4.calibrated_high_row_cost_scale = 0.75
    mgr4.wide_row_cost_knee = 24
    mgr4.calibrated_wide_row_cost_scale = 0.78
    mgr4.req_states.req_id_to_index = {f"d{i}": i for i in range(4)} | {"prefill": 4}
    mgr4.req_states.num_computed_tokens_np = np.array(
        [100, 100, 100, 100, 0], dtype=np.int32
    )
    mgr4.req_states.prefill_len = SimpleNamespace(
        np=np.array([100, 100, 100, 100, 12000], dtype=np.int32)
    )
    mgr4.calibrated_confidence = True
    mgr4._confidence_probs = torch.ones((5, 5), dtype=torch.float32)
    mgr4._dead_row_cut = torch.empty((5,), dtype=torch.int32)

    num_tokens_map = {f"d{i}": 6 for i in range(4)} | {"prefill": 6144}
    draft_map = {f"d{i}": [1, 2, 3, 4, 5] for i in range(4)}
    mgr4.get_num_tokens(num_tokens_map, draft_map)
    assert mgr4._batch_budget[2] == 8
    dead4 = mgr4.dead_row_args(torch.zeros(6156, dtype=torch.bool), 5)
    assert dead4 is not None
    assert np.exp(dead4.log_tau) >= 0.20 - 1e-6


def test_calibrated_wide_copy_budget_is_continuous_across_base_block():
    """A copy's budget grows with its confidence and does not stick at, or jump past,
    the drafter's own five."""
    budgets = []
    for conf in np.linspace(0.50, 0.80, 61):
        manager = make_manager(
            np.full((1, 16), conf, dtype=np.float32), row_cost=0.035
        )
        manager.req_states.req_id_to_index = {"r0": 0}
        manager.num_draft_steps = 5
        manager.calibrated_confidence = True
        total = manager.get_num_tokens({"r0": 17}, {"r0": list(range(16))})
        budgets.append(manager._batch_budget[2])
        assert total == 1 + budgets[-1]
    assert budgets == sorted(budgets)
    assert max(np.diff(budgets)) <= 2
    assert budgets[0] < 5 < budgets[-1]


def test_calibrated_row_cost_configs_parameterize_budgets():
    # Conditional probs matching TP3 servebench survival [0.680, 0.373, 0.188, 0.096, 0.053]
    cond_serve = np.array(
        [[0.680, 0.373 / 0.680, 0.188 / 0.373, 0.096 / 0.188, 0.053 / 0.096]],
        dtype=np.float32,
    )
    cond_prose_lo = np.array([[0.50, 0.38, 0.34, 0.32, 0.30]], dtype=np.float32)
    cond_prose_typ = np.array([[0.58, 0.44, 0.38, 0.35, 0.33]], dtype=np.float32)
    cond_code_hi = np.array([[0.84, 0.72, 0.58, 0.48, 0.42]], dtype=np.float32)
    cond_prose_hi = np.array([[0.72, 0.50, 0.42, 0.38, 0.35]], dtype=np.float32)
    cond_prose_dip = np.array([[0.22, 0.34, 0.32, 0.30, 0.30]], dtype=np.float32)
    init_prior = np.array([adaptive_module._CALIBRATED_INIT_PROBS], dtype=np.float32)

    for concurrency, expected_budget in ((4, 8), (8, 16)):
        mgr_tp3 = make_manager(
            np.repeat(cond_serve, concurrency, axis=0), row_cost=0.049
        )
        mgr_tp3.single_req_calibrated_row_cost_scale = 1.79
        mgr_tp3.calibrated_high_row_cost_scale = 0.75
        mgr_tp3.wide_row_cost_knee = 24
        mgr_tp3.calibrated_wide_row_cost_scale = 0.78
        mgr_tp3.req_states.req_id_to_index = {f"r{i}": i for i in range(concurrency)}
        mgr_tp3.calibrated_confidence = True
        mgr_tp3._confidence_probs = torch.ones((concurrency, 5), dtype=torch.float32)
        mgr_tp3._dead_row_cut = torch.empty((concurrency,), dtype=torch.int32)
        mgr_tp3.get_num_tokens(
            {f"r{i}": 6 for i in range(concurrency)},
            {f"r{i}": [1, 2, 3, 4, 5] for i in range(concurrency)},
        )
        assert mgr_tp3._batch_budget[2] == expected_budget
        dead = mgr_tp3.dead_row_args(
            torch.zeros(6 * concurrency, dtype=torch.bool), concurrency
        )
        assert dead is not None
        assert 0.20 <= float(np.exp(dead.log_tau)) <= (
            adaptive_module.BATCH_CUTOFF_CAP + 1e-6
        )

    for cond, expected_c16 in (
        (cond_prose_lo, 16),
        (cond_prose_typ, 32),
        (cond_code_hi, 48),
    ):
        mgr_tp4 = make_manager(np.repeat(cond, 16, axis=0), row_cost=0.035)
        mgr_tp4.req_states.req_id_to_index = {f"r{i}": i for i in range(16)}
        mgr_tp4.calibrated_confidence = True
        mgr_tp4.get_num_tokens(
            {f"r{i}": 6 for i in range(16)},
            {f"r{i}": [1, 2, 3, 4, 5] for i in range(16)},
        )
        assert mgr_tp4._batch_budget[2] == expected_c16

    # Staggered Step-2 prose admission (1 prose + 15 initial-prior slots) catches
    # up cleanly on full 2*M wave (32 drafts) without stalling reqs 1..15.
    stag_join = np.vstack([cond_prose_typ, np.repeat(init_prior, 15, axis=0)])
    mgr_join = make_manager(stag_join, row_cost=0.035)
    mgr_join.req_states.req_id_to_index = {f"r{i}": i for i in range(16)}
    mgr_join.calibrated_confidence = True
    mgr_join.get_num_tokens(
        {f"r{i}": 6 for i in range(16)},
        {f"r{i}": [1, 2, 3, 4, 5] for i in range(16)},
    )
    assert mgr_join._batch_budget[2] == 32

    for concurrency in (8, 16):
        stag = np.vstack(
            [cond_prose_hi, np.repeat(cond_prose_dip, concurrency - 1, axis=0)]
        )
        mgr_stag = make_manager(stag, row_cost=0.035)
        mgr_stag.req_states.req_id_to_index = {f"r{i}": i for i in range(concurrency)}
        mgr_stag.calibrated_confidence = True
        mgr_stag.get_num_tokens(
            {f"r{i}": 6 for i in range(concurrency)},
            {f"r{i}": [1, 2, 3, 4, 5] for i in range(concurrency)},
        )
        assert mgr_stag._batch_budget[2] == concurrency

    # Copy-draft planned_confidences=True must still shrink stale first-draft
    # DSpark probabilities when eligible_drafts <= num_draft_steps.
    planned_dip = np.tile(
        np.array([0.22, 0.32, 0.30, 0.30, 0.30] + [1.0] * 11, dtype=np.float32),
        (16, 1),
    )
    mgr_planned = make_manager(planned_dip, row_cost=0.035)
    mgr_planned.num_speculative_steps = 16
    mgr_planned.num_draft_steps = 5
    mgr_planned.planned_confidences = True
    mgr_planned._confidence_buffer = torch.empty((2, 16, 16), dtype=torch.float32)
    mgr_planned.req_states.req_id_to_index = {f"r{i}": i for i in range(16)}
    mgr_planned.calibrated_confidence = True
    mgr_planned.get_num_tokens(
        {f"r{i}": 6 for i in range(16)},
        {f"r{i}": [1, 2, 3, 4, 5] for i in range(16)},
    )
    assert mgr_planned._batch_budget[2] == 16


def test_adaptive_verification_scale_fields_require_adaptive_dspark():
    for kwargs in (
        {"adaptive_verification_single_req_row_cost_scale": 1.79},
        {"adaptive_verification_high_row_cost_scale": 0.75},
        {"adaptive_verification_wide_row_cost_knee": 24},
        {"adaptive_verification_wide_row_cost_scale": 0.78},
    ):
        with pytest.raises(
            ValueError,
            match="requires DSpark adaptive verification",
        ):
            SpeculativeConfig(
                method="ngram",
                num_speculative_tokens=1,
                **kwargs,
            )


def test_calibrated_new_request_stale_confidences_start_at_warm_prior():
    manager = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    manager.num_speculative_steps = 5
    manager.calibrated_confidence = True
    manager._stale_confidences = [
        SimpleNamespace(np=np.ones((2, 5), dtype=np.float32))
    ]
    manager._stale_idx = 0
    manager._pending_resets = []
    manager._new_rows = []
    manager.add_request(1)
    expected = np.array(adaptive_module._CALIBRATED_INIT_PROBS, dtype=np.float32)
    np.testing.assert_allclose(manager._stale_confidences[0].np[1], expected)


def test_pure_decode_copy_draft_budget_respects_max_cudagraph_tokens() -> None:
    mgr = make_manager(np.full((8, 16), 0.95, dtype=np.float32), row_cost=0.049)
    mgr.req_states.req_id_to_index = {f"r{i}": i for i in range(8)}
    mgr.num_draft_steps = 5
    mgr.max_cudagraph_tokens = 48
    total = mgr.get_num_tokens(
        {f"r{i}": 16 for i in range(8)},
        {f"r{i}": list(range(15)) for i in range(8)},
    )
    assert total <= 48
    assert mgr._batch_budget[2] == 40

    # Mixed prefill + decode must not suppress decode drafts just because prefill
    # exceeds max_cudagraph_tokens.
    mgr_mix = make_manager(np.full((4, 16), 0.95, dtype=np.float32), row_cost=0.049)
    mgr_mix.req_states.req_id_to_index = {f"r{i}": i for i in range(4)}
    mgr_mix.num_draft_steps = 5
    mgr_mix.max_cudagraph_tokens = 48
    total_mix = mgr_mix.get_num_tokens(
        {"r0": 128, "r1": 16, "r2": 16, "r3": 16},
        {"r1": list(range(15)), "r2": list(range(15)), "r3": list(range(15))},
    )
    assert total_mix > 128
    assert mgr_mix._batch_budget[2] > 0


def test_resolve_adaptive_cudagraph_mode_preserves_piecewise_and_none():
    assert (
        resolve_adaptive_cudagraph_mode(
            CUDAGraphMode.PIECEWISE, piecewise_capture_available=True
        )
        == CUDAGraphMode.PIECEWISE
    )
    assert (
        resolve_adaptive_cudagraph_mode(
            CUDAGraphMode.PIECEWISE, piecewise_capture_available=False
        )
        == CUDAGraphMode.PIECEWISE
    )
    assert (
        resolve_adaptive_cudagraph_mode(
            CUDAGraphMode.NONE, piecewise_capture_available=False
        )
        == CUDAGraphMode.NONE
    )


def test_c1_concave_preserves_short_rows_and_unblocks_wide_copy():
    # Rows 1..16 must be identical; rows 17..32 must drop the 2x convex cliff.
    confs = np.full((1, 31), 0.95, dtype=np.float32)
    mgr_convex = make_manager(confs, row_cost=0.035)
    mgr_convex.req_states.req_id_to_index = {"r0": 0}
    mgr_convex.calibrated_confidence = True
    mgr_convex.num_draft_steps = 5
    mgr_concave = make_manager(confs, row_cost=0.035)
    mgr_concave.req_states.req_id_to_index = {"r0": 0}
    mgr_concave.calibrated_confidence = True
    mgr_concave.num_draft_steps = 5
    mgr_concave.c1_concave = True

    short_rows = np.arange(1, 17, dtype=np.float64)
    np.testing.assert_allclose(
        mgr_concave._step_cost(short_rows, num_sampling_requests=1),
        mgr_convex._step_cost(short_rows, num_sampling_requests=1),
    )

    wide_rows = np.arange(17, 33, dtype=np.float64)
    c_concave = mgr_concave._step_cost(wide_rows, num_sampling_requests=1)
    c_convex = mgr_convex._step_cost(wide_rows, num_sampling_requests=1)
    assert np.all(c_concave < c_convex)
    # Marginal slope above row 16 must be <= row_cost * 0.65 (concave).
    diffs = np.diff(c_concave)
    assert np.all(diffs <= 0.035 * 0.65 + 1e-9)

    # With 0.95 confidence across 31 copy drafts, concave c1 admits > 16 drafts.
    admitted_convex = mgr_convex.get_num_tokens({"r0": 32}, {"r0": [1] * 31}) - 1
    admitted_concave = mgr_concave.get_num_tokens({"r0": 32}, {"r0": [1] * 31}) - 1
    assert admitted_concave > admitted_convex
    assert admitted_concave > 16


def recorded_steps(name: str) -> list[list[float]]:
    """Steps recorded on one Spark: [requests, rows, ms, whether a request made a long
    copy, whether the ms hold the pause and the prompt that followed]."""
    path = Path(__file__).with_name("recorded_steps.json")
    return json.loads(path.read_text())[name]


def online_prices(model, steps, pause_s=None) -> list[float]:
    """The price before each recorded step, with its pauses made ``pause_s`` long."""
    t, prices = 0.0, []
    for reqs, rows, ms, copying, pause in steps:
        model.copying = bool(copying)
        prices.append(model.row_cost(reqs))
        model.observe(now_s=t, num_reqs=reqs, rows=rows, pure_decode=True)
        t += pause_s if pause and pause_s is not None else ms / 1e3
        if pause:
            model.forget()
    return prices


def test_online_step_cost_model_converges():
    model = adaptive_module.OnlineStepCostModel(prior_row_cost=0.25)
    assert model.row_cost(1) == pytest.approx(0.25)

    # Simulate low marginal NVMe slope (code-like: a=0.10s, s=0.010s -> rc=0.10).
    t = 100.0
    for step in range(40):
        rows = 2 if (step % 2 == 0) else 6
        model.observe(now_s=t, num_reqs=1, rows=rows, pure_decode=True)
        t += 0.10 + 0.010 * rows
    # A step with prompt rows (pure_decode=False) is not timed.
    model.observe(now_s=t, num_reqs=1, rows=1024, pure_decode=False)
    t += 5.0
    model.observe(now_s=t, num_reqs=1, rows=4, pure_decode=True)
    assert 0.08 <= model.row_cost(1) <= 0.14
    # Unseen concurrency falls back cleanly to prior.
    assert model.row_cost(4) == pytest.approx(0.25)

    # Wide-batch concurrencies (c8 = 8 reqs, c16 = 16 reqs) converge without
    # off-center prior leverage distortion (true rc = 0.008 / 0.16 = 0.05).
    for step in range(40):
        rows_c8 = 16 if (step % 2 == 0) else 48
        model.observe(now_s=t, num_reqs=8, rows=rows_c8, pure_decode=True)
        t += 0.16 + 0.008 * rows_c8
    model.observe(now_s=t, num_reqs=8, rows=32, pure_decode=True)
    assert 0.04 <= model.row_cost(8) <= 0.07


@pytest.mark.parametrize("pause_s", [0.1, 1.4, 1.502, 1.504, 30.0])
def test_the_length_of_a_pause_does_not_change_the_price(pause_s):
    """A pause up to 1.5 s used to count as a step: 1.502 s and 1.504 s before one request
    left two boots of one build with 219 and 196 drafts in it."""
    steps = recorded_steps("one_request")
    assert sum(step[4] for step in steps) == 10
    expected = online_prices(adaptive_module.OnlineStepCostModel(0.38), steps)
    prices = online_prices(adaptive_module.OnlineStepCostModel(0.38), steps, pause_s)
    assert prices == pytest.approx(expected, abs=1e-6)


def make_budgeting_manager(confs) -> AdaptiveVerificationManager:
    mgr = make_manager(confs, row_cost=0.38, online_row_cost=True)
    mgr.calibrated_confidence = True
    mgr.num_draft_steps = 5
    mgr.req_states.req_id_to_index = {f"r{i}": i for i in range(len(confs))}
    # What ``add_request`` writes besides.
    mgr._ring_state = lambda: (0, [], [])
    mgr._initial_stale_values = lambda: None
    mgr._pending_resets, mgr._new_rows = [], []
    return mgr


@pytest.mark.parametrize("between", ["nothing", "a request joins", "a step without drafts"])
def test_a_step_is_timed_only_if_nothing_came_before_the_next(monkeypatch, between):
    now = [0.0]
    monkeypatch.setattr(adaptive_module.time, "perf_counter", lambda: now[0])
    mgr = make_budgeting_manager(np.full((1, 5), 0.6, dtype=np.float32))

    def step():
        mgr.get_num_tokens({"r0": 6}, {"r0": [1, 2, 3, 4, 5]})
        mgr.step_prepared()

    step()
    now[0] += 0.15
    if between == "a request joins":
        mgr.add_request(0)
    elif between == "a step without drafts":
        mgr.step_prepared()
    step()
    # Whatever came between, the step after it is timed again.
    timed = mgr._online_cost._stats.get((1, False), [0.0])[0]
    assert timed == (1.0 if between == "nothing" else 0.0)
    now[0] += 0.15
    step()
    assert mgr._online_cost._stats[1, False][0] > timed


def test_steps_of_one_size_leave_the_price_as_it_was():
    model = adaptive_module.OnlineStepCostModel(prior_row_cost=0.38)
    t = 0.0

    def run(steps, rows_of):
        nonlocal t
        for step in range(steps):
            rows = rows_of(step)
            model.observe(now_s=t, num_reqs=4, rows=rows, pure_decode=True)
            t += 0.3 + 0.03 * rows

    run(60, lambda i: 6 + i % 9)
    before = model.row_cost(4)
    assert before == pytest.approx(0.1, abs=0.02)
    run(300, lambda i: 12)
    assert model.row_cost(4) == pytest.approx(before, abs=0.005)


@pytest.mark.parametrize("rows", [40, 64])
def test_long_copies_of_one_size_keep_their_price(rows):
    """Four requests copy, 1.3 or 1.9 s a step, and offer the same drafts in every step."""
    model = adaptive_module.OnlineStepCostModel(prior_row_cost=0.38)
    t = 0.0
    for step in range(60):  # other steps first: 0.27 s + 0.019 s a row
        model.observe(now_s=t, num_reqs=4, rows=6 + step % 9, pure_decode=True)
        t += 0.27 + 0.019 * (6 + step % 9)
    before = model.row_cost(4)
    for _ in range(200):
        model.copying = True
        assert model.row_cost(4) == pytest.approx(0.09, abs=0.01)
        model.observe(now_s=t, num_reqs=4, rows=rows, pure_decode=True)
        t += 0.33 + 0.025 * rows
    assert model._stats[4, True][0] > 30  # steps above 1.5 s count as well
    model.copying = False
    assert model.row_cost(4) == pytest.approx(before, abs=0.001)


def test_recorded_steps_with_long_copies_have_a_price_of_their_own():
    steps = recorded_steps("four_requests")
    prices = online_prices(adaptive_module.OnlineStepCostModel(0.38), steps)
    copying = [p for p, step in zip(prices, steps, strict=True) if step[3]]
    others = [p for p, step in zip(prices, steps, strict=True) if not step[3]]
    assert np.mean(copying) < 0.2 < 0.3 < np.mean(others)


def test_a_step_is_a_copying_one_when_a_request_copies_a_long_passage():
    mgr = make_budgeting_manager(np.full((2, 15), 0.95, dtype=np.float32))
    for drafts, copying in ((5, False), (15, True), (6, True), (3, False)):
        mgr.get_num_tokens(
            {"r0": 1 + drafts, "r1": 6},
            {"r0": list(range(drafts)), "r1": [1, 2, 3, 4, 5]},
        )
        assert mgr._online_cost.copying is copying


def test_online_row_cost_observes_the_rows_the_device_kept():
    """The fit's row count for a one-stream step is its live rows, not those laid out."""
    confs = np.array([[0.15, 0.15, 0.15, 0.15, 0.15]], dtype=np.float32)
    mgr = make_manager(
        confs,
        row_cost=0.25,
        single_req_calibrated_row_cost_scale=1.0,
        online_row_cost=True,
    )
    mgr.req_states.req_id_to_index = {"r0": 0}
    mgr.calibrated_confidence = True

    # At a price of 0.25 a draft that survives with 0.15 never pays: one live row.
    assert mgr.get_num_tokens({"r0": 6}, {"r0": [1, 2, 3, 4, 5]}) == 6
    assert mgr._step_cutoff == pytest.approx(0.25 / 1.25)
    import time as _time

    _time.sleep(0.008)
    # Step 1 observes step 0's one-row execution before recording step 1.
    mgr.get_num_tokens({"r0": 6}, {"r0": [1, 2, 3, 4, 5]})
    weight, mean_rows, *_ = mgr._online_cost._stats[1, False]
    assert weight == 1.0
    assert mean_rows == pytest.approx(1.0)


def test_online_row_cost_counts_live_rows_of_every_stream():
    """Dead rows cost no reads. With them in the fit, a row looks cheaper than it is."""
    confs = np.array([[0.9, 0.9, 0.2], [0.9, 0.1, 0.9]], dtype=np.float32)
    mgr = make_manager(confs, row_cost=0.4, online_row_cost=True)
    mgr.calibrated_confidence = True
    slots = np.array([0, 1])
    # Survivals 0.9, 0.81, 0.162 and 0.9, 0.09, 0.081.
    assert mgr._live_rows(2, 6, slots, np.array([3, 3]), 0.5) == 5
    assert mgr._live_rows(2, 2, slots, np.array([3, 3]), 0.5) == 4  # the budget's best two
    assert mgr._live_rows(2, 6, slots, np.array([1, 3]), 0.5) == 4  # as many as were drafted


def test_online_row_cost_prices_every_row_alike():
    """Each row reads its own experts: no discount past a tile, and no cap on the cutoff."""
    confs = np.full((4, 5), 0.9, dtype=np.float32)
    mgr = make_manager(confs, row_cost=0.4, online_row_cost=True)
    mgr.calibrated_confidence = True
    rows = np.array([1, 4, 16, 17, 33, 40])
    for streams in (1, 4):
        assert mgr._step_cost(rows, num_sampling_requests=streams) == pytest.approx(
            1.0 + 0.4 * rows
        )
    # Four streams without drafts: 4 tokens for a cost of 2.6.
    cutoff = mgr._break_even_cutoff(4 / 2.6, 4, num_requests=4, one_stream=False)
    assert cutoff == pytest.approx(0.4 * 4 / 2.6)
    assert cutoff > adaptive_module.BATCH_CUTOFF_CAP


@pytest.mark.parametrize(("row_cost", "confidence"), [(0.035, 0.01), (0.25, 0.15)])
def test_calibrated_c1_dead_rows_starvation_explores_without_dead_rows(
    row_cost, confidence
):
    """Calibrated c1 delegates pruning to GPU DeadRows (keeping host draft_budget=5);
    when un-shrunk confidences stay below the cutoff for EXPLORE_AFTER_IDLE_STEPS
    steps, one exploration step must disable DeadRows so the estimator can observe
    drafts."""
    idle = adaptive_module.EXPLORE_AFTER_IDLE_STEPS
    confs = np.full((1, 5), confidence, dtype=np.float32)
    mgr = make_manager(confs, row_cost=row_cost)
    mgr.req_states.req_id_to_index = {"r0": 0}
    mgr.calibrated_confidence = True
    mgr._has_admitted_drafts = True
    mgr._confidence_probs = torch.full((1, 5), confidence, dtype=torch.float32)
    mgr._dead_row_cut = torch.zeros(1, dtype=torch.int32)

    dead_enabled = []
    budgets = []
    for _ in range(2 * idle):
        mgr.get_num_tokens({"r0": 6}, {"r0": [1, 2, 3, 4, 5]})
        budgets.append(mgr._batch_budget[2])
        dead = mgr.dead_row_args(torch.zeros(6, dtype=torch.uint8), 1)
        dead_enabled.append(dead is not None)

    assert budgets == [5] * (2 * idle)
    assert dead_enabled == ([True] * (idle - 1) + [False]) * 2


def test_calibrated_c2_dead_rows_starvation_drops_shrink_and_explores():
    """At c2+, stale first-draft shrink must not mask persistent DeadRows
    starvation or waste graph rows; after 2 starved steps host budget drops to 0,
    and at EXPLORE_AFTER_IDLE_STEPS it probes with DeadRows disabled."""
    idle = adaptive_module.EXPLORE_AFTER_IDLE_STEPS
    confs = np.full((2, 5), 0.001, dtype=np.float32)
    mgr = make_manager(confs, row_cost=0.035)
    mgr.req_states.req_id_to_index = {"r0": 0, "r1": 1}
    mgr.req_states.num_computed_tokens_np = np.ones(2, dtype=np.int32)
    mgr.req_states.prefill_len = SimpleNamespace(np=np.ones(2, dtype=np.int32))
    mgr.calibrated_confidence = True
    mgr._confidence_probs = torch.full((2, 5), 0.001, dtype=torch.float32)
    mgr._dead_row_cut = torch.zeros(2, dtype=torch.int32)

    budgets = []
    dead_enabled = []
    for _ in range(idle):
        mgr.get_num_tokens(
            {"r0": 6, "r1": 6}, {"r0": [1, 2, 3, 4, 5], "r1": [1, 2, 3, 4, 5]}
        )
        budget = mgr._batch_budget[2]
        budgets.append(budget)
        mgr._has_admitted_drafts = budget > 0
        dead = mgr.dead_row_args(torch.zeros(2 + budget, dtype=torch.uint8), 2)
        dead_enabled.append(dead is not None)

    # First 2 steps allow transient stale shrink; steps 3..idle-1 drop to budget 0;
    # step idle probes 1 draft per request with DeadRows disabled.
    assert budgets[2:-1] == [0] * (idle - 3)
    assert budgets[-1] == 2
    assert dead_enabled[-1] is False


def test_mixed_copy_and_starved_dspark_explores_dspark_request():
    """CopyDrafter hits must not prevent a starved DSpark request from exploring,
    and the exploration budget must reach past the copy slots to the DSpark slot."""
    idle = adaptive_module.EXPLORE_AFTER_IDLE_STEPS
    confs = np.zeros((2, 16), dtype=np.float32)
    confs[0, :] = 0.95  # CopyDrafter request
    confs[1, :5] = 0.001  # Starved DSpark request
    mgr = make_manager(confs, row_cost=0.035)
    mgr.num_draft_steps = 5
    mgr.req_states.req_id_to_index = {"copy": 0, "dspark": 1}
    mgr.req_states.num_computed_tokens_np = np.ones(2, dtype=np.int32)
    mgr.req_states.prefill_len = SimpleNamespace(np=np.ones(2, dtype=np.int32))
    mgr.calibrated_confidence = True
    mgr._has_admitted_drafts = True
    mgr._confidence_probs = torch.from_numpy(confs.copy())
    mgr._dead_row_cut = torch.zeros(2, dtype=torch.int32)

    # Run idle-1 mixed steps; CopyDrafter activity must not reset DSpark idle.
    for _ in range(idle - 1):
        mgr.get_num_tokens(
            {"copy": 17, "dspark": 6},
            {"copy": list(range(16)), "dspark": [1, 2, 3, 4, 5]},
        )
        assert mgr.dead_row_args(torch.zeros(23, dtype=torch.uint8), 2) is not None

    # A CopyDrafter-only step in between must not clear the accumulated idle count.
    mgr.get_num_tokens({"copy": 17}, {"copy": list(range(16))})
    assert mgr._steps_without_drafts == idle - 1

    # Next mixed step hits EXPLORE_AFTER_IDLE_STEPS: budgets copy(16) + dspark(1)
    # and disables DeadRows so the DSpark slot verifies and grades the estimator.
    mgr.get_num_tokens(
        {"copy": 17, "dspark": 6},
        {"copy": list(range(16)), "dspark": [1, 2, 3, 4, 5]},
    )
    assert mgr._batch_budget[2] >= 17
    assert mgr.dead_row_args(torch.zeros(23, dtype=torch.uint8), 2) is None


def test_dead_rows_estimator_recovers_after_zero_acceptance_burst():
    """End-to-end regression test for the OnlineAcceptanceEstimator <-> DeadRows
    deadlock: a sustained 0%-acceptance request drives calibrated p_0 below tau,
    and subsequent healthy traffic must recover to live multi-draft verification."""
    from spark_ds41.spec_decode.acceptance_estimator import OnlineAcceptanceEstimator

    est = OnlineAcceptanceEstimator.for_confidence_head(
        4, 5, torch.device("cpu"), warm_start=True
    )
    est.reset_for_confidence_head(warm_start=True, with_margin=True)

    confs = np.ones((1, 5), dtype=np.float32)
    mgr = make_manager(confs, row_cost=0.035)
    mgr.req_states.req_id_to_index = {"r0": 0}
    mgr.calibrated_confidence = True
    mgr._has_admitted_drafts = True
    mgr._confidence_probs = torch.ones((1, 5), dtype=torch.float32)
    mgr._dead_row_cut = torch.zeros(1, dtype=torch.int32)

    slots = torch.tensor([0], dtype=torch.int32)
    feat = torch.tensor([4.5, 4.0, 3.8, 3.6, 3.5], dtype=torch.float32)
    last_step_tau = 0.0

    def run_step(true_acc: int) -> tuple[int, bool]:
        nonlocal last_step_tau
        est.features[0] = feat
        probs = torch.sigmoid(est.slope[0] * feat + est.intercepts)
        est.predictions[0] = probs
        mgr._stale_confidences[0].np[0] = probs.numpy()
        mgr.get_num_tokens({"r0": 6}, {"r0": [1, 2, 3, 4, 5]})
        dead = mgr.dead_row_args(torch.zeros(6, dtype=torch.uint8), 1)
        if dead is None:
            cut = 5
            dead_cut = None
        else:
            last_step_tau = float(np.exp(dead.log_tau))
            surv = torch.cumprod(probs, dim=0)
            cut = int((surv >= last_step_tau).sum().item())
            dead_cut = torch.tensor([cut], dtype=torch.int32)
        n_acc = min(cut, true_acc)
        est.step(
            slots,
            torch.tensor([n_acc + 1], dtype=torch.int32),
            torch.tensor([5 - n_acc], dtype=torch.int32),
            dead_row_cut=dead_cut,
        )
        return cut, dead is None

    # Phase 1: sustained 0% acceptance drives p_0 below tau (cut drops to 0).
    saw_zero_cut = False
    for _ in range(1400):
        cut, explored = run_step(true_acc=0)
        if cut == 0 and not explored:
            saw_zero_cut = True
    assert saw_zero_cut
    assert float(torch.sigmoid(est.slope[0] * feat[0] + est.intercepts[0])) < last_step_tau

    # Phase 2: healthy traffic (3 drafts accepted) must recover to non-explore cut>=2.
    recovered_step = None
    for step in range(1, 501):
        cut, explored = run_step(true_acc=3)
        if not explored and cut >= 2:
            recovered_step = step
            break
    assert recovered_step is not None, (
        f"Estimator failed to recover: slope={est.slope.item():.3f}, "
        f"intercepts={est.intercepts.tolist()}"
    )


def test_one_stream_cutoff_follows_the_text():
    """At one price, code earns more tokens a step than prose, so its drafts are cut
    higher; neither loses the drafts that pay."""
    # Real one-stream prose; survival [0.679, 0.392, 0.210, 0.114, 0.069].
    prose = [0.679, 0.577, 0.537, 0.543, 0.600]
    code = [0.88, 0.82, 0.78, 0.75, 0.72, 0.68, 0.65]
    cutoffs = []
    for cond, live in ((prose, 3), (code, 6)):
        confs = np.array([cond], dtype=np.float32)
        mgr = make_manager(confs, row_cost=0.035)
        mgr.req_states.req_id_to_index = {"r0": 0}
        mgr.num_draft_steps = len(cond)
        mgr.calibrated_confidence = True
        for _ in range(150):
            total = mgr.get_num_tokens(
                {"r0": 1 + len(cond)}, {"r0": list(range(len(cond)))}
            )
            assert total == 1 + len(cond)
        cutoffs.append(mgr._step_cutoff)
        assert np.count_nonzero(np.cumprod(cond) >= mgr._step_cutoff) == live
    assert 0.12 < cutoffs[0] < 0.15
    assert cutoffs[1] > 1.4 * cutoffs[0]


def test_one_stream_cutoff_forgets_earlier_steps_when_a_request_joins():
    """Ranks that warmed up differently cut a request's drafts at the same survival:
    a rank that keeps a row another one drops would verify it on half an answer."""
    cond = [0.679, 0.577, 0.537, 0.543, 0.600]
    cutoffs = []
    for earlier in ([], [0.99] * 40, [0.2] * 7):
        mgr = make_manager(np.array([cond], dtype=np.float32), row_cost=0.035)
        mgr.req_states.req_id_to_index = {"r0": 0}
        mgr.num_draft_steps = len(cond)
        mgr.calibrated_confidence = True
        mgr._pending_resets, mgr._new_rows = [], []
        stale = mgr._stale_confidences[mgr._stale_idx]
        for confidence in earlier:
            stale.np[0] = confidence
            mgr.get_num_tokens({"r0": 6}, {"r0": [0] * 5})
        mgr.add_request(0)
        stale.np[0] = cond
        seen = []
        for _ in range(30):
            mgr.get_num_tokens({"r0": 6}, {"r0": [0] * 5})
            seen.append(mgr._step_cutoff)
        cutoffs.append(seen)
    assert cutoffs[0] == cutoffs[1] == cutoffs[2]


@pytest.mark.parametrize("num_reqs", [1, 4])
def test_requests_learn_from_the_tokens_the_scheduler_counts(num_reqs):
    """A request whose every draft is accepted ends up shifted up, one whose drafts are
    all refused ends up shifted down, and a joining request starts over."""
    confs = np.full((num_reqs, 5), 0.6, dtype=np.float32)
    for grown, sign in ((6, 1.0), (1, -1.0)):
        mgr = make_manager(confs.copy(), row_cost=0.035)
        mgr._calibration = RequestCalibration(num_reqs)
        mgr._pending_resets, mgr._new_rows = [], []
        mgr.num_draft_steps = 5
        mgr.req_states.req_id_to_index = {f"r{i}": i for i in range(num_reqs)}
        mgr.calibrated_confidence = True
        for _ in range(40):
            mgr.get_num_tokens(
                {f"r{i}": 6 for i in range(num_reqs)},
                {f"r{i}": [0] * 5 for i in range(num_reqs)},
            )
            mgr.req_states.num_computed_tokens_np += grown
        assert np.all(np.sign(mgr._calibration.shift) == sign)
        mgr.add_request(0)
        assert mgr._calibration.shift[0] == 0.0
        assert np.all(np.sign(mgr._calibration.shift[1:]) == sign)


def test_corrected_confidences_move_by_the_requests_log_odds(monkeypatch):
    monkeypatch.setattr(
        adaptive_module, "async_tensor_h2d", lambda v, **_: torch.tensor(v)
    )
    mgr = make_manager(np.full((3, 5), 0.6, dtype=np.float32), row_cost=0.035)
    probs = torch.tensor([[0.2, 0.9, 0.0, 1.0], [0.2, 0.9, 0.0, 1.0]])
    before = probs.clone()

    # Without a record, and before any request has one, nothing changes.
    mgr.correct_confidences(probs, np.array([2, 0]))
    mgr._calibration = RequestCalibration(3)
    mgr.correct_confidences(probs, np.array([2, 0]))
    assert torch.equal(probs, before)

    # Batch row 0 is slot 2. A draft that was not made stays 0, a certain one 1.
    mgr._calibration.shift[2] = 1.0
    mgr.correct_confidences(probs, np.array([2, 0]))
    want = torch.sigmoid(torch.logit(before[0, :2]) + 1.0)
    assert torch.allclose(probs[0, :2], want)
    assert probs[0, 2:].tolist() == [0.0, 1.0]
    assert torch.allclose(probs[1], before[1])


def test_runner_binds_the_confidence_correction_to_the_drafter():
    from spark_ds41.runner.mixin import SparkModelRunnerMixin

    mgr = make_manager(np.full((1, 5), 0.6, dtype=np.float32), row_cost=0.035)
    drafter = SimpleNamespace(confidence_correction=None)
    runner = SimpleNamespace(adaptive_verification=mgr, speculator=drafter)
    SparkModelRunnerMixin._bind_adaptive_verification(runner)
    assert drafter.confidence_correction == mgr.correct_confidences

    # A drafter without confidences has nothing to correct.
    plain = SimpleNamespace()
    runner = SimpleNamespace(adaptive_verification=mgr, speculator=plain)
    SparkModelRunnerMixin._bind_adaptive_verification(runner)
    assert not hasattr(plain, "confidence_correction")


def test_a_short_block_is_budgeted_as_if_no_longer_one_were_configured():
    """With seven drafts configured, a step the scheduler gave five is the five-draft
    step: the same rows, budget and cutoff, whatever the confidences past the block."""
    confs = np.full((2, 16), 0.90, dtype=np.float32)
    mgr = make_manager(confs, row_cost=0.035)
    mgr.num_draft_steps = 7
    short = make_manager(confs[:, :5].copy(), row_cost=0.035)
    short.num_draft_steps = 5
    for manager in (mgr, short):
        manager.req_states.req_id_to_index = {"r0": 0, "r1": 1}
        manager.calibrated_confidence = True

    assert mgr.get_num_tokens({"r0": 6}, {"r0": list(range(5))}) == 6
    assert short.get_num_tokens({"r0": 6}, {"r0": list(range(5))}) == 6
    assert mgr._batch_budget[2] == short._batch_budget[2] == 5
    assert mgr._step_cutoff == pytest.approx(short._step_cutoff)

    # The longer block, and a copy longer than either.
    assert mgr.get_num_tokens({"r0": 8}, {"r0": list(range(7))}) == 8
    assert mgr._batch_budget[2] == 7
    assert mgr._batch_max_query_len == 8
    assert mgr.get_num_tokens({"r0": 17}, {"r0": list(range(16))}) > 8


def test_spark_mixin_init_subclass_wraps_shadowed_runner_hooks():
    """GPUModelRunner inherits from SparkModelRunnerMixin, so __init_subclass__
    must wrap profile_adaptive_verification, prepare_inputs, and sample_tokens
    to bind the confidence correction, tighten dispatch max_query_len, mark
    contiguous logits rows, and launch async context projection."""
    from spark_ds41.runner.mixin import SparkModelRunnerMixin
    from spark_ds41.spec_decode.dspark import DSparkSpeculator

    dispatched: list[int | None] = []
    ctx_events: list[str] = []

    class DummyCGMgr:
        def dispatch(
            self,
            num_reqs,
            num_tokens,
            uniform_token_count,
            num_active_loras,
            max_query_len=None,
            num_ubatches=1,
        ):
            dispatched.append(max_query_len)
            return SimpleNamespace(num_tokens=num_tokens, max_query_len=max_query_len)

    class DummyRunner(SparkModelRunnerMixin):
        def profile_adaptive_verification(self) -> None:
            pass

        def prepare_inputs(self):
            return SimpleNamespace(
                has_prefill=False,
                num_tokens=6,
                logits_indices=torch.arange(6),
            )

        def sample_tokens(self, grammar_output):
            ctx_events.append("orig_sample")
            return "ok"

    spec = object.__new__(DSparkSpeculator)
    spec.num_speculative_steps = 7
    spec.num_query_per_req = 8
    spec.max_num_reqs = 4
    spec.sample_from_anchor = False
    spec.draft_logits = None
    spec.acceptance_estimator = SimpleNamespace()
    spec.use_confidence_head = True
    spec._init_slot_state(torch.device("cpu"))
    spec.confidence_correction = None
    spec.start_async_context_projection = lambda aux, n: (
        ctx_events.append(f"start:{n}") or True
    )
    spec.finish_async_context_projection = lambda: ctx_events.append("finish")

    confs = np.full((2, 7), 0.90, dtype=np.float32)
    mgr = make_manager(confs, row_cost=0.035)
    mgr.num_draft_steps = 7
    mgr.req_states.req_id_to_index = {"r0": 0, "r1": 1}
    mgr.calibrated_confidence = True

    runner = DummyRunner()
    runner.adaptive_verification = mgr
    runner.speculator = spec
    runner.cudagraph_manager = DummyCGMgr()
    runner.draft_context = nullcontext
    runner.execute_model_state = SimpleNamespace(
        aux_hidden_states=[torch.zeros(6, 4)],
        input_batch=SimpleNamespace(num_tokens=6),
    )

    runner.profile_adaptive_verification()
    assert spec.confidence_correction == mgr.correct_confidences
    assert mgr.get_num_tokens({"r0": 6}, {"r0": list(range(5))}) == 6
    assert mgr._batch_max_query_len == 6
    runner.cudagraph_manager.dispatch(1, 6, None, 0, max_query_len=8)
    assert dispatched == [6]

    prepared = []
    mgr.step_prepared = lambda: prepared.append(True)
    batch = runner.prepare_inputs()
    assert getattr(batch, "_logits_rows_contiguous", False) is True
    assert prepared == [True]

    assert runner.sample_tokens(None) == "ok"
    assert ctx_events == ["start:6", "orig_sample", "finish"]


EOS = 1


@pytest.mark.parametrize(
    ("options", "ignore_eos", "ids"),
    [
        ({}, False, [EOS]),
        ({}, True, []),
        ({"min_tokens": 4}, False, []),
        ({"stop_token_ids": [50, 7]}, False, [EOS, 7, 50]),
        ({"stop_token_ids": [50, 7]}, True, [7, 50]),
        ({"stop_token_ids": [EOS]}, True, [EOS]),
        ({"stop_token_ids": [50], "min_tokens": 1}, True, []),
        ({"stop": ["END", "."]}, False, [EOS]),
        ({"stop": ["END"]}, True, []),
        ({"stop_token_ids": list(range(20, 40))}, False, [EOS, *range(20, 27)]),
    ],
)
def test_only_what_ends_the_answer_for_the_scheduler_is_a_stop_token(
    options, ignore_eos, ids
):
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.utils import check_stop

    params = SamplingParams(max_tokens=100, ignore_eos=ignore_eos, **options)
    params.update_from_generation_config({}, EOS)
    row = adaptive_module.stop_token_row(params)
    assert len(row) == adaptive_module.STOP_COLUMNS
    assert row == ids + [-1] * (len(row) - len(ids))
    for token in ids:
        request = SimpleNamespace(
            pooling_params=None, sampling_params=params, output_token_ids=[5, token],
            num_tokens=10, num_output_tokens=2, max_tokens=100, status=None,
            stop_reason=None,
        )  # fmt: skip
        assert check_stop(request, max_model_len=1000)
    assert adaptive_module.stop_token_row(None) == [-1] * len(row)


class _Table:
    """A staged table on the host."""

    def __init__(self, rows):
        self.gpu = torch.full((rows, adaptive_module.STOP_COLUMNS), 99)
        self.staged = []

    def stage_write(self, row, start, values):
        self.staged.append((row, start, list(values)))

    def apply_write(self):
        for row, start, values in self.staged:
            self.gpu[row, start : start + len(values)] = torch.tensor(values)
        self.staged.clear()


def test_a_new_request_replaces_its_slots_stop_tokens():
    from vllm.sampling_params import SamplingParams

    manager = make_manager(np.ones((2, 5), dtype=np.float32), row_cost=0.035)
    manager._stops = _Table(2)
    manager._new_rows = []
    drafter = SimpleNamespace(confidence_correction=None, set_stop_tokens=None)
    from spark_ds41.runner.mixin import SparkModelRunnerMixin

    SparkModelRunnerMixin._bind_adaptive_verification(
        SimpleNamespace(adaptive_verification=manager, speculator=drafter)
    )
    for params, first in (
        (SamplingParams(stop_token_ids=[50, 7]), [7, 50, -1]),
        (SamplingParams(ignore_eos=True), [-1, -1, -1]),
    ):
        drafter.set_stop_tokens(1, params)
        manager.apply_staged_writes()
        assert manager._stops.gpu[1, :3].tolist() == first
    assert manager._stops.gpu[0].tolist() == [99] * adaptive_module.STOP_COLUMNS


def test_a_step_without_a_cutoff_still_cuts_at_stop_tokens():
    manager = make_manager(np.ones((2, 5), dtype=np.float32), row_cost=0.035)
    manager._batch_draft_capacity = torch.tensor([5, 4], dtype=torch.int32)
    manager._confidence_probs = torch.ones((2, 5), dtype=torch.float32)
    manager._dead_row_cut = torch.tensor([3, 5], dtype=torch.int32)
    manager._step_cutoff = 0.0
    assert manager.dead_row_args(torch.zeros(12, dtype=torch.bool), 2) is None

    manager._stops = _Table(2)
    manager._step_cutoff = 0.0
    dead = manager.dead_row_args(torch.zeros(12, dtype=torch.bool), 2)
    assert dead.log_tau == -float("inf")
    assert dead.stops is manager._stops.gpu
    manager._step_cutoff = 0.25
    dead = manager.dead_row_args(torch.zeros(12, dtype=torch.bool), 2)
    assert np.exp(dead.log_tau) == pytest.approx(0.25)
    # A step that verifies no draft runs the plain kernel, as before.
    manager._has_admitted_drafts = False
    assert manager.dead_row_args(torch.zeros(12, dtype=torch.bool), 2) is None
