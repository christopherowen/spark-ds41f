# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A modular MoE kernel's output outlives the call, so it never lives in the
workspace arena it was handed: the arena's views are reused by the next lease.

DeepSeek V4.1 at TP1 (no all-reduce to copy the output) previously returned the
routed experts' output from ``workspace[2]``; the next decoder layer's mHC entry
leased its scratch from the same bytes and overwrote that output while reading
it. Also verify ``FusedMoEKernelModularImpl`` honors ``fused_experts.output_dtype``
(e.g., FP32 unreduced combine output) when allocating both workspace buffers and
the caller-facing output tensor.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.v1.worker import workspace as ws


def _impl(output_dtype: torch.dtype = torch.bfloat16):
    impl = object.__new__(mk.FusedMoEKernelModularImpl)
    impl.fused_experts = SimpleNamespace(
        output_dtype=output_dtype,
        output_hidden_dim=lambda hidden_dim: hidden_dim,
    )

    def prepare(hidden, weights, ids, *rest, **kwargs):
        return hidden, None, None, ids, weights

    impl._prepare = prepare

    def fused_experts(*, output_alias=None, output=None, **kwargs):
        target = output_alias if output_alias is not None else output
        assert target is not None
        target.fill_(1.0)
        return target

    impl._fused_experts = fused_experts
    impl._finalize = lambda output, fused_out, *rest, **kwargs: output
    return impl


@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float32])
def test_output_is_not_a_workspace_view(monkeypatch, output_dtype: torch.dtype):
    rows, hidden = 6, 64
    states = torch.randn(rows, hidden, dtype=torch.bfloat16)
    elem_bytes = torch.tensor([], dtype=output_dtype).element_size()
    size = rows * hidden * elem_bytes
    arena = torch.zeros(2 * size, dtype=torch.uint8)

    manager = ws.WorkspaceManager(torch.device("cpu"))
    monkeypatch.setattr(ws, "dbo_current_ubatch_id", lambda: 0)
    monkeypatch.setattr(mk, "current_workspace_manager", lambda: manager)
    # Seed the workspace arena so any workspace-backed view lives inside manager._current_workspaces[0]
    (seeded,) = manager.get_simultaneous(((2 * size,), torch.uint8))
    seeded.zero_()

    out = _impl(output_dtype=output_dtype).apply(
        states,
        torch.empty(4, 1),
        torch.empty(4, 1),
        torch.zeros(rows, 2, dtype=torch.int64),
        torch.ones(rows, 2),
        activation=MoEActivation.SILU,
        global_num_experts=4,
        expert_map=None,
        apply_router_weight_on_input=False,
    )
    assert out.shape == states.shape
    assert out.dtype == output_dtype
    assert bool((out == 1).all())

    low, high = seeded.data_ptr(), seeded.data_ptr() + seeded.numel()
    assert not low <= out.data_ptr() < high
    assert not arena.data_ptr() <= out.data_ptr() < arena.data_ptr() + arena.numel()
    # Subsequent workspace reuse leaves the output intact.
    seeded.fill_(0xFF)
    arena.fill_(0xFF)
    assert bool((out == 1).all())


@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float32])
def test_allocate_buffers_uses_fused_experts_output_dtype(
    monkeypatch, output_dtype: torch.dtype
):
    rows, hidden = 6, 64

    class _Experts:
        a2_scale = None

        def __init__(self, out_dtype: torch.dtype):
            self.output_dtype = out_dtype

        def workspace_dtype(self, dtype):
            return dtype

        def finalize_weight_and_reduce_impl(self):
            return None

        def workspace_shapes(self, M, N, K, *rest):
            return (0,), (96,), (M, K)

    impl = object.__new__(mk.FusedMoEKernelModularImpl)
    impl.fused_experts = _Experts(output_dtype)
    impl.prepare_finalize = SimpleNamespace(
        allocate_fused_expert_output=lambda *a, **kw: None
    )
    manager = ws.WorkspaceManager(torch.device("cpu"))
    monkeypatch.setattr(ws, "dbo_current_ubatch_id", lambda: 0)
    monkeypatch.setattr(mk, "current_workspace_manager", lambda: manager)
    monkeypatch.setattr(mk.current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(mk.current_platform, "is_rocm", lambda: False)

    _, _, fused_out, _ = impl._allocate_buffers(
        impl.fused_experts.output_dtype,
        torch.device("cpu"),
        rows,
        rows,
        128,
        hidden,
        2,
        4,
        4,
        None,
        MoEActivation.SILU,
    )
    assert fused_out.shape == (rows, hidden)
    assert fused_out.dtype == output_dtype
