# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.gpu.async_utils import AsyncOutput
from vllm.v1.worker.gpu.sample.output import SamplerOutput


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA streams")
@pytest.mark.parametrize(
    "deferred", [True, False], ids=["deferred-delivery", "cuda-copy"]
)
def test_verified_counts_belong_to_output_step(monkeypatch, deferred):
    """A subsequent verifier step may reuse capacity storage before CPU delivery."""
    main_stream = torch.cuda.current_stream()
    copy_stream = torch.cuda.Stream()
    capacities = torch.tensor([3, 1], dtype=torch.int32, device="cuda")
    sampled_ids = torch.tensor([[7, 8, 9, 10], [11, 12, -1, -1]], device="cuda")
    num_sampled = torch.tensor([4, 2], dtype=torch.int32, device="cuda")
    pending_copies = []

    def defer_copy(source):
        # Delay CPU delivery deterministically, without relying on GPU timing.
        # A reference is deliberately retained to test storage ownership, not
        # allocator lifetime; production enqueues these copies on copy_stream.
        destination = torch.empty_like(source, device="cpu").numpy()
        pending_copies.append((source, destination))
        return destination

    if deferred:
        monkeypatch.setattr(
            "vllm.v1.worker.gpu.async_utils.async_copy_to_np", defer_copy
        )
    else:
        torch.accelerator.synchronize()
        with torch.cuda.stream(copy_stream):
            torch.cuda._sleep(100_000_000)
    output = AsyncOutput(
        model_runner_output=ModelRunnerOutput(
            req_ids=["a", "b"],
            sampled_token_ids=[],
            logprobs=None,
            prompt_logprobs_dict={},
        ),
        sampler_output=SamplerOutput(sampled_ids, None, None, num_sampled, torch.zeros_like(num_sampled)),
        num_sampled_tokens=num_sampled,
        main_stream=main_stream,
        copy_stream=copy_stream,
        num_verified_tokens_per_req=capacities,
    )
    capacities.copy_(torch.tensor([0, 2], dtype=torch.int32, device="cuda"))
    torch.accelerator.synchronize()
    for source, destination in pending_copies:
        destination[:] = source.cpu().numpy()
    result = output.get_output()
    assert result.sampled_token_ids == [[7, 8, 9, 10], [11, 12]]
    assert result.num_verified_tokens_per_req == [3, 1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA streams")
def test_async_output_ring_and_deferred_copy_coalescing():
    """AsyncOutputRing + defer_copy coalesces D2H copies with attach_copy_draft_alloc
    using persistent blocking events and contiguous pinned slices."""
    from vllm.v1.worker.gpu import async_utils

    class _AllocBuf:
        def __init__(self, size: int) -> None:
            self.gpu = torch.zeros(size, dtype=torch.int32, device="cuda")
            self.cpu = torch.zeros(size, dtype=torch.int32, pin_memory=True)
            self.np = self.cpu.numpy()

        def copy_to_cpu(self, n: int) -> None:
            self.cpu[:n].copy_(self.gpu[:n], non_blocking=True)

    ring_cls = getattr(async_utils, "AsyncOutputRing", None)
    assert ring_cls is not None
    ring = ring_cls(max_num_reqs=8, max_sampled_cols=12, ring_size=4)
    slot = ring.next_slot()

    main_stream = torch.cuda.current_stream()
    copy_stream = torch.Stream()
    sampled_ids = torch.tensor(
        [[101, 102, 103, -1], [201, 202, -1, -1], [301, -1, -1, -1]],
        dtype=torch.int64,
        device="cuda",
    )
    num_sampled = torch.tensor([3, 2, 1], dtype=torch.int32, device="cuda")
    verified = torch.tensor([3, 2, 0], dtype=torch.int32, device="cuda")
    alloc_buf = _AllocBuf(8)
    alloc_buf.gpu[:3].copy_(torch.tensor([4, 2, 5], dtype=torch.int32, device="cuda"))
    alloc_event = torch.Event(blocking=True)

    output = AsyncOutput(
        model_runner_output=ModelRunnerOutput(
            req_ids=["r0", "r1", "r2"],
            sampled_token_ids=[],
            logprobs=None,
            prompt_logprobs_dict={},
        ),
        sampler_output=SamplerOutput(
            sampled_ids, None, None, num_sampled, torch.zeros_like(num_sampled)
        ),
        num_sampled_tokens=num_sampled,
        main_stream=main_stream,
        copy_stream=copy_stream,
        num_verified_tokens_per_req=verified,
        output_slot=slot,
        pre_cloned_counts=True,
        defer_copy=True,
    )
    assert output.sampled_token_ids is None
    output.attach_copy_draft_alloc(
        alloc_buf,
        copy_stream,
        main_stream,
        num_reqs=3,
        alloc_event=alloc_event,
    )
    result = output.get_output()
    assert result.sampled_token_ids == [[101, 102, 103], [201, 202], [301]]
    assert result.num_verified_tokens_per_req == [3, 2, 0]
    assert result.copy_draft_alloc == [4, 2, 5]
