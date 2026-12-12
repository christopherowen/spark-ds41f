# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120/SM121 TileLang GPU sampler extension tests:
- Gumbel-max processed target warmup & FP64 rejection;
- Seeded filtered target kernel reuse & in-kernel temperature fast paths;
- Thinking-budget marker cache reset & zero-overhead forced reasoning end;
- TileLang trace-replay & compact sampling-mask parity against Triton."""

import numpy as np
import pytest
import torch

pytest.importorskip("triton")
pytest.importorskip("tilelang")
if not torch.cuda.is_available():
    pytest.skip(
        "CUDA required for GPU sampler extension tests",
        allow_module_level=True,
    )

from spark_ds41.sampling import (
    thinking_budget,
    tilelang_sampling,
    tilelang_thinking,
)
from spark_ds41.sampling.gumbel import (
    gumbel_sample,
    register_sampling_warmups,
    warmup_processed_gumbel,
)
from spark_ds41.sampling.rejection_sampler import RejectionSampler
from spark_ds41.sampling.sampler import Sampler
from spark_ds41.sampling.thinking_budget import ThinkingBudgetState
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.sample.output import (
    SamplingMaskTensors,
    _compact_sampling_mask_kernel,
)
from vllm.v1.worker.gpu.sample.trace_replay import (
    _trace_replay_kernel,
    apply_trace_tokens,
)
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample
from vllm.v1.worker.gpu.states import RequestState

DEVICE = torch.device("cuda")
START = 90
END = 91
VOCAB_SIZE = 128

_SM12X = pytest.mark.skipif(
    not current_platform.is_device_capability_family(120),
    reason="TileLang sampler kernels target SM120/SM121",
)


class MockReasoningConfig:
    reasoning_start_token_ids = [START]
    reasoning_end_token_ids = [END]
    natural_reasoning_end_token_ids = [END]


def _make_sampler() -> Sampler:
    from types import SimpleNamespace

    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=16,
        num_speculative_steps=1,
        vocab_size=VOCAB_SIZE,
        device=DEVICE,
    )
    return Sampler(
        max_num_reqs=4,
        vocab_size=VOCAB_SIZE,
        device=DEVICE,
        req_states=req_states,
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(seed=0), reasoning_config=MockReasoningConfig()
        ),
    )


def _make_req_states(tokens: list[int], prompt_len: int = 1) -> RequestState:
    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=max(64, len(tokens) + 1),
        max_num_batched_tokens=16,
        num_speculative_steps=4,
        vocab_size=VOCAB_SIZE,
        device=DEVICE,
    )
    req_states.add_request(
        req_id="req",
        prompt_len=prompt_len,
        all_token_ids=tokens,
        num_computed_tokens=len(tokens),
        max_tokens=32,
    )
    req_states.apply_staged_writes()
    return req_states


def _triton_apply_thinking_budget(
    logits,
    req_ids,
    expanded_idx_mapping,
    thinking_token_budget,
    all_token_ids,
    total_len,
    input_ids,
    expanded_local_pos,
    cached_last_start,
    cached_last_end,
    cached_scan_pos,
    reasoning_start_token_ids,
    natural_reasoning_end_token_ids,
    reasoning_end_token_ids,
):
    """The Triton kernels the TileLang ones replaced, launched as the sampler did."""
    from spark_ds41.sampling.thinking_budget import _COLD_SCAN_BLOCK
    from tests._triton_refs import (
        _thinking_budget_kernel,
        _update_committed_marker_cache_kernel,
    )

    start_len = reasoning_start_token_ids.shape[0]
    natural_end_len = natural_reasoning_end_token_ids.shape[0]
    _update_committed_marker_cache_kernel[(req_ids.shape[0],)](
        req_ids,
        thinking_token_budget,
        all_token_ids,
        all_token_ids.stride(0),
        total_len,
        cached_last_start,
        cached_last_end,
        cached_scan_pos,
        reasoning_start_token_ids,
        natural_reasoning_end_token_ids,
        START_LEN=start_len,
        NATURAL_END_LEN=natural_end_len,
        MAX_LEN=max(start_len, natural_end_len),
        BLOCK=_COLD_SCAN_BLOCK,
    )
    _thinking_budget_kernel[(logits.shape[0],)](
        logits,
        logits.stride(0),
        expanded_idx_mapping,
        thinking_token_budget,
        all_token_ids,
        all_token_ids.stride(0),
        total_len,
        input_ids,
        expanded_local_pos,
        cached_last_start,
        cached_last_end,
        reasoning_start_token_ids,
        natural_reasoning_end_token_ids,
        reasoning_end_token_ids,
        START_LEN=start_len,
        NATURAL_END_LEN=natural_end_len,
        END_LEN=reasoning_end_token_ids.shape[0],
    )


# --------------------------- Gumbel sampling --------------------------------


@pytest.mark.parametrize("vocab_size", [257, 129280])
def test_processed_gumbel_warmup_covers_seeded_target_sampling(vocab_size):
    """Explicitly seeded FP32 requests must not JIT after server warmup."""
    device = DEVICE
    warmup_processed_gumbel(vocab_size, device)
    torch.accelerator.synchronize()
    compiled = set(tilelang_sampling._KERNELS)
    for rows in (1, 2, 7, 8, 16, 31):
        logits = torch.zeros(rows, vocab_size, device=device)
        # InputBatch uses np.intp / torch.int64 request mappings.
        mapping = torch.zeros(rows, dtype=torch.int64, device=device)
        temperature = torch.ones(1, device=device)
        seed = torch.tensor([43], dtype=torch.int64, device=device)
        position = torch.arange(rows, dtype=torch.int64, device=device)
        sampled = gumbel_sample(
            logits,
            mapping,
            temperature,
            seed,
            position,
            apply_temperature=False,
            is_drafting=False,
        )
        assert sampled.shape == (rows,)
        assert ((sampled >= 0) & (sampled < vocab_size)).all()
    torch.accelerator.synchronize()
    assert set(tilelang_sampling._KERNELS) == compiled, (
        "seeded target sampling compiled after sampler warmup"
    )


def test_fp64_draw_is_rejected():
    """The TileLang sampler draws in FP32 only: use_fp64_gumbel fails at
    startup, and a direct FP64 call fails rather than drawing in FP32."""
    with pytest.raises(ValueError, match="FP32 only"):
        register_sampling_warmups(
            logits=((torch.bfloat16, 1024),),
            processed_logits_strides=(1024,),
            vocab_size=1024,
            use_fp64=True,
        )
    logits = torch.zeros(1, 1024, device=DEVICE)
    zeros = torch.zeros(1, dtype=torch.int64, device=DEVICE)
    with pytest.raises(ValueError, match="FP32 only"):
        gumbel_sample(
            logits,
            zeros,
            torch.ones(1, device=DEVICE),
            zeros,
            zeros,
            apply_temperature=False,
            is_drafting=False,
            use_fp64=True,
        )


# --------------------------- Sampler flags & fast paths ---------------------


def test_runner_config_enables_zero_budget_and_clears_on_slot_reuse():
    sampler = _make_sampler()
    for budget in (0, 50, None):
        sampler.add_request(
            0, 1, SamplingParams(temperature=0, thinking_token_budget=budget)
        )
        sampler.apply_staged_writes()
        state = sampler.thinking_budget_state
        assert state.enabled
        assert state.configured_budget[0] == (-1 if budget is None else budget)
        assert bool(sampler.may_mask_logits[0]) == (budget is not None)


def test_seeded_filtered_sampler_uses_precompiled_target_kernel():
    """Exercise real UVA sampling states and the InputBatch int64 mapping ABI: the
    seeded target sampling of processed logits launches the Gumbel kernel the warmup
    compiled, and no other."""
    sampler = _make_sampler()
    warmup_processed_gumbel(VOCAB_SIZE, DEVICE)

    def gumbel_kernels():
        factory = id(tilelang_sampling.gumbel_sample_kernel)
        return {key for key in tilelang_sampling._KERNELS if key[0] == factory}

    compiled = gumbel_kernels()
    for req_idx in (0, 3):
        sampler.add_request(
            req_idx, 1, SamplingParams(temperature=1, top_p=0.95, seed=43)
        )
        sampler.apply_staged_writes()
        mapping_np = np.array([req_idx], dtype=np.intp)
        mapping = torch.from_numpy(mapping_np).to(DEVICE)
        logits = torch.zeros((1, VOCAB_SIZE), dtype=torch.bfloat16, device=DEVICE)
        position = torch.ones(1, dtype=torch.int64, device=DEVICE)
        input_ids = torch.ones(1, dtype=torch.int32, device=DEVICE)
        local_position = torch.zeros(1, dtype=torch.int32, device=DEVICE)
        sampled, processed = sampler.sample(
            logits,
            mapping,
            mapping,
            mapping_np,
            position,
            input_ids,
            local_position,
        )
        assert processed.dtype == torch.float32
        assert sampled.shape == (1,)
    torch.accelerator.synchronize()
    assert gumbel_kernels() == compiled, (
        "seeded filtered sampling compiled a Gumbel kernel after target warmup"
    )


def test_temperature_only_sampling_skips_fp32_copy_and_matches_fp32_path(monkeypatch):
    sampler = _make_sampler()
    sampler.add_request(0, 1, SamplingParams(temperature=0.0, seed=11))
    sampler.add_request(1, 1, SamplingParams(temperature=1.0, seed=22))
    sampler.add_request(2, 1, SamplingParams(temperature=0.6, seed=33))
    sampler.apply_staged_writes()

    assert sampler.needs_logits_processing[2]
    assert not sampler.needs_non_temperature_logits_processing[2]

    mapping_np = np.array([0, 1, 2], dtype=np.intp)
    mapping = torch.from_numpy(mapping_np).to(DEVICE)
    gen = torch.Generator(device=DEVICE).manual_seed(1234)
    logits = torch.randn((3, VOCAB_SIZE), generator=gen, device=DEVICE).to(
        torch.bfloat16
    )
    position = torch.tensor([5, 6, 7], dtype=torch.int64, device=DEVICE)
    input_ids = torch.ones(3, dtype=torch.int32, device=DEVICE)
    local_position = torch.zeros(3, dtype=torch.int32, device=DEVICE)

    ref_processed = sampler.apply_sampling_params(
        logits,
        mapping,
        mapping,
        mapping_np,
        position,
        input_ids,
        local_position,
        skip_top_k_top_p=True,
    )
    assert ref_processed.dtype == torch.float32
    ref_sampled = gumbel_sample(
        ref_processed,
        mapping,
        sampler.sampling_states.temperature.gpu,
        sampler.sampling_states.seeds.gpu,
        position,
        apply_temperature=False,
        is_drafting=False,
    )

    def forbid_temp(*args, **kwargs):
        raise AssertionError("standalone apply_temperature should be skipped")

    monkeypatch.setattr(sampler.sampling_states, "apply_temperature", forbid_temp)
    sampled, processed = sampler.sample(
        logits,
        mapping,
        mapping,
        mapping_np,
        position,
        input_ids,
        local_position,
    )
    torch.accelerator.synchronize()

    assert processed.data_ptr() == logits.data_ptr()
    assert processed.dtype == torch.bfloat16
    assert torch.equal(sampled, ref_sampled)


def test_temperature_only_block_verification_skips_fp32_copy_and_matches(monkeypatch):
    sampler = _make_sampler()
    sampler.add_request(0, 1, SamplingParams(temperature=0.0, seed=101))
    sampler.add_request(1, 1, SamplingParams(temperature=0.6, seed=202))
    sampler.add_request(2, 1, SamplingParams(temperature=1.3, seed=303))
    sampler.apply_staged_writes()

    rs = RejectionSampler.__new__(RejectionSampler)
    rs.sampler = sampler
    rs.watermark_key = None
    rs.sink = None
    rs.num_speculative_steps = 3
    rs.num_draft_steps = 3
    rs.enable_adaptive_verification = False
    rs.use_block_verification = True
    rs.synthetic_conditional_rates = None

    idx_mapping_np = np.array([0, 1, 2], dtype=np.intp)
    idx_mapping = torch.from_numpy(idx_mapping_np).to(DEVICE)
    cu_num_logits = torch.tensor([0, 4, 8, 12], dtype=torch.int32, device=DEVICE)
    expanded_idx_mapping = idx_mapping.repeat_interleave(4)
    expanded_local_pos = torch.tensor(
        [0, 1, 2, 3] * 3, dtype=torch.int32, device=DEVICE
    )
    pos = torch.arange(12, dtype=torch.int64, device=DEVICE)

    gen = torch.Generator(device=DEVICE).manual_seed(5678)
    logits = (
        torch.randn((12, VOCAB_SIZE), generator=gen, device=DEVICE) * 3.0
    ).to(torch.bfloat16)
    draft_sampled = torch.randint(
        0, VOCAB_SIZE, (12,), generator=gen, dtype=torch.int32, device=DEVICE
    )
    for r in range(11):
        logits[r, draft_sampled[r + 1]] += 4.0

    ref_processed = sampler.apply_sampling_params(
        logits,
        expanded_idx_mapping,
        idx_mapping,
        idx_mapping_np,
        pos,
        draft_sampled,
        expanded_local_pos,
    )
    assert ref_processed.dtype == torch.float32
    ref_sampled, ref_num_sampled = rejection_sample(
        ref_processed,
        None,
        draft_sampled,
        cu_num_logits,
        pos,
        idx_mapping,
        expanded_idx_mapping,
        expanded_local_pos,
        sampler.sampling_states.temperature.gpu,
        sampler.sampling_states.seeds.gpu,
        rs.num_speculative_steps,
        None,
        use_fp64=False,
        use_block_verification=True,
    )

    def forbid_temp(*args, **kwargs):
        raise AssertionError("standalone apply_temperature should be skipped")

    monkeypatch.setattr(sampler.sampling_states, "apply_temperature", forbid_temp)
    processed, sampled, num_sampled = rs._verify(
        logits,
        None,
        draft_sampled,
        pos,
        cu_num_logits,
        idx_mapping,
        idx_mapping_np,
        expanded_idx_mapping,
        expanded_local_pos,
    )
    torch.accelerator.synchronize()

    assert processed.data_ptr() == logits.data_ptr()
    assert processed.dtype == torch.bfloat16
    assert torch.equal(num_sampled, ref_num_sampled)
    for req in range(3):
        n = int(num_sampled[req].item())
        assert torch.equal(sampled[req, :n], ref_sampled[req, :n])


# --------------------------- Thinking budget --------------------------------


def _reset_rows(case: str, states: int, gen: torch.Generator) -> list[int]:
    if case == "one":
        return [states - 1]
    if case == "repeated":
        return [0, 3, 0]
    if case == "negative":
        return [-1, 2, -states]
    # More requests than a block's threads, negative ones and repeats among them.
    return torch.randint(-states, states, (300,), generator=gen).tolist()


@_SM12X
@pytest.mark.parametrize("index_dtype", [torch.int64, torch.int32])
@pytest.mark.parametrize("states", [4, 512])
@pytest.mark.parametrize("case", ["one", "repeated", "negative", "many"])
def test_marker_cache_reset_matches_index_fill(index_dtype, states, case):
    """New budgeted requests' marker caches, reset as the three index_fill_ calls
    reset them (start and end -1, scan position 0): repeated requests, a negative
    index wrapping, every other slot kept."""
    gen = torch.Generator().manual_seed(states)
    caches = [
        torch.randint(-5, 1 << 20, (states,), generator=gen, dtype=torch.int32).to(
            DEVICE
        )
        for _ in range(3)
    ]
    idx = torch.tensor(_reset_rows(case, states, gen), dtype=index_dtype, device=DEVICE)
    expected = [cache.clone() for cache in caches]
    expected[0].index_fill_(0, idx.long(), -1)
    expected[1].index_fill_(0, idx.long(), -1)
    expected[2].index_fill_(0, idx.long(), 0)
    tilelang_thinking.reset_markers(idx, *caches)
    for name, ours, theirs in zip(("start", "end", "scan"), caches, expected):
        assert torch.equal(ours, theirs), name


@_SM12X
def test_new_budgeted_requests_reset_only_their_marker_cache():
    """``apply_staged_writes`` resets the marker cache of each request added with a
    budget, and no other slot's."""
    req_states = _make_req_states([1, START, 10, 11])
    state = ThinkingBudgetState(req_states, MockReasoningConfig())
    stale = torch.arange(7, 11, dtype=torch.int32, device=DEVICE)
    for cache in (
        state.cached_last_start,
        state.cached_last_end,
        state.cached_scan_pos,
    ):
        cache.copy_(stale)
    state.add_request(1, SamplingParams(thinking_token_budget=4))
    state.add_request(3, SamplingParams(thinking_token_budget=None))
    state.add_request(2, SamplingParams(thinking_token_budget=8))
    state.apply_staged_writes()
    assert state.cached_last_start.tolist() == [7, -1, -1, 10]
    assert state.cached_last_end.tolist() == [7, -1, -1, 10]
    assert state.cached_scan_pos.tolist() == [7, 0, 0, 10]


@pytest.mark.parametrize("impl", ["triton", "tilelang"])
def test_v2_forced_thinking_end_toggles_without_steady_state_overhead(
    monkeypatch, impl
):
    """Forcing reasoning end dynamically enables ThinkingBudgetState(budget=0)
    and needs_logits_processing only while forced, then restores both to False."""
    if impl == "tilelang" and not current_platform.is_device_capability_family(120):
        pytest.skip("TileLang thinking-budget kernels target SM120/SM121")
    if impl == "triton":
        monkeypatch.setattr(
            thinking_budget, "apply_thinking_budget", _triton_apply_thinking_budget
        )

    req_states = _make_req_states([1, START, 10, 11, 12], prompt_len=2)
    sampler = Sampler(
        max_num_reqs=4,
        vocab_size=VOCAB_SIZE,
        device=DEVICE,
        req_states=req_states,
        reasoning_config=MockReasoningConfig(),
    )
    sampler.add_request(
        req_idx=3,
        sampling_params_or_prompt_len=2,
        sampling_params=SamplingParams(temperature=0.0),
    )
    sampler.apply_staged_writes()

    # Normal decode state: zero overhead (needs_logits_processing is False)
    assert not sampler.needs_logits_processing[3]
    assert not sampler.thinking_budget_state.use_thinking_budget[3]

    # Trigger forced thinking end for slot 3
    newly_forced = sampler.set_forced_thinking_end({3})
    assert newly_forced == {3}
    assert sampler.needs_logits_processing[3]
    assert sampler.thinking_budget_state.use_thinking_budget[3]

    idx_mapping = torch.tensor([3], dtype=torch.int32, device=DEVICE)
    idx_mapping_np = idx_mapping.cpu().numpy()
    expanded_idx_mapping = idx_mapping.clone()
    input_ids = torch.tensor([12], dtype=torch.int32, device=DEVICE)
    logits = torch.zeros((1, VOCAB_SIZE), device=DEVICE)
    out = sampler.apply_sampling_params(
        logits,
        expanded_idx_mapping,
        idx_mapping,
        idx_mapping_np,
        torch.tensor([4], dtype=torch.int32, device=DEVICE),
        input_ids,
        torch.tensor([0], dtype=torch.int32, device=DEVICE),
    )
    assert out[0, END].item() == pytest.approx(1.0e9)

    # Clear forced thinking end for slot 3: restores zero-overhead fast path
    newly_forced = sampler.set_forced_thinking_end(set())
    assert newly_forced == set()
    assert not sampler.needs_logits_processing[3]
    assert not sampler.thinking_budget_state.use_thinking_budget[3]

    logits_after = torch.zeros((1, VOCAB_SIZE), device=DEVICE)
    out_after = sampler.apply_sampling_params(
        logits_after,
        expanded_idx_mapping,
        idx_mapping,
        idx_mapping_np,
        torch.tensor([4], dtype=torch.int32, device=DEVICE),
        input_ids,
        torch.tensor([0], dtype=torch.int32, device=DEVICE),
    )
    assert torch.all(out_after == 0)


# --------------------------- Trace replay & sampling mask -------------------


@_SM12X
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_tilelang_trace_replay_and_compact_sampling_mask_match_triton(idx_dtype):
    """TileLang trace_replay and compact_sampling_mask match their Triton references."""
    tls = tilelang_sampling

    gen = torch.Generator(device=DEVICE).manual_seed(42)
    trace_token_ids = torch.randint(
        0, 50000, (8, 128), generator=gen, dtype=torch.int32, device=DEVICE
    )
    trace_len = torch.tensor(
        [0, 4, 10, 2, 0, 8, 1, 5], dtype=torch.int32, device=DEVICE
    )
    prompt_len = torch.tensor(
        [5, 3, 12, 8, 4, 2, 9, 1], dtype=torch.int32, device=DEVICE
    )
    total_len = torch.tensor(
        [5, 5, 12, 10, 7, 9, 9, 4], dtype=torch.int32, device=DEVICE
    )
    idx_mapping = torch.tensor(
        [1, -1, 2, 3, 5, 6, 7, 0], dtype=idx_dtype, device=DEVICE
    )
    expected = torch.arange(100, 108, dtype=torch.int64, device=DEVICE)
    tl_actual = expected.clone()
    actual = expected.clone()
    _trace_replay_kernel[(idx_mapping.shape[0],)](
        expected,
        idx_mapping,
        trace_token_ids,
        trace_token_ids.stride(0),
        trace_len,
        total_len,
        prompt_len,
    )
    tls.apply_trace_tokens(
        tl_actual, idx_mapping, trace_token_ids, trace_len, total_len, prompt_len
    )
    assert torch.equal(tl_actual, expected)
    apply_trace_tokens(
        actual, idx_mapping, trace_token_ids, trace_len, total_len, prompt_len
    )
    assert torch.equal(actual, expected)
    assert tls.trace_replay_calls(idx_dtype) == [
        (tls.trace_replay_kernel, tls.trace_replay_key(idx_dtype), {})
    ]

    vocab_size = 4099
    max_num_kept = 64
    logits = torch.full(
        (4, vocab_size), -float("inf"), dtype=torch.float32, device=DEVICE
    )
    logits[0, [0, 7, 511, 512, 2048, 4098]] = torch.tensor(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], device=DEVICE
    )
    logits[1, :150] = torch.linspace(-1.0, 1.0, 150, device=DEVICE)
    logits[2, [3, 9, 15]] = 0.5
    num_sampled = torch.tensor([1, 1, 0, 1], dtype=torch.int32, device=DEVICE)

    cu_num_logits = torch.arange(5, dtype=torch.int32, device=DEVICE)
    ref_ids = torch.zeros((4, max_num_kept), dtype=torch.int32, device=DEVICE)
    ref_mask = torch.zeros((4, (vocab_size + 7) // 8), dtype=torch.uint8, device=DEVICE)
    ref_counts = torch.empty(4, dtype=torch.int32, device=DEVICE)
    _compact_sampling_mask_kernel[(4,)](
        logits,
        logits.stride(0),
        logits.stride(1),
        cu_num_logits,
        num_sampled,
        ref_ids,
        ref_ids.stride(0),
        ref_mask,
        ref_mask.stride(0),
        ref_counts,
        vocab_size,
        max_num_kept,
        ROWS_PER_REQUEST=1,
        BLOCK_SIZE=8192,
    )

    tl_ids = torch.zeros((4, max_num_kept), dtype=torch.int32, device=DEVICE)
    tl_mask = torch.zeros((4, (vocab_size + 7) // 8), dtype=torch.uint8, device=DEVICE)
    tl_counts = torch.empty(4, dtype=torch.int32, device=DEVICE)
    tls.compact_sampling_mask(
        logits, num_sampled, tl_ids, tl_mask, tl_counts, vocab_size, max_num_kept
    )
    assert torch.equal(tl_counts, ref_counts)
    assert torch.equal(tl_mask, ref_mask)
    assert torch.equal(tl_ids[0, :6], ref_ids[0, :6])
    assert torch.equal(tl_ids[1], ref_ids[1])

    masks = SamplingMaskTensors.from_logits(
        logits, cu_num_logits, num_sampled, max_num_kept
    )
    assert torch.equal(masks.counts, ref_counts)
    assert torch.equal(masks.packed_mask, ref_mask)
    assert torch.equal(masks.token_ids[0, :6], ref_ids[0, :6])
    assert torch.equal(masks.token_ids[1], ref_ids[1])
    assert masks.tolists().to_nested_list() == SamplingMaskTensors(
        ref_ids, ref_mask, ref_counts, vocab_size
    ).tolists().to_nested_list()
