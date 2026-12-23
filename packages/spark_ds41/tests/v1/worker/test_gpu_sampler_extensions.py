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


# ------------ Shard-local sampling & verification with sink rejection --------


def _make_shard_sink_runner(
    monkeypatch,
    *,
    vocab_start: int = 0,
    shard_vocab: int = VOCAB_SIZE,
    pad_cols: int = 16,
    num_spec_steps: int = 3,
):
    from types import SimpleNamespace
    import spark_ds41.runner.mixin as runner_mixin
    from spark_ds41.runner.mixin import SparkModelRunnerMixin
    from spark_ds41.sampling.gpu_sink import SinkSampler
    from spark_ds41.sampling.sink import SinkConfig

    monkeypatch.setattr(
        runner_mixin, "get_tensor_model_parallel_world_size", lambda: 1
    )

    class _DummyRunner(SparkModelRunnerMixin):
        pass

    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=32,
        num_speculative_steps=num_spec_steps,
        vocab_size=VOCAB_SIZE,
        device=DEVICE,
    )
    for r in range(3):
        req_states.add_request(
            req_id=f"req-{r}",
            prompt_len=4,
            all_token_ids=[1, 2, 3, 4, 5],
            num_computed_tokens=5,
            max_tokens=32,
        )
    req_states.apply_staged_writes()

    def _build_pair():
        s = Sampler(
            max_num_reqs=4,
            vocab_size=VOCAB_SIZE,
            device=DEVICE,
            req_states=req_states,
            vllm_config=SimpleNamespace(
                model_config=SimpleNamespace(seed=0),
                reasoning_config=MockReasoningConfig(),
            ),
        )
        sink = SinkSampler(
            SinkConfig(column=0, threshold=85000.0, rejection=True, max_retries=3),
            max_num_reqs=4,
            hidden_size=16,
            vocab_size=VOCAB_SIZE,
            num_speculative_steps=num_spec_steps,
            device=DEVICE,
            use_fp64_gumbel=False,
        )
        s.use_flashinfer = False
        s.sink = sink
        rs = RejectionSampler.__new__(RejectionSampler)
        rs.sampler = s
        rs.watermark_key = None
        rs.sink = sink
        rs.num_speculative_steps = num_spec_steps
        rs.num_draft_steps = num_spec_steps
        rs.enable_adaptive_verification = False
        rs.use_block_verification = True
        rs.synthetic_conditional_rates = None
        return s, rs, sink

    shard_sampler, shard_rs, shard_sink = _build_pair()
    ref_sampler, ref_rs, ref_sink = _build_pair()

    for target in (shard_sampler, ref_sampler):
        target.add_request(0, 4, SamplingParams(temperature=0.0, seed=101))
        target.add_request(1, 4, SamplingParams(temperature=0.7, seed=202))
        target.add_request(2, 4, SamplingParams(temperature=1.3, seed=303))
        target.apply_staged_writes()

    runner = _DummyRunner()
    runner.sampler = shard_sampler
    runner.rejection_sampler = shard_rs
    runner.sink = shard_sink
    runner.req_states = req_states
    runner.speculator = SimpleNamespace(draft_logits=None)
    runner.batch_sharder = None
    runner.vocab_size = VOCAB_SIZE
    runner._sink_decoding = torch.ones(4, dtype=torch.int8, device=DEVICE)

    local_holder: dict[str, torch.Tensor] = {}
    head = SimpleNamespace(
        shard_indices=SimpleNamespace(
            org_vocab_start_index=vocab_start,
            num_org_elements=shard_vocab,
        )
    )
    processor = SimpleNamespace(scale=1.0, soft_cap=None)
    runner.model = SimpleNamespace(
        lm_head=head,
        logits_processor=processor,
        compute_logits_local=lambda _hs: local_holder["logits"].clone(),
    )

    def set_logits(full_logits: torch.Tensor) -> None:
        local = torch.full(
            (full_logits.shape[0], shard_vocab + pad_cols),
            1e30,
            dtype=full_logits.dtype,
            device=DEVICE,
        )
        local[:, :shard_vocab] = full_logits[:, vocab_start : vocab_start + shard_vocab]
        local_holder["logits"] = local

    return runner, set_logits, ref_sampler, ref_rs, ref_sink


@_SM12X
@pytest.mark.parametrize("vocab_start", [0, 64])
def test_shard_sampling_with_sink_rejection_matches_full_sampler(
    monkeypatch, vocab_start
):
    """1-token-per-request shard-local temp>0 sampling stays active under
    sink.rejection=True, produces exact Gumbel without-replacement alternates,
    and recovers alternate 0 when the next step rejects draft zero."""
    from types import SimpleNamespace

    shard_vocab = VOCAB_SIZE - vocab_start
    runner, set_logits, ref_sampler, _, _ = _make_shard_sink_runner(
        monkeypatch, vocab_start=vocab_start, shard_vocab=shard_vocab
    )
    idx_np = np.array([0, 1, 2], dtype=np.intp)
    idx = torch.from_numpy(idx_np).to(DEVICE)
    cu_np = np.array([0, 1, 2, 3], dtype=np.int32)
    cu = torch.from_numpy(cu_np).to(DEVICE)
    batch = SimpleNamespace(
        num_reqs=3,
        num_draft_tokens=0,
        num_draft_tokens_per_req=np.zeros(3, dtype=np.int32),
        idx_mapping=idx,
        idx_mapping_np=idx_np,
        expanded_idx_mapping=idx.clone(),
        expanded_local_pos=torch.zeros(3, dtype=torch.int32, device=DEVICE),
        cu_num_logits=cu,
        cu_num_logits_np=cu_np,
        seq_lens=torch.full((3,), 6, dtype=torch.int32, device=DEVICE),
        input_ids=torch.tensor([10, 20, 30], dtype=torch.int32, device=DEVICE),
        positions=torch.tensor([5, 5, 5], dtype=torch.int64, device=DEVICE),
        logits_indices=torch.arange(3, dtype=torch.int64, device=DEVICE),
    )

    gen = torch.Generator(device=DEVICE).manual_seed(9001 + vocab_start)
    full_logits = (
        torch.randn((3, VOCAB_SIZE), generator=gen, device=DEVICE) * 2.5
    ).to(torch.bfloat16)
    if vocab_start > 0:
        full_logits[:, :vocab_start] = float("-inf")
    set_logits(full_logits)

    sink_flags = torch.zeros(3, dtype=torch.int8, device=DEVICE)
    assert runner._samples_from_shards(batch, None, sink_flags)

    hidden = torch.zeros((3, 16), dtype=torch.bfloat16, device=DEVICE)
    out = runner._sample_from_shards(hidden, batch, sink_flags)
    ref_out = ref_sampler(full_logits.clone(), batch)
    torch.accelerator.synchronize()

    assert torch.equal(out.sampled_token_ids, ref_out.sampled_token_ids)
    assert torch.equal(out.num_sampled, ref_out.num_sampled)
    assert torch.equal(out.num_rejected, ref_out.num_rejected)
    assert out.sink_alternates is not None and ref_out.sink_alternates is not None
    assert torch.equal(out.sink_alternates.tokens, ref_out.sink_alternates.tokens)

    # Apply sink on prefill step (saves alternates into per-slot state), then
    # trigger a sunk draft-zero flag on request 1's next decode step.
    runner._sink_decoding.zero_()
    runner._apply_sink(out, batch, sink_flags)
    expected_alt0 = int(out.sink_alternates.tokens[1, 0].item())
    assert int(runner.sink.alternates[1, 0].item()) == expected_alt0

    runner._sink_decoding.fill_(1)
    next_flags = torch.tensor([0, 1, 0], dtype=torch.int8, device=DEVICE)
    next_batch = SimpleNamespace(
        num_reqs=3,
        cu_num_logits=cu,
        idx_mapping=idx,
        input_ids=out.sampled_token_ids[:, 0].to(torch.int32),
        positions=torch.tensor([6, 6, 6], dtype=torch.int64, device=DEVICE),
        logits_indices=torch.arange(3, dtype=torch.int64, device=DEVICE),
    )
    next_out = runner._sample_from_shards(hidden, batch, next_flags)
    runner._apply_sink(next_out, next_batch, next_flags)
    assert int(next_out.sampled_token_ids[1, 0].item()) == expected_alt0


@_SM12X
@pytest.mark.parametrize("vocab_start", [0, 64])
def test_shard_verification_with_sink_rejection_matches_full_rejection_sampler(
    monkeypatch, vocab_start
):
    """Speculative temp>0 shard-local verification masks sunk drafter rows via
    sink.cut and computes exact post-verification alternates matching
    RejectionSampler on full logits."""
    from types import SimpleNamespace

    shard_vocab = VOCAB_SIZE - vocab_start
    runner, set_logits, _, ref_rs, _ = _make_shard_sink_runner(
        monkeypatch, vocab_start=vocab_start, shard_vocab=shard_vocab
    )
    idx_np = np.array([0, 1, 2], dtype=np.intp)
    idx = torch.from_numpy(idx_np).to(DEVICE)
    cu_np = np.array([0, 4, 8, 12], dtype=np.int32)
    cu = torch.from_numpy(cu_np).to(DEVICE)
    drafts = torch.tensor(
        [
            vocab_start + 3,
            vocab_start + 10,
            vocab_start + 11,
            vocab_start + 12,
            vocab_start + 4,
            vocab_start + 20,
            vocab_start + 21,
            5 if vocab_start > 0 else vocab_start + 22,
            vocab_start + 5,
            vocab_start + 30,
            vocab_start + 31,
            vocab_start + 32,
        ],
        dtype=torch.int32,
        device=DEVICE,
    )
    pos = torch.arange(12, dtype=torch.int64, device=DEVICE) + 10
    batch = SimpleNamespace(
        num_reqs=3,
        num_draft_tokens=9,
        num_draft_tokens_per_req=np.array([3, 3, 3], dtype=np.int32),
        idx_mapping=idx,
        idx_mapping_np=idx_np,
        expanded_idx_mapping=idx.repeat_interleave(4),
        expanded_local_pos=torch.tensor(
            [0, 1, 2, 3] * 3, dtype=torch.int32, device=DEVICE
        ),
        cu_num_logits=cu,
        cu_num_logits_np=cu_np,
        seq_lens=torch.full((3,), 9, dtype=torch.int32, device=DEVICE),
        input_ids=drafts,
        positions=pos,
        logits_indices=torch.arange(12, dtype=torch.int64, device=DEVICE),
    )

    gen = torch.Generator(device=DEVICE).manual_seed(7744 + vocab_start)
    full_logits = (
        torch.randn((12, VOCAB_SIZE), generator=gen, device=DEVICE) * 2.5
    ).to(torch.bfloat16)
    if vocab_start > 0:
        full_logits[:, :vocab_start] = float("-inf")
    # Boost draft tokens strongly so clean drafts accept and flagged drafts get cut.
    for req_base in (0, 4, 8):
        for step in range(3):
            tok = int(drafts[req_base + step + 1].item())
            if tok >= vocab_start:
                full_logits[req_base + step, tok] += 12.0
    set_logits(full_logits)

    # Flag drafter row 2 of req 0 (cuts step 1) and drafter row 5 of req 1 (cuts step 0);
    # req 2 accepts all 3 drafts and draws from its bonus row.
    sink_flags = torch.tensor(
        [0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0], dtype=torch.int8, device=DEVICE
    )
    assert runner._verifies_from_shards(batch, None, sink_flags)

    hidden = torch.zeros((12, 16), dtype=torch.bfloat16, device=DEVICE)
    out = runner._verify_from_shards(hidden, batch, sink_flags)
    ref_out = ref_rs(full_logits.clone(), batch, None, sink_flags=sink_flags)
    torch.accelerator.synchronize()

    assert torch.equal(out.num_sampled, ref_out.num_sampled)
    assert torch.equal(out.num_rejected, ref_out.num_rejected)
    for req in range(3):
        n = int(ref_out.num_sampled[req].item())
        assert torch.equal(
            out.sampled_token_ids[req, :n], ref_out.sampled_token_ids[req, :n]
        )
    assert out.sink_alternates is not None and ref_out.sink_alternates is not None
    assert torch.equal(out.sink_alternates.tokens, ref_out.sink_alternates.tokens)

    runner._apply_sink(out, batch, sink_flags)
    assert out.sink is not None and out.sink.tokens is not None

    # Verify copy-draft width sampled_width == 32 (31 drafts + bonus -> 33 out cols)
    # uses the SinkSampler output rings rather than allocating fresh tensors.
    wide_sampled = torch.zeros((3, 32), dtype=torch.int64, device=DEVICE)
    wide_num_sampled = torch.ones(3, dtype=torch.int32, device=DEVICE)
    wide_num_rejected = torch.zeros(3, dtype=torch.int32, device=DEVICE)
    wide_cu = torch.tensor([0, 32, 64, 96], dtype=torch.int32, device=DEVICE)
    wide_flags = torch.zeros(96, dtype=torch.int8, device=DEVICE)
    wide_drafts = torch.zeros(96, dtype=torch.int32, device=DEVICE)
    wide_out = runner.sink.apply(
        wide_sampled,
        wide_num_sampled,
        wide_num_rejected,
        wide_cu,
        idx,
        runner._sink_decoding[:3],
        wide_flags,
        wide_drafts,
        out.sink_alternates,
        runner.req_states.total_len.gpu,
        runner.sampler.penalties_state.output_bin_counts,
    )
    assert wide_out.tokens is not None and wide_out.tokens.shape == (3, 33)
    assert 33 in runner.sink._tokens_rings
    slot = runner.sink._apply_ring_idx
    assert wide_out.tokens.data_ptr() == runner.sink._tokens_rings[33][slot].data_ptr()
    assert wide_out.events.data_ptr() == runner.sink._events_ring[slot].data_ptr()


@_SM12X
@pytest.mark.parametrize("vocab_start", [0, 64])
def test_shard_min_tokens_mask_matches_full_sampler_and_rejection_sampler(
    monkeypatch, vocab_start
):
    """Requests with min_tokens > 0 (including fixed-length ignore_eos=True)
    stay on the shard-local sampling, block verification, and greedy verification
    paths and match full-vocabulary logit-bias masking bit-for-bit."""
    from types import SimpleNamespace

    shard_vocab = VOCAB_SIZE - vocab_start
    runner, set_logits, ref_sampler, ref_rs, _ = _make_shard_sink_runner(
        monkeypatch, vocab_start=vocab_start, shard_vocab=shard_vocab
    )
    eos_in_shard = vocab_start + 7
    eos_outside_shard = 3 if vocab_start > 0 else VOCAB_SIZE - 5

    sp0 = SamplingParams(temperature=0.0, min_tokens=16, ignore_eos=True, seed=11)
    sp0.update_from_generation_config({}, eos_token_id=eos_in_shard)
    sp1 = SamplingParams(
        temperature=1.0,
        min_tokens=16,
        ignore_eos=True,
        stop_token_ids=[eos_outside_shard],
        seed=22,
    )
    sp1.update_from_generation_config({}, eos_token_id=eos_in_shard)
    sp2 = SamplingParams(temperature=0.7, min_tokens=2, ignore_eos=False, seed=33)
    sp2.update_from_generation_config({}, eos_token_id=eos_in_shard)

    for target in (runner.sampler, ref_sampler):
        target.add_request(0, 4, sp0)
        target.add_request(1, 4, sp1)
        target.add_request(2, 4, sp2)
        target.apply_staged_writes()

    # Pure min_tokens requests keep full-vocab fallback flags for Sampler()
    # while remaining eligible for shard-local sampling and verification.
    assert runner.sampler.needs_logits_processing[0]
    assert runner.sampler.needs_non_temperature_logits_processing[1]
    assert not runner.sampler.needs_full_vocab_logits_processing[0]
    assert not runner.sampler.needs_full_vocab_logits_processing[1]
    assert not runner.sampler.needs_full_vocab_logits_processing[2]

    idx_np = np.array([0, 1, 2], dtype=np.intp)
    idx = torch.from_numpy(idx_np).to(DEVICE)
    hidden_1 = torch.zeros((3, 16), dtype=torch.bfloat16, device=DEVICE)
    sink_flags_1 = torch.zeros(3, dtype=torch.int8, device=DEVICE)

    # 1. 1-token shard-local sampling: req 0 & 1 are below min_len (pos=5 < 20),
    # while req 2 has already reached min_len (pos=7 >= 6) so eos_in_shard is allowed.
    cu1_np = np.array([0, 1, 2, 3], dtype=np.int32)
    cu1 = torch.from_numpy(cu1_np).to(DEVICE)
    batch1 = SimpleNamespace(
        num_reqs=3,
        num_draft_tokens=0,
        num_draft_tokens_per_req=np.zeros(3, dtype=np.int32),
        idx_mapping=idx,
        idx_mapping_np=idx_np,
        expanded_idx_mapping=idx.clone(),
        expanded_local_pos=torch.zeros(3, dtype=torch.int32, device=DEVICE),
        cu_num_logits=cu1,
        cu_num_logits_np=cu1_np,
        seq_lens=torch.tensor([6, 6, 8], dtype=torch.int32, device=DEVICE),
        input_ids=torch.tensor([10, 20, 30], dtype=torch.int32, device=DEVICE),
        positions=torch.tensor([5, 5, 7], dtype=torch.int64, device=DEVICE),
        logits_indices=torch.arange(3, dtype=torch.int64, device=DEVICE),
    )
    gen = torch.Generator(device=DEVICE).manual_seed(4242 + vocab_start)
    logits1 = (torch.randn((3, VOCAB_SIZE), generator=gen, device=DEVICE) * 2.0).to(
        torch.bfloat16
    )
    if vocab_start > 0:
        logits1[:, :vocab_start] = float("-inf")
    logits1[:, eos_in_shard] = 50.0
    set_logits(logits1)

    assert runner._samples_from_shards(batch1, None, sink_flags_1)
    out1 = runner._sample_from_shards(hidden_1, batch1, sink_flags_1)
    ref1 = ref_sampler(logits1.clone(), batch1)
    torch.accelerator.synchronize()
    assert int(out1.sampled_token_ids[0, 0].item()) != eos_in_shard
    assert int(out1.sampled_token_ids[1, 0].item()) != eos_in_shard
    assert int(out1.sampled_token_ids[2, 0].item()) == eos_in_shard
    assert torch.equal(out1.sampled_token_ids, ref1.sampled_token_ids)
    assert out1.sink_alternates is not None and ref1.sink_alternates is not None
    assert torch.equal(out1.sink_alternates.tokens, ref1.sink_alternates.tokens)

    # 2. Speculative shard-local block verification when draft proposes eos_in_shard.
    cu4_np = np.array([0, 4, 8, 12], dtype=np.int32)
    cu4 = torch.from_numpy(cu4_np).to(DEVICE)
    drafts = torch.full((12,), vocab_start + 9, dtype=torch.int32, device=DEVICE)
    drafts[1] = eos_in_shard
    drafts[5] = eos_in_shard
    drafts[9] = eos_in_shard
    pos4 = torch.tensor(
        [5, 6, 7, 8, 5, 6, 7, 8, 5, 6, 7, 8], dtype=torch.int64, device=DEVICE
    )
    batch4 = SimpleNamespace(
        num_reqs=3,
        num_draft_tokens=9,
        num_draft_tokens_per_req=np.array([3, 3, 3], dtype=np.int32),
        idx_mapping=idx,
        idx_mapping_np=idx_np,
        expanded_idx_mapping=idx.repeat_interleave(4),
        expanded_local_pos=torch.tensor(
            [0, 1, 2, 3] * 3, dtype=torch.int32, device=DEVICE
        ),
        cu_num_logits=cu4,
        cu_num_logits_np=cu4_np,
        seq_lens=torch.full((3,), 9, dtype=torch.int32, device=DEVICE),
        input_ids=drafts,
        positions=pos4,
        logits_indices=torch.arange(12, dtype=torch.int64, device=DEVICE),
    )
    logits4 = (torch.randn((12, VOCAB_SIZE), generator=gen, device=DEVICE) * 2.0).to(
        torch.bfloat16
    )
    if vocab_start > 0:
        logits4[:, :vocab_start] = float("-inf")
    logits4[:, eos_in_shard] = 50.0
    set_logits(logits4)
    sink_flags_4 = torch.zeros(12, dtype=torch.int8, device=DEVICE)
    hidden_4 = torch.zeros((12, 16), dtype=torch.bfloat16, device=DEVICE)

    assert runner._verifies_from_shards(batch4, None, sink_flags_4)
    out4 = runner._verify_from_shards(hidden_4, batch4, sink_flags_4)
    ref4 = ref_rs(logits4.clone(), batch4, None, sink_flags=sink_flags_4)
    torch.accelerator.synchronize()
    assert torch.equal(out4.num_sampled, ref4.num_sampled)
    assert torch.equal(out4.num_rejected, ref4.num_rejected)
    for req in range(3):
        n = int(ref4.num_sampled[req].item())
        assert torch.equal(out4.sampled_token_ids[req, :n], ref4.sampled_token_ids[req, :n])
    assert out4.sink_alternates is not None and ref4.sink_alternates is not None
    assert torch.equal(out4.sink_alternates.tokens, ref4.sink_alternates.tokens)

    # 3. All-greedy batch with min_tokens > 0 verifies via local_logits shard mask.
    greedy_idx_np = np.array([0], dtype=np.intp)
    greedy_idx = torch.from_numpy(greedy_idx_np).to(DEVICE)
    greedy_cu_np = np.array([0, 4], dtype=np.int32)
    greedy_cu = torch.from_numpy(greedy_cu_np).to(DEVICE)
    greedy_batch = SimpleNamespace(
        num_reqs=1,
        num_draft_tokens=3,
        num_draft_tokens_per_req=np.array([3], dtype=np.int32),
        idx_mapping=greedy_idx,
        idx_mapping_np=greedy_idx_np,
        expanded_idx_mapping=greedy_idx.repeat_interleave(4),
        expanded_local_pos=torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=DEVICE),
        cu_num_logits=greedy_cu,
        cu_num_logits_np=greedy_cu_np,
        seq_lens=torch.tensor([9], dtype=torch.int32, device=DEVICE),
        input_ids=drafts[:4],
        positions=pos4[:4],
        logits_indices=torch.arange(4, dtype=torch.int64, device=DEVICE),
    )
    set_logits(logits4[:4])
    runner._greedy_verification = True
    assert runner._verifies_greedily(greedy_batch, None)
    out_g = runner._verify_greedily(hidden_4[:4], greedy_batch, sink_flags_4[:4])
    ref_g = ref_rs(logits4[:4].clone(), greedy_batch, None, sink_flags=sink_flags_4[:4])
    torch.accelerator.synchronize()
    ng = int(ref_g.num_sampled[0].item())
    assert torch.equal(out_g.sampled_token_ids[0, :ng], ref_g.sampled_token_ids[0, :ng])
    assert out_g.sink_alternates is not None and ref_g.sink_alternates is not None
    assert torch.equal(out_g.sink_alternates.tokens, ref_g.sink_alternates.tokens)


def _split_batch(slots, host_counts, counts, drafts):
    """A real InputBatch (the split copies it with ``replace``) of ``counts`` rows a
    request on the GPU, whose host offsets still hold ``host_counts``."""
    import dataclasses

    from vllm.v1.worker.gpu.input_batch import InputBatch

    slots_np = np.array(slots, dtype=np.intp)
    slots_gpu = torch.from_numpy(slots_np).to(DEVICE)
    counts_gpu = torch.tensor(counts, device=DEVICE)
    rows = sum(counts)
    cu = torch.tensor([0, *np.cumsum(counts)], dtype=torch.int32, device=DEVICE)
    num_reqs = len(counts)
    fields = {f.name: None for f in dataclasses.fields(InputBatch) if f.init}
    fields |= dict(
        req_ids=[f"req-{slot}" for slot in slots],
        num_reqs=num_reqs,
        num_reqs_after_padding=num_reqs,
        num_scheduled_tokens=np.array(host_counts, dtype=np.int32),
        num_tokens=rows,
        num_tokens_after_padding=rows,
        num_draft_tokens=rows - num_reqs,
        num_draft_tokens_per_req=np.array(host_counts, dtype=np.int32) - 1,
        idx_mapping=slots_gpu,
        idx_mapping_np=slots_np,
        expanded_idx_mapping=slots_gpu.repeat_interleave(counts_gpu),
        expanded_local_pos=torch.cat([torch.arange(c) for c in counts]).to(
            dtype=torch.int32, device=DEVICE
        ),
        cu_num_logits=cu,
        cu_num_logits_np=np.array([0, *np.cumsum(host_counts)], dtype=np.int32),
        seq_lens=torch.full((num_reqs,), 9, dtype=torch.int32, device=DEVICE),
        input_ids=drafts,
        positions=torch.arange(rows, dtype=torch.int64, device=DEVICE) + 10,
        logits_indices=torch.arange(rows, dtype=torch.int64, device=DEVICE),
    )
    return InputBatch(**fields)


def _make_split_runner(monkeypatch):
    """The sink runner's three shard-local requests and, in slot 3, one with top_p."""
    runner, set_logits, ref_sampler, ref_rs, _ = _make_shard_sink_runner(monkeypatch)
    runner.req_states.add_request(
        req_id="req-3",
        prompt_len=4,
        all_token_ids=[1, 2, 3, 4, 5],
        num_computed_tokens=5,
        max_tokens=32,
    )
    runner.req_states.apply_staged_writes()
    for target in (runner.sampler, ref_sampler):
        target.add_request(3, 4, SamplingParams(temperature=0.8, top_p=0.9, seed=404))
        target.apply_staged_writes()
    return runner, set_logits, ref_sampler, ref_rs


def test_request_rows_repeat_the_last_row_past_the_gpu_offsets():
    from spark_ds41.runner.mixin import request_rows

    cu = torch.tensor([0, 4, 6, 10, 11], dtype=torch.int32, device=DEVICE)
    reqs = torch.tensor([1, 3], device=DEVICE)
    offsets, rows, live = request_rows(cu, reqs, 6)
    assert offsets.tolist() == [0, 2, 3]
    assert rows.tolist() == [4, 5, 10, 10, 10, 10]
    assert live.tolist() == [True] * 3 + [False] * 3


@_SM12X
def test_mixed_batch_splits_with_the_sink_on_and_trimmed_drafts(monkeypatch):
    from types import SimpleNamespace

    runner, *_ = _make_split_runner(monkeypatch)
    drafts = torch.zeros(16, dtype=torch.int32, device=DEVICE)

    def splits(slots, host_counts, counts, grammar=None):
        batch = _split_batch(slots, host_counts, counts, drafts[: sum(counts)])
        return runner._samples_split_from_shards(batch, grammar)

    assert splits([0, 3, 1, 2], [4] * 4, [4] * 4)
    assert splits([0, 3, 1, 2], [4] * 4, [4, 2, 4, 1])
    assert splits([0, 3, 1, 2], [1] * 4, [1] * 4)
    # No control request; most rows a control request's; a grammar.
    assert not splits([0, 1, 2], [4] * 3, [4] * 3)
    assert not splits([0, 3], [1, 4], [1, 4])
    assert not splits([0, 3, 1, 2], [4] * 4, [4] * 4, SimpleNamespace())
    runner.masked_token_ids = torch.tensor([1], device=DEVICE)
    assert not splits([0, 3, 1, 2], [4] * 4, [4] * 4)


@_SM12X
@pytest.mark.parametrize("control_at", [0, 1, 3])
@pytest.mark.parametrize("use_dead_cut", [False, True])
@pytest.mark.parametrize(
    "counts", [[1, 1, 1, 1], [4, 4, 4, 4], [2, 3, 2, 2]], ids=["one", "all", "trimmed"]
)
def test_mixed_batch_split_matches_the_full_vocabulary_path(
    monkeypatch, counts, use_dead_cut, control_at
):
    """A batch with one top_p request among shard-local ones: the split's tokens,
    counts and sink alternates are the full path's, with every draft, with drafts
    trimmed on the GPU (the host's offsets then are upper bounds), and with none."""
    runner, set_logits, ref_sampler, ref_rs = _make_split_runner(monkeypatch)
    slots = [0, 1, 2]
    slots.insert(control_at, 3)
    verifies = max(counts) > 1
    if use_dead_cut and not verifies:
        pytest.skip("a dead row is a draft's")
    rows = sum(counts)
    gen = torch.Generator(device=DEVICE).manual_seed(6100 + rows + control_at)
    drafts = torch.randint(
        1, START, (rows,), generator=gen, dtype=torch.int32, device=DEVICE
    )
    logits = torch.randn((rows, VOCAB_SIZE), generator=gen, device=DEVICE) * 2.5
    # Likely drafts, so that requests accept some, and a sunk one in two requests.
    logits[torch.arange(rows - 1), drafts[1:].long()] += 9.0
    logits = logits.to(torch.bfloat16)
    set_logits(logits)
    sink_flags = torch.zeros(rows, dtype=torch.int8, device=DEVICE)
    if verifies:
        starts = np.cumsum([0, *counts])
        sink_flags[int(starts[control_at]) + 1] = 1
        sink_flags[int(starts[(control_at + 1) % 4]) + 1] = 1
    batch = _split_batch(slots, [4 if verifies else 1] * 4, counts, drafts)
    dead_row_cut = (
        torch.tensor([1, 2, 1, 1], dtype=torch.int32, device=DEVICE)
        if use_dead_cut
        else None
    )
    runner._dead_row_cut = dead_row_cut
    assert runner._samples_split_from_shards(batch, None)

    hidden = torch.zeros((rows, 16), dtype=torch.bfloat16, device=DEVICE)
    out = runner._sample_split_from_shards(hidden, batch, sink_flags)
    if verifies:
        ref = ref_rs(
            logits.clone(),
            batch,
            None,
            dead_row_cut=dead_row_cut,
            sink_flags=sink_flags,
        )
    else:
        ref = ref_sampler(logits.clone(), batch)
    torch.accelerator.synchronize()

    assert torch.equal(out.num_sampled, ref.num_sampled)
    assert torch.equal(out.num_rejected, ref.num_rejected)
    tokens = out.sampled_token_ids.view(4, -1)
    expected = ref.sampled_token_ids.view(4, -1)
    for req, n in enumerate(ref.num_sampled.tolist()):
        assert torch.equal(tokens[req, :n], expected[req, :n]), slots[req]
    assert torch.equal(out.sink_alternates.tokens, ref.sink_alternates.tokens)


@_SM12X
@pytest.mark.parametrize("use_dead_cut", [False, True])
def test_single_collective_multirank_shard_verification_and_sampling(
    monkeypatch, use_dead_cut
):
    """Multi-rank TP=4 shard-local verification (with sink cut + alternates +
    optional dead-row cut) and 1-token sampling each execute in a single
    collective all-gather per step and match full-vocabulary reference outputs
    bit-for-bit across multiple 8192-column STATS_BLOCKs per rank."""
    from types import SimpleNamespace
    import spark_ds41.runner.mixin as runner_mixin
    import spark_ds41.sampling.greedy_verification as gv_mod
    from spark_ds41.runner.mixin import SparkModelRunnerMixin
    from spark_ds41.sampling import tilelang_rejection as tr_mod
    from spark_ds41.sampling import tilelang_sampling as ts_mod
    from spark_ds41.sampling.gpu_sink import SinkSampler
    from spark_ds41.sampling.sink import SinkConfig

    tp_size = 4
    shard_vocab = 10000  # 2 x 8192-col STATS_BLOCKs per rank -> 8 total blocks
    full_vocab = tp_size * shard_vocab
    num_spec_steps = 3

    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=32,
        num_speculative_steps=num_spec_steps,
        vocab_size=full_vocab,
        device=DEVICE,
    )
    for r in range(3):
        req_states.add_request(
            req_id=f"req-{r}",
            prompt_len=4,
            all_token_ids=[1, 2, 3, 4, 5],
            num_computed_tokens=5,
            max_tokens=32,
        )
    req_states.apply_staged_writes()

    def _make_stack():
        s = Sampler(
            max_num_reqs=4,
            vocab_size=full_vocab,
            device=DEVICE,
            req_states=req_states,
            vllm_config=SimpleNamespace(
                model_config=SimpleNamespace(seed=0),
                reasoning_config=MockReasoningConfig(),
            ),
        )
        sink = SinkSampler(
            SinkConfig(column=0, threshold=85000.0, rejection=True, max_retries=3),
            max_num_reqs=4,
            hidden_size=16,
            vocab_size=full_vocab,
            num_speculative_steps=num_spec_steps,
            device=DEVICE,
            use_fp64_gumbel=False,
        )
        s.use_flashinfer = False
        s.sink = sink
        rs = RejectionSampler.__new__(RejectionSampler)
        rs.sampler = s
        rs.watermark_key = None
        rs.sink = sink
        rs.num_speculative_steps = num_spec_steps
        rs.num_draft_steps = num_spec_steps
        rs.enable_adaptive_verification = False
        rs.use_block_verification = True
        rs.synthetic_conditional_rates = None
        s.add_request(0, 4, SamplingParams(temperature=0.0, seed=101))
        s.add_request(1, 4, SamplingParams(temperature=0.7, seed=202))
        s.add_request(2, 4, SamplingParams(temperature=1.0, seed=303))
        s.apply_staged_writes()
        return s, rs, sink

    ref_sampler, ref_rs, _ = _make_stack()
    monkeypatch.setattr(
        runner_mixin, "get_tensor_model_parallel_world_size", lambda: tp_size
    )

    class _DummyRunner(SparkModelRunnerMixin):
        pass

    idx_np = np.array([0, 1, 2], dtype=np.intp)
    idx = torch.from_numpy(idx_np).to(DEVICE)

    # 1. Speculative verification across TP=4 shards:
    # - req 0 (greedy): draft rejected on step 1 where rejected draft is 2nd-best logit
    #   (verifying greedy alternates do not mask rejected drafts);
    # - req 1 (temp=0.7): draft cut on step 0 by sink_flags across shard boundaries;
    # - req 2 (temp=1.0): all live drafts accepted (stops at bonus row or dead_row_cut).
    cu4_np = np.array([0, 4, 8, 12], dtype=np.int32)
    cu4 = torch.from_numpy(cu4_np).to(DEVICE)
    drafts = torch.tensor(
        [
            10,
            1500,
            22500,
            31000,
            20,
            14000,
            27000,
            35000,
            30,
            9000,
            19000,
            29000,
        ],
        dtype=torch.int32,
        device=DEVICE,
    )
    pos4 = torch.arange(12, dtype=torch.int64, device=DEVICE) + 12
    dead_cut = (
        torch.tensor([2, 2, 2], dtype=torch.int32, device=DEVICE)
        if use_dead_cut
        else None
    )
    batch4 = SimpleNamespace(
        num_reqs=3,
        num_draft_tokens=9,
        num_draft_tokens_per_req=np.array([3, 3, 3], dtype=np.int32),
        idx_mapping=idx,
        idx_mapping_np=idx_np,
        expanded_idx_mapping=idx.repeat_interleave(4),
        expanded_local_pos=torch.tensor(
            [0, 1, 2, 3] * 3, dtype=torch.int32, device=DEVICE
        ),
        cu_num_logits=cu4,
        cu_num_logits_np=cu4_np,
        seq_lens=torch.full((3,), 9, dtype=torch.int32, device=DEVICE),
        input_ids=drafts,
        positions=pos4,
        logits_indices=torch.arange(12, dtype=torch.int64, device=DEVICE),
    )
    gen = torch.Generator(device=DEVICE).manual_seed(20261214 + int(use_dead_cut))
    full_logits = (
        torch.randn((12, full_vocab), generator=gen, device=DEVICE) * 2.0
    ).to(torch.bfloat16)
    # Boost req 0 step 0 draft so it accepts; on step 1 make draft 2nd-best (20.0)
    # behind winner 33333 (25.0) on another rank so greedy alternate #0 == 22500.
    full_logits[0, int(drafts[1].item())] = 30.0
    full_logits[1, 33333] = 25.0
    full_logits[1, int(drafts[2].item())] = 20.0
    # Boost req 1 & req 2 drafts strongly.
    for r_base in (4, 8):
        for s_idx in range(3):
            full_logits[r_base + s_idx, int(drafts[r_base + s_idx + 1].item())] = 30.0
    sink_flags = torch.tensor(
        [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0], dtype=torch.int8, device=DEVICE
    )

    ref_out = ref_rs(
        full_logits.clone(), batch4, None, sink_flags=sink_flags, dead_row_cut=dead_cut
    )
    torch.accelerator.synchronize()

    # Precompute each rank's single verification packet (with sink.cut applied).
    num_cands = 4
    local_blocks = -(-shard_vocab // tr_mod.STATS_BLOCK)
    pkt_width = local_blocks * tr_mod._packet_block_stride(num_cands)
    rank_verify_packets = []
    for r in range(tp_size):
        v_start = r * shard_vocab
        shard_l = full_logits[:, v_start : v_start + shard_vocab].contiguous().clone()
        s_tmp, _, sink_tmp = _make_stack()
        sink_tmp.cut(shard_l, sink_flags, drafts, cu4, 3, v_start, shard_vocab)
        pkt = torch.empty((12, pkt_width), dtype=torch.float32, device=DEVICE)
        tr_mod.prepare_shard_packet(
            local_packet=pkt,
            logits=shard_l,
            draft_sampled=drafts,
            cu_num_logits=cu4,
            expanded_idx_mapping=batch4.expanded_idx_mapping,
            temperature=s_tmp.sampling_states.temperature.gpu,
            seed=s_tmp.sampling_states.seeds.gpu,
            pos=pos4,
            num_speculative_steps=num_spec_steps,
            vocab_start=v_start,
            num_candidates=num_cands,
            dead_row_cut=dead_cut,
            apply_temperature=True,
        )
        rank_verify_packets.append(pkt)
    gathered_verify = torch.cat(rank_verify_packets, dim=-1)

    for r in range(tp_size):
        v_start = r * shard_vocab
        s_r, rs_r, sink_r = _make_stack()
        runner = _DummyRunner()
        runner.sampler = s_r
        runner.rejection_sampler = rs_r
        runner.sink = sink_r
        runner.req_states = req_states
        runner.speculator = SimpleNamespace(draft_logits=None)
        runner.batch_sharder = None
        runner.vocab_size = full_vocab
        runner._dead_row_cut = dead_cut
        padded_shard = torch.full(
            (12, shard_vocab + 16), 1e30, dtype=torch.bfloat16, device=DEVICE
        )
        padded_shard[:, :shard_vocab] = full_logits[:, v_start : v_start + shard_vocab]
        runner.model = SimpleNamespace(
            lm_head=SimpleNamespace(
                shard_indices=SimpleNamespace(
                    org_vocab_start_index=v_start,
                    num_org_elements=shard_vocab,
                )
            ),
            logits_processor=SimpleNamespace(scale=1.0, soft_cap=None),
            compute_logits_local=lambda _hs, _s=padded_shard: _s.clone(),
        )
        calls = {"count": 0}

        def _fake_verify_ag(tensor, dim=-1, _r=r, _calls=calls):
            assert dim == -1
            assert tensor.is_contiguous()
            assert torch.equal(tensor, rank_verify_packets[_r])
            _calls["count"] += 1
            return gathered_verify

        monkeypatch.setattr(gv_mod, "tensor_model_parallel_all_gather", _fake_verify_ag)
        out = runner._verify_from_shards(
            torch.zeros((12, 16), dtype=torch.bfloat16, device=DEVICE),
            batch4,
            sink_flags,
        )
        torch.accelerator.synchronize()
        assert calls["count"] == 1, (
            f"expected exactly 1 collective in _verify_from_shards, got {calls['count']}"
        )
        assert torch.equal(out.num_sampled, ref_out.num_sampled)
        assert torch.equal(out.num_rejected, ref_out.num_rejected)
        for req_i in range(3):
            n = int(ref_out.num_sampled[req_i].item())
            assert torch.equal(
                out.sampled_token_ids[req_i, :n],
                ref_out.sampled_token_ids[req_i, :n],
            )
        assert out.sink_alternates is not None and ref_out.sink_alternates is not None
        assert torch.equal(out.sink_alternates.tokens, ref_out.sink_alternates.tokens)
        assert int(out.sink_alternates.tokens[0, 0].item()) == 22500

    # 2. 1-token sampling across TP=4 shards: single collective + exact parity.
    if not use_dead_cut:
        cu1_np = np.array([0, 1, 2, 3], dtype=np.int32)
        cu1 = torch.from_numpy(cu1_np).to(DEVICE)
        pos1 = torch.tensor([5, 6, 7], dtype=torch.int64, device=DEVICE)
        batch1 = SimpleNamespace(
            num_reqs=3,
            num_draft_tokens=0,
            num_draft_tokens_per_req=np.zeros(3, dtype=np.int32),
            idx_mapping=idx,
            idx_mapping_np=idx_np,
            expanded_idx_mapping=idx.clone(),
            expanded_local_pos=torch.zeros(3, dtype=torch.int32, device=DEVICE),
            cu_num_logits=cu1,
            cu_num_logits_np=cu1_np,
            seq_lens=torch.full((3,), 6, dtype=torch.int32, device=DEVICE),
            input_ids=torch.tensor([10, 20, 30], dtype=torch.int32, device=DEVICE),
            positions=pos1,
            logits_indices=torch.arange(3, dtype=torch.int64, device=DEVICE),
        )
        logits1 = (
            torch.randn((3, full_vocab), generator=gen, device=DEVICE) * 2.5
        ).to(torch.bfloat16)
        flags1 = torch.zeros(3, dtype=torch.int8, device=DEVICE)
        ref1 = ref_sampler(logits1.clone(), batch1)

        s_tmp, _, _ = _make_stack()
        zero_c = torch.zeros(3, dtype=torch.int32, device=DEVICE)
        dummy_s = torch.zeros((3, 1), dtype=torch.int64, device=DEVICE)
        rank_sample_packets = [
            ts_mod.sink_shard_candidates(
                local_logits=logits1[
                    :, r * shard_vocab : (r + 1) * shard_vocab
                ].contiguous(),
                vocab_cols=shard_vocab,
                vocab_start=r * shard_vocab,
                cu_num_logits=cu1,
                num_sampled=zero_c,
                sampled=dummy_s,
                drafts=None,
                idx_mapping=idx,
                temperature=s_tmp.sampling_states.temperature.gpu,
                seeds=s_tmp.sampling_states.seeds.gpu,
                pos=pos1,
                num_candidates=num_cands,
                mask_rejected_draft=False,
                apply_temperature=True,
            )
            for r in range(tp_size)
        ]
        gathered_sample = torch.cat(rank_sample_packets, dim=-1)

        for r in range(tp_size):
            v_start = r * shard_vocab
            s_r, rs_r, sink_r = _make_stack()
            runner = _DummyRunner()
            runner.sampler = s_r
            runner.rejection_sampler = rs_r
            runner.sink = sink_r
            runner.req_states = req_states
            runner.speculator = SimpleNamespace(draft_logits=None)
            runner.batch_sharder = None
            runner.vocab_size = full_vocab
            padded_shard1 = torch.full(
                (3, shard_vocab + 16), 1e30, dtype=torch.bfloat16, device=DEVICE
            )
            padded_shard1[:, :shard_vocab] = logits1[:, v_start : v_start + shard_vocab]
            runner.model = SimpleNamespace(
                lm_head=SimpleNamespace(
                    shard_indices=SimpleNamespace(
                        org_vocab_start_index=v_start,
                        num_org_elements=shard_vocab,
                    )
                ),
                logits_processor=SimpleNamespace(scale=1.0, soft_cap=None),
                compute_logits_local=lambda _hs, _s=padded_shard1: _s.clone(),
            )
            calls1 = {"count": 0}

            def _fake_sample_ag(tensor, dim=-1, _r=r, _calls=calls1):
                assert dim == -1
                assert tensor.is_contiguous()
                assert torch.equal(tensor, rank_sample_packets[_r])
                _calls["count"] += 1
                return gathered_sample

            monkeypatch.setattr(
                gv_mod, "tensor_model_parallel_all_gather", _fake_sample_ag
            )
            out1 = runner._sample_from_shards(
                torch.zeros((3, 16), dtype=torch.bfloat16, device=DEVICE),
                batch1,
                flags1,
            )
            torch.accelerator.synchronize()
            assert calls1["count"] == 1, (
                f"expected exactly 1 collective in _sample_from_shards, got {calls1['count']}"
            )
            assert torch.equal(out1.sampled_token_ids, ref1.sampled_token_ids)
            assert out1.sink_alternates is not None and ref1.sink_alternates is not None
            assert torch.equal(out1.sink_alternates.tokens, ref1.sink_alternates.tokens)

        # 3. Direct num_alternates=0 path with num_speculative_steps=15 > kernel_steps=3
        # (matching _spark_dummy_sampler_run's wide sampled[:, :steps + 1] view).
        wide_s, wide_n = gv_mod.sampled_rejection_sample_from_shards(
            local_logits=full_logits[:, :shard_vocab].contiguous(),
            draft_sampled=drafts,
            cu_num_logits=cu4,
            pos=pos4,
            idx_mapping=idx,
            expanded_idx_mapping=batch4.expanded_idx_mapping,
            expanded_local_pos=batch4.expanded_local_pos,
            temperature=s_tmp.sampling_states.temperature.gpu,
            seed=s_tmp.sampling_states.seeds.gpu,
            num_speculative_steps=15,
            vocab=shard_vocab,
            vocab_start=0,
            vocab_size=shard_vocab,
            tp_size=1,
            kernel_steps=3,
            apply_temperature=True,
        )
        torch.accelerator.synchronize()
        assert wide_s.shape == (3, 16)
        assert wide_n.shape == (3,)
