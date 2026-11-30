# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from types import SimpleNamespace

import pytest
import torch

from spark_ds41.sampling import rejection_sampler as rejection_sampler_module
from spark_ds41.sampling import tilelang_rejection as tlr
from spark_ds41.sampling.tilelang_resampled import insert_kernel, insert_resampled
from spark_ds41.tilelang import prepare
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as utils
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    _insert_resampled_kernel,
    register_rejection_sample_warmups,
    rejection_sample,
)

pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("CUDA required for rejection sampler tests", allow_module_level=True)

NARROW_VOCAB_SIZE = 16
NARROW_NUM_TRIALS = 200_000


def _rejection_sample(*, draft_logits: torch.Tensor | None = None, **kwargs):
    return rejection_sample(draft_logits_cache=draft_logits, **kwargs)


def _build_rejection_sample_inputs(
    target_logits_1d: torch.Tensor,
    draft_logits_1d: torch.Tensor,
    num_speculative_steps: int,
    temperature: float,
    num_trials: int,
) -> dict:
    device = target_logits_1d.device
    vocab_size = target_logits_1d.shape[0]
    K = num_speculative_steps
    num_logits = num_trials * (K + 1)

    target_logits = target_logits_1d.unsqueeze(0).expand(num_logits, -1).contiguous()
    draft_logits = (
        draft_logits_1d.view(1, 1, vocab_size).expand(num_trials, K, -1).contiguous()
    )

    scaled_draft_logits_1d = draft_logits_1d.float()
    if temperature > 0:
        scaled_draft_logits_1d = scaled_draft_logits_1d / temperature
    draft_probs = torch.softmax(scaled_draft_logits_1d, dim=0)
    draft_tokens = torch.multinomial(
        draft_probs.expand(num_trials, -1), K, replacement=True
    )
    draft_sampled_2d = torch.zeros(num_trials, K + 1, dtype=torch.int64, device=device)
    draft_sampled_2d[:, 1:] = draft_tokens
    draft_sampled = draft_sampled_2d.reshape(-1)

    cu_num_logits = torch.arange(num_trials + 1, dtype=torch.int32, device=device) * (
        K + 1
    )
    pos = torch.arange(num_logits, dtype=torch.int32, device=device)
    idx_mapping = torch.arange(num_trials, dtype=torch.int32, device=device)
    expanded_idx_mapping = torch.arange(
        num_trials, dtype=torch.int32, device=device
    ).repeat_interleave(K + 1)
    expanded_local_pos = torch.arange(K + 1, dtype=torch.int32, device=device).repeat(
        num_trials
    )
    temp_tensor = torch.full(
        (num_trials,), temperature, dtype=torch.float32, device=device
    )
    seed = torch.arange(num_trials, dtype=torch.int64, device=device)

    return dict(
        target_logits=target_logits,
        draft_logits=draft_logits,
        draft_sampled=draft_sampled,
        cu_num_logits=cu_num_logits,
        pos=pos,
        idx_mapping=idx_mapping,
        expanded_idx_mapping=expanded_idx_mapping,
        expanded_local_pos=expanded_local_pos,
        temperature=temp_tensor,
        seed=seed,
    )


def _assert_distribution_match(
    sampled_tokens: torch.Tensor,
    target_probs: torch.Tensor,
    device: str,
    label: str = "",
    min_expected: float = 5.0,
):
    num_samples = sampled_tokens.shape[0]
    vocab_size = target_probs.shape[0]

    observed = torch.zeros(vocab_size, device=device, dtype=torch.float32)
    observed.scatter_add_(0, sampled_tokens, torch.ones(num_samples, device=device))
    expected = target_probs * num_samples

    sufficient = expected >= min_expected
    obs_main = observed[sufficient]
    exp_main = expected[sufficient]

    obs_other = observed[~sufficient].sum().unsqueeze(0)
    exp_other = expected[~sufficient].sum().unsqueeze(0)

    if exp_other.item() >= min_expected:
        obs_all = torch.cat([obs_main, obs_other])
        exp_all = torch.cat([exp_main, exp_other])
    else:
        obs_all = obs_main
        exp_all = exp_main

    chi2 = ((obs_all - exp_all) ** 2 / exp_all).sum().item()
    df = obs_all.shape[0] - 1
    if df < 1:
        return

    threshold = df + 10 * math.sqrt(2 * df)
    prefix = f"[{label}] " if label else ""
    assert chi2 < threshold, (
        f"{prefix}Chi-squared test failed: chi2={chi2:.1f}, "
        f"df={df}, threshold={threshold:.1f}. "
        f"Output distribution does not match target distribution."
    )


@pytest.mark.parametrize("garbage", ["random", "nan"])
def test_block_verification_with_dead_rows_keeps_the_target(garbage: str):
    """With adaptive verification's dead-row cut, block verification of one-hot
    drafts (the TileLang kernels) commits tokens distributed as the target at
    every position up to the cut, whatever the rows past it hold (``garbage``):
    each trial's rows past its cut (0 to 4 of 5 drafts live) are random or NaN, and
    at every position the tokens of the trials that reach it pass the chi-squared
    test, cut by cut.

    The positive control: verifying every draft and capping the count at the cut
    plus one afterwards (the cut left out of verification) fails it with NaN dead
    rows. A NaN draft probability sets the threshold of the step before it to 1 and
    the ratio after it back to 1, so every draft is accepted and the capped count
    commits the drafts as they are. (With finite dead rows the capped count has the
    truncated block's law: block verification reaches step i with probability p_i
    whatever the later rows hold.)
    """
    torch.manual_seed(1017)
    device = "cuda"
    k = 5
    num_trials = 2 * NARROW_NUM_TRIALS
    tokens = torch.arange(NARROW_VOCAB_SIZE, device=device, dtype=torch.float32)
    # A peaked target, so later positions are reached, and drafts centred one token
    # off it (one-hot acceptance 0.25, total variation 0.35 from the target).
    target_logits_1d = -0.8 * tokens
    draft_logits_1d = -0.8 * (tokens - 1).abs()
    inputs = _build_rejection_sample_inputs(
        target_logits_1d, draft_logits_1d, k, temperature=1.0, num_trials=num_trials
    )
    inputs["draft_logits"] = None
    cut = (torch.arange(num_trials, device=device) % k).to(torch.int32)
    # Row j of a trial is draft j - 1's input: dead past the cut.
    rows = inputs["target_logits"].view(num_trials, k + 1, NARROW_VOCAB_SIZE)
    dead = torch.arange(k + 1, device=device)[None, :] > cut[:, None]
    if garbage == "nan":
        rows[dead] = float("nan")
    else:
        rows[dead] = 4 * torch.randn(int(dead.sum()), NARROW_VOCAB_SIZE, device=device)

    sampled, num_sampled = _rejection_sample(
        **inputs,
        num_speculative_steps=k,
        use_block_verification=True,
        dead_row_cut=cut,
    )
    assert (num_sampled <= cut + 1).all()
    target_probs = torch.softmax(target_logits_1d, dim=0)
    for c in range(k):
        for pos in range(c + 1):
            reached = (cut == c) & (num_sampled >= pos + 1)
            _assert_distribution_match(
                sampled[reached, pos],
                target_probs,
                device,
                label=f"cut {c}, position {pos}",
            )

    if garbage == "nan":
        capped_sampled, capped = _rejection_sample(
            **inputs, num_speculative_steps=k, use_block_verification=True
        )
        capped = torch.minimum(capped, cut + 1)
        reached = (cut == 2) & (capped >= 1)
        with pytest.raises(AssertionError, match="Chi-squared test failed"):
            _assert_distribution_match(
                capped_sampled[reached, 0], target_probs, device, label="capped"
            )


@pytest.mark.parametrize("blocks", [1, 3, 4, 32, 33, 127, 129])
@pytest.mark.parametrize("value_dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_insert_resampled_exact_tokens_and_counts(blocks, value_dtype, index_dtype):
    """DS41F partials and TP3/TP4 winners preserve ties, skips and view padding."""
    torch.manual_seed(7319)
    n = 17
    widths = torch.randint(1, 7, (n,), device="cuda", dtype=torch.int32)
    counts = torch.arange(n, device="cuda", dtype=torch.int32) % widths
    saved_counts = counts.clone()
    cu = torch.cat((widths.new_zeros(1), widths.cumsum(0).int()))
    states = torch.randperm(n + 11, device="cuda")[:n].to(index_dtype)
    mapping = states.repeat_interleave(widths.long())
    temp = torch.ones(n + 11, device="cuda")
    temp[states[9::2].long()] = 0
    values_storage = torch.full(
        (n, blocks + 5), 123.0, device="cuda", dtype=value_dtype
    )
    values = values_storage[:, 2 : blocks + 2]
    values.normal_()
    values[0] = float("nan")
    values[1] = -float("inf")
    values[2] = -1
    values[2, 0] = values[2, -1] = 10
    values[3] = float("nan")
    values[3, blocks // 2] = -7
    values[4, 0] = values[4, -1] = float("inf")
    values[5] = -float("inf")
    values[5, 0], values[5, -1] = -0.0, 0.0
    values[6] = 1
    values[6, -1] = 1 + (2**-40 if value_dtype == torch.float64 else 2**-20)
    values[7] = 0
    values[7, -1] = torch.finfo(value_dtype).tiny / 2
    values[8] = -1
    values[8, -1] = -torch.finfo(value_dtype).tiny / 2
    ids_storage = torch.full((n, blocks + 3), -777, device="cuda", dtype=torch.int64)
    ids = ids_storage[:, 1 : blocks + 1]
    ids.copy_(torch.randint(0, 129280, ids.shape, device="cuda"))
    sampled_storage = torch.full((n, 9), -999, device="cuda", dtype=torch.int64)
    sampled = sampled_storage[:, 1:7]
    sampled.copy_(torch.randint(0, 129280, sampled.shape, device="cuda"))
    saved = sampled_storage.clone()
    expected = sampled.clone()
    clean = torch.where(values.isnan(), -float("inf"), values)
    winners = ids.gather(1, clean.argmax(1, keepdim=True)).squeeze(1)
    should_insert = (temp[states.long()] != 0) | (counts == widths - 1)
    rows = torch.arange(n, device="cuda")[should_insert]
    expected[rows, counts[rows].long()] = winners[rows]
    original_storage = saved.clone()
    original = original_storage[:, 1:7]
    original_counts = counts.clone()
    _insert_resampled_kernel[(n,)](
        original,
        original.stride(0),
        original_counts,
        ids,
        ids.stride(0),
        values,
        values.stride(0),
        blocks,
        cu,
        mapping,
        temp,
        PADDED_RESAMPLE_NUM_BLOCKS=1 << (blocks - 1).bit_length(),
    )
    insert_resampled(sampled, counts, ids, values, cu, mapping, temp)
    assert torch.equal(sampled, expected)
    assert torch.equal(sampled, original)
    assert torch.equal(counts, saved_counts + 1)
    assert torch.equal(counts, original_counts)
    assert torch.equal(sampled_storage[:, 0], saved[:, 0])
    assert torch.equal(sampled_storage[:, 7:], saved[:, 7:])
    assert (ids_storage[:, 0] == -777).all()
    assert (values_storage[:, 0] == 123).all()

    # The actual graph replays read the current count, not a captured host value.
    counts.copy_(saved_counts)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        insert_resampled(sampled, counts, ids, values, cu, mapping, temp)
    torch.cuda.current_stream().wait_stream(stream)
    counts.copy_(saved_counts)
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture):
        insert_resampled(sampled, counts, ids, values, cu, mapping, temp)
    for delta in range(2):
        sampled_storage.copy_(saved)
        replay_counts = (saved_counts + delta) % widths
        counts.copy_(replay_counts)
        replay_expected = sampled.clone()
        changed = (temp[states.long()] != 0) | (replay_counts == widths - 1)
        rows = torch.arange(n, device="cuda")[changed]
        replay_expected[rows, replay_counts[rows].long()] = winners[rows]
        capture.replay()
        assert torch.equal(sampled, replay_expected)
        assert torch.equal(counts, replay_counts + 1)


def test_insert_resampled_owner_prepares_runtime_keys():
    registry = JitWarmupRegistry(None)
    with registry.activate():
        for fp64 in (False, True):
            register_rejection_sample_warmups(
                logits=[(torch.float32, 129280)],
                vocab_size=129280,
                num_speculative_steps=5,
                synthetic_mode=False,
                use_block_verification=True,
                use_fp64=fp64,
            )
    calls = [c for c in prepare.declared_calls(registry) if c[0] is insert_kernel]
    assert len(calls) == 4
    prepare.prepare_declared(registry)


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_ds41f_verification_emits_same_tokens_with_insert_port(
    monkeypatch, temperature
):
    """Public verification preserves tokens at DS41F vocabulary and draft width."""

    def original(sampled, counts, ids, values, cu, mapping, temp, dead_row_cut=None):
        # Block verification ends its blocks at a dead-row cut and passes none.
        assert dead_row_cut is None
        utils._insert_resampled_kernel[(counts.numel(),)](
            sampled,
            sampled.stride(0),
            counts,
            ids,
            ids.stride(0),
            values,
            values.stride(0),
            values.shape[1],
            cu,
            mapping,
            temp,
            PADDED_RESAMPLE_NUM_BLOCKS=1 << (values.shape[1] - 1).bit_length(),
        )

    torch.manual_seed(5297)
    inputs = _build_rejection_sample_inputs(
        torch.randn(129280, device="cuda"),
        torch.randn(129280, device="cuda"),
        5,
        temperature,
        num_trials=4,
    )
    inputs["draft_logits"] = None
    monkeypatch.setattr(utils, "insert_resampled", original)
    expected, expected_counts = _rejection_sample(
        **inputs,
        num_speculative_steps=5,
        use_block_verification=True,
    )
    monkeypatch.setattr(utils, "insert_resampled", insert_resampled)
    sampled, counts = _rejection_sample(
        **inputs,
        num_speculative_steps=5,
        use_block_verification=True,
    )
    valid = torch.arange(6, device="cuda")[None, :] < counts[:, None]
    assert torch.equal(counts, expected_counts)
    assert torch.equal(sampled[valid], expected[valid])


def test_insert_resampled_empty_batch_is_noop():
    sampled = torch.empty((0, 6), device="cuda", dtype=torch.int64)
    counts = torch.empty(0, device="cuda", dtype=torch.int32)
    ids = torch.empty((0, 127), device="cuda", dtype=torch.int64)
    values = torch.empty((0, 127), device="cuda")
    cu = torch.zeros(1, device="cuda", dtype=torch.int32)
    mapping = torch.empty(0, device="cuda", dtype=torch.int64)
    temp = torch.empty(0, device="cuda")
    insert_resampled(sampled, counts, ids, values, cu, mapping, temp)
    assert sampled.numel() == counts.numel() == 0


@pytest.mark.parametrize("tp", [3, 4])
@pytest.mark.parametrize("draft_logits,watermark", [(True, None), (False, 42)])
def test_insert_resampled_prepared_before_optional_warmup_return(
    monkeypatch, tp, draft_logits, watermark
):
    """Optional verification modes must declare insertion before cache freeze."""
    monkeypatch.setattr(
        rejection_sampler_module,
        "get_current_vllm_config",
        lambda: SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=tp)
        ),
    )
    owner = rejection_sampler_module.RejectionSampler.__new__(
        rejection_sampler_module.RejectionSampler
    )
    owner.sampler = SimpleNamespace(use_fp64_gumbel=False)
    owner.num_speculative_steps = owner.num_draft_steps = 5
    owner.watermark_key = watermark
    registry = JitWarmupRegistry(None)
    with registry.activate():
        owner.register_warmups(
            logits=[(torch.float32, 129280)],
            processed_logits=[(torch.float32, 129280)],
            vocab_size=129280,
            has_draft_logits=draft_logits,
        )
    calls = [c for c in prepare.declared_calls(registry) if c[0] is insert_kernel]
    assert {args[0] for _, args, _ in calls} == ({127, tp} if draft_logits else {127})
    assert len(calls) == (4 if draft_logits else 2)
    prepare.prepare_declared(registry)


def _insert_inputs(blocks: int, index_dtype: torch.dtype, seed: int):
    """A batch of 17 requests for ``insert_resampled``: counts below each request's
    logits, winners with NaN, ties and infinities, a strided sampled view."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    n = 17
    widths = torch.randint(1, 7, (n,), generator=g, device="cuda", dtype=torch.int32)
    counts = torch.arange(n, device="cuda", dtype=torch.int32) % widths
    cu = torch.cat((widths.new_zeros(1), widths.cumsum(0).int()))
    states = torch.randperm(n + 11, generator=g, device="cuda")[:n].to(index_dtype)
    mapping = states.repeat_interleave(widths.long())
    temp = torch.ones(n + 11, device="cuda")
    temp[states[9::2].long()] = 0
    values = torch.randn(n, blocks, generator=g, device="cuda")
    values[0] = float("nan")
    values[1, 0] = float("inf")
    ids = torch.randint(0, 129280, (n, blocks), generator=g, device="cuda")
    storage = torch.full((n, 9), -999, device="cuda", dtype=torch.int64)
    storage[:, 1:7] = torch.randint(0, 129280, (n, 6), generator=g, device="cuda")
    # Cuts from 0 (only the first row is live) to past every count, and -1.
    cut = torch.randint(-1, 7, (n,), generator=g, device="cuda", dtype=torch.int32)
    return storage, counts, ids, values, cu, mapping, temp, cut


@pytest.mark.parametrize("blocks", [1, 4, 127, 129])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_insert_resampled_caps_counts_at_the_dead_row_cut(blocks, index_dtype):
    """With a dead-row cut, the insertion stores ``torch.minimum(count + 1, cut +
    1)``, which the rejection sampler computed after it with two torch launches; the
    token goes where the uncapped count puts it, every other element untouched, and
    the cut is read on each graph replay."""
    storage, counts, ids, values, cu, mapping, temp, cut = _insert_inputs(
        blocks, index_dtype, 4111 + blocks
    )
    saved_storage, saved_counts, saved_cut = (
        storage.clone(),
        counts.clone(),
        cut.clone(),
    )
    expected_storage = storage.clone()
    expected_counts = counts.clone()
    insert_resampled(
        expected_storage[:, 1:7], expected_counts, ids, values, cu, mapping, temp
    )
    expected_counts = torch.minimum(expected_counts, cut + 1)
    insert_resampled(storage[:, 1:7], counts, ids, values, cu, mapping, temp, cut)
    assert torch.equal(storage, expected_storage)
    assert torch.equal(counts, expected_counts)
    assert counts.dtype == torch.int32
    assert torch.equal(cut, saved_cut)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side), torch.cuda.graph(graph):
        insert_resampled(storage[:, 1:7], counts, ids, values, cu, mapping, temp, cut)
    torch.cuda.current_stream().wait_stream(side)
    for shift in (0, 1, 3):
        storage.copy_(saved_storage)
        counts.copy_(saved_counts)
        cut.copy_((saved_cut + shift) % 7 - 1)
        expected_storage = saved_storage.clone()
        expected_counts = saved_counts.clone()
        insert_resampled(
            expected_storage[:, 1:7], expected_counts, ids, values, cu, mapping, temp
        )
        expected_counts = torch.minimum(expected_counts, cut + 1)
        graph.replay()
        assert torch.equal(storage, expected_storage)
        assert torch.equal(counts, expected_counts)


def _dead_row_inputs(temperature):
    """Nine requests of five drafts on the production path's shapes (DeepSeek
    V4.1's vocabulary), and cuts from none live to all of them and past them (a
    request the draft combine does not clamp)."""
    torch.manual_seed(5309)
    inputs = _build_rejection_sample_inputs(
        torch.randn(129280, device="cuda"),
        torch.randn(129280, device="cuda"),
        5,
        temperature,
        num_trials=9,
    )
    inputs["draft_logits"] = None
    cut = torch.tensor([0, 1, 2, 3, 4, 5, 9, 2, 0], dtype=torch.int32, device="cuda")
    return inputs, cut


def test_greedy_rejection_sample_with_dead_row_cut_is_the_minimum():
    """At temperature 0, ``rejection_sample(..., dead_row_cut=cut)`` is
    ``torch.minimum(num_sampled, cut + 1)`` of verification without the cut, with
    the same committed tokens, on the production path (block verification, one-hot
    drafts, FP32 draws): greedy verification goes token by token, and the cut's row
    gives its target argmax either way."""
    inputs, cut = _dead_row_inputs(0.0)
    sampled, num_sampled = _rejection_sample(
        **inputs, num_speculative_steps=5, use_block_verification=True
    )
    capped_sampled, capped = _rejection_sample(
        **inputs,
        num_speculative_steps=5,
        use_block_verification=True,
        dead_row_cut=cut,
    )
    assert torch.equal(capped, torch.minimum(num_sampled, cut + 1))
    committed = torch.arange(6, device="cuda")[None, :] < capped[:, None]
    assert torch.equal(capped_sampled[committed], sampled[committed])


def test_sampled_rejection_sample_ends_each_block_at_its_dead_row_cut():
    """At temperature 1, ``rejection_sample(..., dead_row_cut=cut)`` commits what
    verification commits with the drafts from each request's cut on as -1
    placeholders, which end a block: at most the cut plus one tokens."""
    inputs, cut = _dead_row_inputs(1.0)
    sampled, num_sampled = _rejection_sample(
        **inputs,
        num_speculative_steps=5,
        use_block_verification=True,
        dead_row_cut=cut,
    )
    drafts = inputs["draft_sampled"].view(9, 6).clone()
    drafts[torch.arange(6, device="cuda")[None, :] > cut[:, None]] = -1
    expected, counts = _rejection_sample(
        **{**inputs, "draft_sampled": drafts.view(-1)},
        num_speculative_steps=5,
        use_block_verification=True,
    )
    assert torch.equal(num_sampled, counts)
    assert (num_sampled <= cut + 1).all()
    committed = torch.arange(6, device="cuda")[None, :] < counts[:, None]
    assert torch.equal(sampled[committed], expected[committed])


def _rejection_sampler_owner(monkeypatch, *, block, watermark=None, fp64=False):
    """A RejectionSampler with just what ``register_warmups`` reads."""
    monkeypatch.setattr(
        rejection_sampler_module,
        "get_current_vllm_config",
        lambda: SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=4)
        ),
    )
    owner = rejection_sampler_module.RejectionSampler.__new__(
        rejection_sampler_module.RejectionSampler
    )
    owner.sampler = SimpleNamespace(use_fp64_gumbel=fp64)
    owner.num_speculative_steps = owner.num_draft_steps = 5
    owner.watermark_key = watermark
    owner.use_block_verification = block
    return owner


@pytest.mark.parametrize("draft_logits,watermark", [(True, None), (False, 42)])
def test_dead_rows_declare_the_capped_insertion(monkeypatch, draft_logits, watermark):
    """A step that can have dead rows and verifies draft by draft declares the
    capped insertion beside the uncapped one, for every index dtype, before the
    cache freezes."""
    owner = _rejection_sampler_owner(monkeypatch, block=False, watermark=watermark)
    registry = JitWarmupRegistry(None)
    with registry.activate():
        owner.register_warmups(
            logits=[(torch.float32, 129280)],
            processed_logits=[(torch.float32, 129280)],
            vocab_size=129280,
            has_draft_logits=draft_logits,
            dead_rows=True,
        )
    calls = [c for c in prepare.declared_calls(registry) if c[0] is insert_kernel]
    keys = {(args[0], args[2], args[-1]) for _, args, _ in calls}
    blocks = {127, 4} if draft_logits else {127}
    assert keys == {
        (b, index, limited)
        for b in blocks
        for index in ("int32", "int64")
        for limited in (False, True)
    }
    prepare.prepare_declared(registry)


def test_dead_rows_with_block_verification_declare_the_cut(monkeypatch):
    """Block verification ends each block at the dead-row cut instead of capping
    the count after it: a step that can have dead rows declares the uncapped
    insertion only, and verification and resampling with the cut."""
    owner = _rejection_sampler_owner(monkeypatch, block=True)
    owner.sampler = SimpleNamespace(use_fp64_gumbel=False, logprobs_mode="raw_logprobs")
    owner.synthetic_conditional_rates = None
    registry = JitWarmupRegistry(None)
    with registry.activate():
        owner.register_warmups(
            logits=[(torch.float32, 129280)],
            processed_logits=[(torch.float32, 129280)],
            vocab_size=129280,
            has_draft_logits=False,
            dead_rows=True,
        )
    calls = prepare.declared_calls(registry)
    inserts = {
        (args[0], args[2], args[-1]) for f, args, _ in calls if f is insert_kernel
    }
    assert inserts == {(127, index, False) for index in ("int32", "int64")}
    cuts = {
        args[-1]
        for f, args, _ in calls
        if f is tlr.verify_kernel or f is tlr.resample_kernel
    }
    assert cuts == {False, True}


@pytest.mark.parametrize(
    "draft_logits,watermark,fp64",
    [(True, None, False), (False, 42, False), (False, None, True)],
)
def test_dead_rows_refuse_block_verification_the_tilelang_kernels_do_not_serve(
    monkeypatch, draft_logits, watermark, fp64
):
    """Block verification with draft logits, a watermark or FP64 draws runs as the
    Triton kernels, which weigh every draft of a block against the rows after it:
    with dead rows it is refused when the step's kernels are declared, before
    anything is served."""
    owner = _rejection_sampler_owner(
        monkeypatch, block=True, watermark=watermark, fp64=fp64
    )
    with pytest.raises(ValueError, match="TileLang kernels"):
        owner.register_warmups(
            logits=[(torch.float32, 129280)],
            processed_logits=[(torch.float32, 129280)],
            vocab_size=129280,
            has_draft_logits=draft_logits,
            dead_rows=True,
        )
