# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request-slot, draft-prefix and vocabulary-boundary contracts for V2 controls."""

import pytest
import torch

pytest.importorskip("triton")
pytest.importorskip("tilelang")
if not torch.cuda.is_available():
    pytest.skip("CUDA required for sampling controls", allow_module_level=True)

from spark_ds41.sampling import penalties
from spark_ds41.sampling import tilelang_auxiliary as auxiliary
from spark_ds41.sampling import tilelang_controls as candidate
from spark_ds41.sampling.min_p import _min_p_kernel
from spark_ds41.sampling.penalties import _bincount_kernel, _penalties_kernel
from vllm.platforms import current_platform

_SM12X = pytest.mark.skipif(
    not current_platform.is_device_capability_family(120),
    reason="TileLang sampling controls target SM120/SM121",
)


def assert_bits(actual, expected):
    if actual.is_floating_point():
        # NaN payloads are not part of the logits-processor contract.
        assert torch.equal(torch.isnan(actual), torch.isnan(expected))
        valid = ~torch.isnan(expected)
        mismatch = (actual.view(torch.int32) != expected.view(torch.int32)) & valid
        examples = mismatch.nonzero()[:8]
        assert not mismatch.any(), [
            (index.tolist(), actual[tuple(index)].item(), expected[tuple(index)].item())
            for index in examples
        ]
    else:
        assert torch.equal(actual, expected)


def min_p_case(rows, vocab, index_dtype, *, padded=False, nonfinite=False):
    torch.manual_seed(18093)
    logits = torch.randn((rows, vocab + (19 if padded else 0)), device="cuda")
    logits = logits[:, :vocab]
    mapping = torch.randperm(rows + 7, device="cuda")[:rows].to(index_dtype)
    thresholds = torch.tensor(
        [0.0, 0.01, 0.1, 0.7, 1.0] * ((rows + 11) // 5), device="cuda"
    )[: rows + 7]
    if nonfinite:
        thresholds.fill_(0.1)
        logits[0].fill_(-float("inf"))
        if rows > 1:
            logits[1, 0] = float("nan")
        if rows > 2:
            logits[2, -1] = float("inf")
        if rows > 3:
            logits[3].fill_(float("nan"))
        if rows > 4 and vocab > 1024:
            logits[4, :1024] = float("nan")
    return logits, mapping, thresholds


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("vocab", [1, 33, 1023, 1025, 129280])
@pytest.mark.parametrize("nonfinite", [False, True])
def test_min_p_matches_triton_at_vocabulary_boundaries(index_dtype, vocab, nonfinite):
    logits, mapping, thresholds = min_p_case(
        6, vocab, index_dtype, padded=True, nonfinite=nonfinite
    )
    expected = torch.empty_strided(logits.shape, logits.stride(), device="cuda")
    expected.copy_(logits)
    _min_p_kernel[(logits.shape[0],)](
        expected, expected.stride(0), mapping, thresholds, vocab, BLOCK_SIZE=1024
    )
    candidate.apply_min_p(logits, mapping, thresholds)
    assert_bits(logits, expected)


@pytest.mark.parametrize("seed", range(48291, 48299))
def test_min_p_preserves_threshold_boundary_at_full_serving_batch(seed):
    rows, vocab, states = 96, 129280, 105
    torch.manual_seed(seed)
    mapping = torch.randperm(states, device="cuda")[:rows]
    logits = torch.randn((rows, vocab), device="cuda")
    thresholds = torch.full((states,), 0.1, device="cuda")
    thresholds[::5] = 0
    expected = logits.clone()
    _min_p_kernel[(rows,)](expected, vocab, mapping, thresholds, vocab, BLOCK_SIZE=1024)
    candidate.apply_min_p(logits, mapping, thresholds)
    assert_bits(logits, expected)


def penalties_case(rows, vocab, index_dtype, *, padded=False):
    torch.manual_seed(31037)
    states = rows + 7
    stride = vocab + (17 if padded else 0)
    logits = torch.randn((rows, stride), device="cuda")[:, :vocab]
    mapping = (torch.arange(rows, device="cuda") // 6 + 2).to(index_dtype)
    positions = (torch.arange(rows, device="cuda") % 6).int()
    tokens = torch.randint(vocab, (rows,), dtype=torch.int32, device="cuda")
    rep = torch.tensor([1.0, 0.5, 1.3, 2.0] * ((states + 3) // 4), device="cuda")[
        :states
    ]
    freq = torch.tensor([0.0, 0.25, -0.3] * ((states + 2) // 3), device="cuda")[:states]
    pres = torch.tensor([0.0, -0.5, 0.75] * ((states + 2) // 3), device="cuda")[:states]
    mask = torch.randint(
        -(2**31),
        2**31 - 1,
        (states, (vocab + 31) // 32),
        dtype=torch.int32,
        device="cuda",
    )
    counts = torch.randint(0, 8, (states, vocab), dtype=torch.int32, device="cuda")
    # One completely disabled request alongside requests with every penalty enabled.
    rep[2], freq[2], pres[2] = 1, 0, 0
    return logits, mapping, tokens, positions, rep, freq, pres, mask, counts


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("vocab", [33, 8191, 8193, 129280])
@pytest.mark.parametrize("nonfinite", [False, True])
def test_penalties_count_only_preceding_drafts(index_dtype, vocab, nonfinite):
    args = penalties_case(17, vocab, index_dtype, padded=True)
    logits, mapping, tokens, pos, rep, freq, pres, mask, counts = args
    if nonfinite:
        logits[:, :8] = torch.tensor(
            [
                -float("inf"),
                float("inf"),
                float("nan"),
                0.0,
                -0.0,
                1.17549435e-38,
                1.40129846e-45,
                -1.40129846e-45,
            ],
            device="cuda",
        )
    expected = torch.empty_strided(logits.shape, logits.stride(), device="cuda")
    expected.copy_(logits)
    _penalties_kernel[(17, (vocab + 8191) // 8192)](
        expected,
        expected.stride(0),
        mapping,
        tokens,
        pos,
        rep,
        freq,
        pres,
        mask,
        mask.stride(0),
        counts,
        counts.stride(0),
        vocab,
        BLOCK_SIZE=8192,
    )
    candidate.apply_penalties(*args)
    assert_bits(logits, expected)


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("length", [1, 1023, 1025, 8192])
@pytest.mark.parametrize("initial", [0, 7])
def test_bincount_distinguishes_prompt_bits_and_output_counts(
    index_dtype, length, initial
):
    torch.manual_seed(29401)
    states, rows, vocab = 9, 4, 129280
    tokens = torch.randint(
        vocab, (states, length + 11), dtype=torch.int32, device="cuda"
    )
    tokens[:, ::3] = 31
    mapping = torch.tensor([8, 1, 5, 2], dtype=index_dtype, device="cuda")
    prompt = torch.full((states,), length // 2, dtype=torch.int32, device="cuda")
    prefill = torch.full((states,), length, dtype=torch.int32, device="cuda")
    mask = torch.zeros((states, (vocab + 31) // 32), dtype=torch.int32, device="cuda")
    counts = torch.zeros((states, vocab), dtype=torch.int32, device="cuda")
    mask.fill_(initial)
    counts.fill_(initial)
    expected_mask, expected_counts = mask.clone(), counts.clone()
    _bincount_kernel[(rows, (length + 1023) // 1024)](
        mapping,
        tokens,
        tokens.stride(0),
        prompt,
        prefill,
        expected_mask,
        mask.stride(0),
        expected_counts,
        counts.stride(0),
        BLOCK_SIZE=1024,
    )
    candidate.accumulate_bincount(
        mapping, tokens, prompt, prefill, mask, counts, length
    )
    assert_bits(mask, expected_mask)
    assert_bits(counts, expected_counts)


def _bin_buffers(states, vocab, padded):
    """Prompt bits and output counts of garbage, rows padded past the vocabulary
    or not."""
    pad = 13 if padded else 0
    mask = torch.randint(
        -(2**31), 2**31 - 1, (states, (vocab + 31) // 32 + pad), device="cuda"
    ).int()[:, : (vocab + 31) // 32]
    counts = torch.randint(0, 1 << 20, (states, vocab + pad), device="cuda").int()
    return mask, counts[:, :vocab]


@_SM12X
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("vocab", [1, 33, 1023, 1025, 129280])
@pytest.mark.parametrize(
    "rows", [[0], [8], [-1], [3, 7, 3], [-9, 2, -1, 0], list(range(9))]
)
@pytest.mark.parametrize("padded", [False, True])
def test_bincount_rows_cleared_as_index_fill(index_dtype, vocab, rows, padded):
    """The rows the bincount accumulates into, cleared as the int64 cast and two
    index_fill_ calls cleared them: repeated rows, the last, a negative index
    wrapping (-9 is the first of nine); every other element kept."""
    torch.manual_seed(len(rows) + vocab)
    mask, counts = _bin_buffers(9, vocab, padded)
    mapping = torch.tensor(rows, dtype=index_dtype, device="cuda")
    expected_mask, expected_counts = mask.clone(), counts.clone()
    idx_long = mapping.long()
    expected_mask.index_fill_(0, idx_long, 0)
    expected_counts.index_fill_(0, idx_long, 0)
    candidate.clear_bincount_rows(mapping, mask, counts)
    assert_bits(mask, expected_mask)
    assert_bits(counts, expected_counts)


@_SM12X
@pytest.mark.parametrize("length", [0, 1, 1025, 8192])
@pytest.mark.parametrize("num_rows", [1, 4])
def test_bincount_clears_then_accumulates(length, num_rows):
    """``penalties.bincount`` (the clear, then the accumulation) against the torch
    clear it replaced followed by the Triton kernel, from garbage rows, at the
    runner's int32 request indices (a request with no prefill tokens cleared)."""
    torch.manual_seed(length + num_rows)
    states, vocab = 9, 129280
    tokens = torch.randint(
        vocab, (states, length + 11), dtype=torch.int32, device="cuda"
    )
    tokens[:, ::3] = 31
    mapping = torch.tensor([8, 1, 5, 2][:num_rows], dtype=torch.int32, device="cuda")
    prompt = torch.full((states,), length // 2, dtype=torch.int32, device="cuda")
    prefill = torch.full((states,), length, dtype=torch.int32, device="cuda")
    mask, counts = _bin_buffers(states, vocab, False)
    expected_mask, expected_counts = mask.clone(), counts.clone()
    idx_long = mapping.long()
    expected_mask.index_fill_(0, idx_long, 0)
    expected_counts.index_fill_(0, idx_long, 0)
    if length:
        _bincount_kernel[(num_rows, (length + 1023) // 1024)](
            mapping,
            tokens,
            tokens.stride(0),
            prompt,
            prefill,
            expected_mask,
            mask.stride(0),
            expected_counts,
            counts.stride(0),
            BLOCK_SIZE=1024,
        )
    penalties.bincount(mapping, tokens, prompt, prefill, mask, counts, length)
    assert_bits(mask, expected_mask)
    assert_bits(counts, expected_counts)


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("word_count", [1, 7, 33, 129])
def test_bad_words_match_across_committed_and_draft_boundary(index_dtype, word_count):
    from spark_ds41.sampling.bad_words import _bad_words_kernel

    rows, states, vocab = 18, 11, 129280
    logits = torch.randn((rows, vocab + 13), device="cuda")[:, :vocab]
    mapping = (torch.arange(rows, device="cuda") // 6 + 2).to(index_dtype)
    pos = (torch.arange(rows, device="cuda") % 6).int()
    inputs = (torch.arange(rows, device="cuda") % 6 + 50).int()
    tokens = torch.full((states, 50), 50, dtype=torch.int32, device="cuda")
    prompt = torch.full((states,), 10, dtype=torch.int32, device="cuda")
    total = torch.full_like(prompt, 16)
    words = torch.full((states, word_count * 3), 50, dtype=torch.int32, device="cuda")
    words[:, 2::3] = torch.arange(word_count, device="cuda") + 80
    offsets = (torch.arange(word_count + 1, device="cuda") * 3).int().repeat(states, 1)
    num_words = torch.full_like(prompt, word_count)
    num_words[3] = 0
    expected = logits.clone()
    _bad_words_kernel[(rows, word_count)](
        expected,
        expected.stride(0),
        mapping,
        words,
        words.stride(0),
        offsets,
        offsets.stride(0),
        num_words,
        tokens,
        tokens.stride(0),
        prompt,
        total,
        inputs,
        pos,
    )
    auxiliary.apply_bad_words(
        logits,
        mapping,
        words,
        offsets,
        num_words,
        tokens,
        prompt,
        total,
        inputs,
        pos,
        word_count,
    )
    assert_bits(logits, expected)


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("length", [0, 1, 1023, 1025, 8192])
def test_prompt_ids_shift_each_chunk_to_its_next_token(index_dtype, length):
    from spark_ds41.sampling.prompt_logprob import _prompt_logprobs_token_ids_kernel

    states = 9
    mapping = torch.tensor([8, 2, 4], device="cuda", dtype=index_dtype)
    starts = torch.tensor(
        [0, length, length + 3, length + 10], device="cuda", dtype=torch.int32
    )
    computed = torch.arange(states, device="cuda", dtype=torch.int32) * 3
    tokens = torch.randint(
        129280, (states, length + 100), device="cuda", dtype=torch.int32
    )
    output = torch.full((length + 10,), -7, device="cuda", dtype=torch.int64)
    expected = output.clone()
    _prompt_logprobs_token_ids_kernel[(3,)](
        expected, starts, mapping, computed, tokens, tokens.stride(0), BLOCK_SIZE=1024
    )
    auxiliary.prompt_token_ids(output, starts, mapping, computed, tokens)
    assert_bits(output, expected)


def test_prompt_ids_accepts_padded_query_starts_buffer():
    from spark_ds41.sampling.prompt_logprob import _prompt_logprobs_token_ids_kernel

    states = 9
    mapping = torch.tensor([8, 2, 4], device="cuda", dtype=torch.int64)
    starts = torch.zeros((25,), device="cuda", dtype=torch.int32)
    starts[:4] = torch.tensor([0, 5, 8, 15], device="cuda", dtype=torch.int32)
    computed = torch.arange(states, device="cuda", dtype=torch.int32) * 3
    tokens = torch.randint(129280, (states, 128), device="cuda", dtype=torch.int32)
    output = torch.full((15,), -7, device="cuda", dtype=torch.int64)
    expected = output.clone()
    _prompt_logprobs_token_ids_kernel[(3,)](
        expected, starts, mapping, computed, tokens, tokens.stride(0), BLOCK_SIZE=1024
    )
    auxiliary.prompt_token_ids(output, starts, mapping, computed, tokens)
    assert_bits(output, expected)


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("topk", [0, 1, 7, 1024])
def test_custom_logprob_ids_override_topk_and_clear_the_rest(index_dtype, topk):
    """Every column is written: the Triton reference over the zeros the outputs
    were allocated with before, from garbage outputs here."""
    from spark_ds41.sampling.logprob import _fill_logprob_token_ids_kernel

    states, rows = 11, 6
    cols = max(topk, 17)
    output = torch.full((rows, cols + 1), -19, device="cuda", dtype=torch.int64)
    valid = torch.ones_like(output, dtype=torch.bool)
    mapping = torch.tensor([10, 2, 4, 7, 5, 8], device="cuda", dtype=index_dtype)
    sampled = torch.randint(129280, (rows,), device="cuda", dtype=torch.int64)
    top_ids = torch.randint(
        129280, (rows, max(topk, 1)), device="cuda", dtype=torch.int32
    )
    count = torch.zeros(states, device="cuda", dtype=torch.int32)
    count[mapping[::2]] = 17
    custom = torch.randint(129280, (states, 17), device="cuda", dtype=torch.int32)
    if topk == 0:
        # The owner reuses the state-capacity tensor as an unused pointer.
        top_ids = custom
    expected = torch.zeros_like(output)
    expected_valid = torch.zeros_like(valid)
    _fill_logprob_token_ids_kernel[(rows,)](
        expected,
        expected.stride(0),
        expected_valid,
        valid.stride(0),
        sampled,
        top_ids,
        top_ids.stride(0),
        mapping,
        count,
        custom,
        custom.stride(0),
        NUM_TOPK=topk,
        PADDED_COLS=1 << (cols - 1).bit_length(),
    )
    auxiliary.fill_token_ids(
        output, valid, sampled, top_ids, mapping, count, custom, topk
    )
    assert_bits(output, expected)
    assert_bits(valid, expected_valid)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("vocab", [33, 8193, 129280])
def test_nan_count_ignores_padded_columns(dtype, vocab):
    from vllm.v1.worker.gpu.metrics.logits import _num_nans_kernel

    logits = torch.randn((6, vocab + 17), device="cuda", dtype=dtype)
    logits[:, vocab:] = float("nan")
    logits[1::2, ::19] = float("nan")
    logits = logits[:, :vocab]
    expected = torch.empty(6, device="cuda", dtype=torch.int32)
    _num_nans_kernel[(6,)](logits, logits.stride(0), expected, vocab, BLOCK_SIZE=8192)
    output = auxiliary.count_nans(logits)
    assert_bits(output, expected)
    assert torch.equal(output, torch.isnan(logits).sum(-1))


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("vocab", [128, 8193, 129280])
@pytest.mark.parametrize("restore", [False, True])
def test_bias_preserves_allowed_logits_and_applies_bias_before_stop_mask(
    index_dtype, vocab, restore
):
    from spark_ds41.sampling import tilelang_bias
    from spark_ds41.sampling.logit_bias import _bias_kernel

    torch.manual_seed(81419)
    states, rows, width = 11, 6, 32
    logits = torch.randn((rows, vocab + 13), device="cuda")[:, :vocab]
    mapping = torch.tensor([8, 2, 4, 7, 1, 5], device="cuda", dtype=index_dtype)
    positions = torch.arange(rows, device="cuda", dtype=torch.int64) + 3
    num_allowed = torch.zeros(states, device="cuda", dtype=torch.int32)
    num_allowed[mapping[::2]] = width
    allowed = torch.arange(width, device="cuda", dtype=torch.int32).repeat(states, 1)
    num_bias = torch.full_like(num_allowed, width)
    bias_ids = allowed.clone()
    biases = torch.randn((states, width), device="cuda")
    min_lens = torch.full_like(num_allowed, 5)
    num_stops = torch.full_like(num_allowed, 3)
    restore_rows = torch.ones_like(num_allowed)
    stops = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32).repeat(states, 1)
    expected = torch.empty_strided(logits.shape, logits.stride(), device="cuda")
    expected.copy_(logits)
    _bias_kernel[(rows,)](
        expected,
        expected.stride(0),
        vocab,
        mapping,
        num_allowed,
        allowed,
        allowed.stride(0),
        num_bias,
        bias_ids,
        bias_ids.stride(0),
        biases,
        biases.stride(0),
        positions,
        min_lens,
        num_stops,
        restore_rows,
        stops,
        stops.stride(0),
        BLOCK_SIZE=width,
        LOGITS_BLOCK_SIZE=8192,
        CHECK_ALL_MASKED_ROWS=restore,
    )
    tilelang_bias.apply_logit_bias(
        logits,
        mapping,
        positions,
        num_allowed,
        allowed,
        num_bias,
        bias_ids,
        biases,
        min_lens,
        num_stops,
        restore_rows,
        stops,
        restore,
    )
    assert_bits(logits, expected)


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("vocab", [128, 8193, 129280])
def test_bias_restores_stops_when_only_nan_or_masked_logits_remain(index_dtype, vocab):
    """The all-masked check ignores NaN, as Triton's maximum does: a row whose only
    logit left after the stop mask is NaN restores its stop tokens."""
    from spark_ds41.sampling import tilelang_bias
    from spark_ds41.sampling.logit_bias import _bias_kernel

    torch.manual_seed(52031)
    states, rows, width = 9, 5, 8
    logits = torch.randn((rows, vocab), device="cuda")
    mapping = torch.tensor([3, 0, 6, 1, 8], device="cuda", dtype=index_dtype)
    positions = torch.zeros(rows, device="cuda", dtype=torch.int64)
    # Row 0 allows only its stop tokens; rows 1-4 also allow token 3, which is NaN
    # in row 1, finite in row 2, and -inf in rows 3 and 4. Row 3's stop logits are
    # NaN, +inf and finite; row 4's are all -inf.
    num_allowed = torch.zeros(states, device="cuda", dtype=torch.int32)
    num_allowed[mapping] = torch.tensor([3, 4, 4, 4, 4], device="cuda").int()
    allowed = torch.arange(width, device="cuda", dtype=torch.int32).repeat(states, 1)
    logits[1, 3] = float("nan")
    logits[3:, 3] = -float("inf")
    logits[3, 0] = float("nan")
    logits[3, 1] = float("inf")
    logits[4, :3] = -float("inf")
    num_bias = torch.zeros_like(num_allowed)
    bias_ids = allowed.clone()
    biases = torch.zeros((states, width), device="cuda")
    min_lens = torch.full_like(num_allowed, 5)
    num_stops = torch.full_like(num_allowed, 3)
    restore_rows = torch.ones_like(num_allowed)
    stops = torch.zeros((states, width), device="cuda", dtype=torch.int32)
    stops[:, :3] = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32)
    expected = logits.clone()
    _bias_kernel[(rows,)](
        expected,
        expected.stride(0),
        vocab,
        mapping,
        num_allowed,
        allowed,
        allowed.stride(0),
        num_bias,
        bias_ids,
        bias_ids.stride(0),
        biases,
        biases.stride(0),
        positions,
        min_lens,
        num_stops,
        restore_rows,
        stops,
        stops.stride(0),
        BLOCK_SIZE=width,
        LOGITS_BLOCK_SIZE=8192,
        CHECK_ALL_MASKED_ROWS=True,
    )
    tilelang_bias.apply_logit_bias(
        logits,
        mapping,
        positions,
        num_allowed,
        allowed,
        num_bias,
        bias_ids,
        biases,
        min_lens,
        num_stops,
        restore_rows,
        stops,
        True,
    )
    assert_bits(logits, expected)
    # Rows 0 and 1 restored their stop tokens; row 2 kept them masked.
    assert (
        torch.isfinite(expected[0, :3]).all() and torch.isfinite(expected[1, :3]).all()
    )
    assert (expected[2, :3] == -float("inf")).all()


@pytest.mark.parametrize("vocab", [128, 8193, 129280])
def test_bias_restore_decided_by_allowed_ids_whatever_biases_meet_outside(vocab):
    """With an allowed list, the all-masked check reads back only the allowed ids:
    biases on ids outside the list meet the fill's -inf and leave -inf or NaN
    (+inf, -inf, NaN and finite biases here), which never keep a row alive. Rows:
    allowed ids all -inf (dead, nothing finite to restore), one allowed id finite
    (stays masked), the allowed ids being stop tokens (restores), no allowed list
    (the row's scan)."""
    from spark_ds41.sampling import tilelang_bias
    from spark_ds41.sampling.logit_bias import _bias_kernel

    torch.manual_seed(70913)
    states, rows, width = 6, 4, 8
    logits = torch.randn((rows, vocab), device="cuda")
    mapping = torch.tensor([2, 0, 5, 3], device="cuda", dtype=torch.int64)
    positions = torch.zeros(rows, device="cuda", dtype=torch.int64)
    allowed = torch.zeros((states, width), device="cuda", dtype=torch.int32)
    num_allowed = torch.zeros(states, device="cuda", dtype=torch.int32)
    allowed[2, :2] = torch.tensor([3, 4], device="cuda", dtype=torch.int32)
    num_allowed[2] = 2
    logits[0, 3:5] = -float("inf")
    allowed[0, :2] = torch.tensor([3, 4], device="cuda", dtype=torch.int32)
    num_allowed[0] = 2
    logits[1, 4] = -float("inf")
    allowed[5, :2] = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    num_allowed[5] = 2
    bias_ids = torch.zeros((states, width), device="cuda", dtype=torch.int32)
    bias_ids[:, :4] = torch.tensor([10, 11, 12, 13], device="cuda", dtype=torch.int32)
    biases = torch.zeros((states, width), device="cuda")
    biases[:, :4] = torch.tensor(
        [float("inf"), -float("inf"), float("nan"), 5.0], device="cuda"
    )
    num_bias = torch.full_like(num_allowed, 4)
    min_lens = torch.full_like(num_allowed, 5)
    num_stops = torch.full_like(num_allowed, 3)
    restore_rows = torch.ones_like(num_allowed)
    stops = torch.zeros((states, width), device="cuda", dtype=torch.int32)
    stops[:, :3] = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32)
    expected = logits.clone()
    _bias_kernel[(rows,)](
        expected,
        expected.stride(0),
        vocab,
        mapping,
        num_allowed,
        allowed,
        allowed.stride(0),
        num_bias,
        bias_ids,
        bias_ids.stride(0),
        biases,
        biases.stride(0),
        positions,
        min_lens,
        num_stops,
        restore_rows,
        stops,
        stops.stride(0),
        BLOCK_SIZE=width,
        LOGITS_BLOCK_SIZE=8192,
        CHECK_ALL_MASKED_ROWS=True,
    )
    tilelang_bias.apply_logit_bias(
        logits,
        mapping,
        positions,
        num_allowed,
        allowed,
        num_bias,
        bias_ids,
        biases,
        min_lens,
        num_stops,
        restore_rows,
        stops,
        True,
    )
    assert_bits(logits, expected)
    # Row 2 restored its allowed stop tokens; row 1 kept its stops masked. Row 0's
    # stops are outside its allowed list: the fill left nothing finite to restore.
    assert torch.isfinite(expected[2, :2]).all()
    assert (expected[1, :3] == -float("inf")).all()
    assert (expected[0, :3] == -float("inf")).all()


@pytest.mark.parametrize("vocab", [8192, 8193, 129280])
def test_bias_restore_scan_finds_the_last_live_column(vocab):
    """The all-masked scan stops at the first tile with a live column: rows whose
    only live column (after the stop mask) is in the first tile, a middle one, the
    last whole tile or the partial tail, a row whose only other value is NaN, and a
    dead row, against Triton's full-row maximum."""
    from spark_ds41.sampling import tilelang_bias
    from spark_ds41.sampling.logit_bias import _bias_kernel

    torch.manual_seed(31337)
    columns = sorted(
        {5, vocab // 2, max(vocab - vocab % 8192 - 1, 5), vocab - 1} - {0, 1, 2}
    )
    rows = len(columns) + 2
    states, width = rows, 8
    logits = torch.full((rows, vocab), -float("inf"), device="cuda")
    for row, column in enumerate(columns):
        logits[row, column] = 1.5
    logits[len(columns), vocab - 1] = float("nan")
    logits[:, :3] = torch.randn(rows, 3, device="cuda")  # the stop tokens
    mapping = torch.arange(rows, device="cuda", dtype=torch.int64)
    positions = torch.zeros(rows, device="cuda", dtype=torch.int64)
    zeros = torch.zeros(states, device="cuda", dtype=torch.int32)
    allowed = torch.zeros((states, width), device="cuda", dtype=torch.int32)
    bias_ids = torch.zeros((states, width), device="cuda", dtype=torch.int32)
    biases = torch.zeros((states, width), device="cuda")
    min_lens = zeros + 5
    num_stops = zeros + 3
    restore_rows = zeros + 1
    stops = torch.zeros((states, width), device="cuda", dtype=torch.int32)
    stops[:, :3] = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32)
    expected = logits.clone()
    _bias_kernel[(rows,)](
        expected,
        expected.stride(0),
        vocab,
        mapping,
        zeros,
        allowed,
        allowed.stride(0),
        zeros,
        bias_ids,
        bias_ids.stride(0),
        biases,
        biases.stride(0),
        positions,
        min_lens,
        num_stops,
        restore_rows,
        stops,
        stops.stride(0),
        BLOCK_SIZE=width,
        LOGITS_BLOCK_SIZE=8192,
        CHECK_ALL_MASKED_ROWS=True,
    )
    tilelang_bias.apply_logit_bias(
        logits,
        mapping,
        positions,
        zeros,
        allowed,
        zeros,
        bias_ids,
        biases,
        min_lens,
        num_stops,
        restore_rows,
        stops,
        True,
    )
    assert_bits(logits, expected)
    # Live rows keep their stops masked; the NaN and dead rows restore them.
    assert (expected[: len(columns), :3] == -float("inf")).all()
    assert torch.isfinite(expected[len(columns) :, :3]).all()
