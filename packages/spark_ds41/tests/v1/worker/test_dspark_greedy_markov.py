# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact full-vocabulary DSpark greedy tokens, including graph replay."""

from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from spark_ds41.spec_decode.dspark_greedy import (
    sample_greedy_markov,
    scratch_shape,
)


@pytest.mark.parametrize("sample_from_anchor", [False, True])
@pytest.mark.parametrize("needs_distribution", [False, True])
def test_sequential_sharded_sampling_preserves_each_token(
    sample_from_anchor, needs_distribution, monkeypatch
):
    from spark_ds41.sampling import tilelang_inputs
    from spark_ds41.spec_decode.dspark import DSparkSpeculator

    gather_calls = 0

    def gather(source, indices):
        nonlocal gather_calls
        gather_calls += 1
        return source[indices]

    # The heads' TileLang row gather (its own GPU test) as torch, on the host.
    monkeypatch.setattr(tilelang_inputs, "gather_hidden_rows", gather)

    shared = torch.zeros(2, dtype=torch.int64)
    seen_anchors = []

    def embed(ids):
        seen_anchors.append(ids.clone())
        return ids[:, None].float()

    def sample(base, bias):
        return shared.copy_((base + bias).argmax(-1))

    # Distinct position maxima expose overwrites from a reused argmax output.
    base = torch.tensor([[3.0, 0.0], [0.0, 3.0], [3.0, 0.0], [0.0, 3.0]])
    model = SimpleNamespace(
        supports_local_draft_argmax=lambda: True,
        compute_local_draft_logits=Mock(return_value=base),
        markov_embed=embed,
        compute_local_markov_bias=lambda x: x.expand(-1, 2),
        sample_local_draft_logits=Mock(side_effect=sample),
        gather_local_draft_logits=Mock(side_effect=lambda b, m: b + m),
    )
    spec = SimpleNamespace(
        _draft_topk=None,
        num_speculative_steps=2,
        sample_from_anchor=sample_from_anchor,
        model=model,
        sample_indices=torch.arange(4),
        sample_idx_mapping=torch.tensor([0, 0, 1, 1]),
        sample_pos=torch.arange(4),
        use_confidence_head=False,
        input_buffers=SimpleNamespace(input_ids=torch.tensor([5, 9])),
        _anchor_idx=torch.tensor([0, 1]),
        draft_tokens=torch.full((2, 2), -1, dtype=torch.int64),
        draft_logits=object() if needs_distribution else None,
        acceptance_estimator=None,
        _sample_logits=Mock(side_effect=lambda logits, *args: logits.argmax(-1)),
    )
    spec._vocab_parallel_greedy = MethodType(
        DSparkSpeculator._vocab_parallel_greedy, spec
    )
    hidden = torch.arange(48, dtype=torch.float32).reshape(6, 8)
    DSparkSpeculator._sample_sequential(spec, 2, hidden)
    assert gather_calls == (0 if sample_from_anchor else 1)
    assert torch.equal(model.compute_local_draft_logits.call_args.args[0], hidden[:4])
    assert spec.draft_tokens.tolist() == [[0, 1], [0, 1]]
    assert [ids.tolist() for ids in seen_anchors] == [[5, 9], [0, 0]]
    assert model.sample_local_draft_logits.call_count == (
        0 if needs_distribution else 2
    )
    assert model.gather_local_draft_logits.call_count == (
        2 if needs_distribution else 0
    )


def _vocab_parallel_speculator(model, rows, n_spec, rank, top2, device):
    """A DSpark speculator's state for the vocabulary-parallel greedy steps, one
    rank's pairs standing in for their all-gather."""
    from spark_ds41.spec_decode.dspark import DSparkSpeculator

    generator = torch.Generator(device=device).manual_seed(rows)
    draft_tokens = torch.full((rows, n_spec), -1, dtype=torch.int64, device=device)
    shape = scratch_shape(rows, 129280)
    spec = SimpleNamespace(
        _draft_topk=None,
        num_speculative_steps=n_spec,
        sample_from_anchor=True,
        model=model,
        use_confidence_head=False,
        input_buffers=SimpleNamespace(
            input_ids=torch.randint(
                0, 129280, (rows * n_spec,), generator=generator, device=device,
                dtype=torch.int32,
            )
        ),
        _anchor_idx=torch.arange(rows, device=device) * n_spec,
        sample_idx_mapping=torch.arange(rows * n_spec, device=device),
        sample_pos=torch.arange(rows * n_spec, device=device),
        draft_tokens=draft_tokens,
        draft_logits=None,
        acceptance_estimator=None,
        _enable_top2_branch=top2,
        _top2_branch_margin=0.25 if top2 else 0.0,
        _top2_branch_weight=1.0,
        _markov_conf_weight=torch.randn(
            rank, generator=generator, device=device
        ),
        _greedy_shard_pairs=torch.full((rows, 4), -7.0, device=device),
        _greedy_partial_values=torch.empty(shape, device=device),
        _greedy_partial_indices=torch.empty(shape, dtype=torch.int32, device=device),
        _markov_step_embed=torch.empty(
            (rows, rank), dtype=torch.bfloat16, device=device
        ),
        _markov_confidence_embeds=torch.empty(
            (rows, n_spec, rank), dtype=torch.bfloat16, device=device
        ),
        draft_runner_up_tokens=torch.zeros_like(draft_tokens),
        draft_top2_margins=torch.zeros((rows, n_spec), device=device),
    )
    spec._vocab_parallel_greedy = MethodType(
        DSparkSpeculator._vocab_parallel_greedy, spec
    )
    spec._markov_table = MethodType(DSparkSpeculator._markov_table, spec)
    return spec


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("top2", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "padded,shard_vocab,vocab_start",
    [(129280, 129280, 0), (32320, 32320, 96960), (43136, 43008, 86272)],
    ids=["tp1", "tp4", "tp3"],
)
def test_fused_markov_greedy_steps_match_materialized_bias(
    padded, shard_vocab, vocab_start, dtype, top2, monkeypatch
):
    """Every vocabulary-parallel greedy step through the Markov projection's
    fused reduction draws the tokens, runner-ups, margins and next-step
    embeddings that the materialized bias and ``greedy_markov_shard_pair`` draw."""
    from vllm.platforms import current_platform

    if not current_platform.is_device_capability_family(120):
        pytest.skip("TileLang V4.1 kernels target SM120/SM121")
    pytest.importorskip("tilelang")
    from spark_ds41.model.dspark import DSparkDeepseekV4ForCausalLM
    from spark_ds41.tilelang import vocab
    from spark_ds41.spec_decode import dspark as speculator
    from spark_ds41.spec_decode.dspark_greedy import greedy_markov_shard_pair
    from spark_ds41.spec_decode.dspark import DSparkSpeculator

    monkeypatch.setattr(
        speculator, "tensor_model_parallel_all_gather", lambda pairs, dim: pairs
    )
    device, n_spec, rank, max_rows = "cuda", 5, 256, 48
    generator = torch.Generator(device=device).manual_seed(padded)
    w2 = torch.randn(padded, rank, generator=generator, device=device)
    w2 = (w2 * 0.05).bfloat16()
    w2[shard_vocab - 1] = w2[3]  # equal biases at both ends of the shard
    packed = vocab.pack_bf16_weight(w2)
    head = SimpleNamespace(
        weight=packed.values,
        weight_exception_rows=packed.exception_rows,
        weight_exception_entries=packed.exception_entries,
        weight_row_offsets=packed.row_offsets,
        packed_bf16_in_features=rank,
        packed_bf16_exponent_base=packed.exponent_base,
        tilelang_max_rows=max_rows,
        tilelang_markov_head=True,
    )
    vocab.prepare_packed_head(head, dtype)
    table = torch.randn(129280, rank, generator=generator, device=device)
    table = (table * 0.5).bfloat16()
    base = torch.randn(
        max_rows * n_spec, padded, generator=generator, device=device
    ).to(dtype)
    base[::7, 3] = base[::7, shard_vocab - 1] = 9.0  # exact ties across the shard

    def materialized(markov_embed, base_logits, pairs, *, top2):
        """The reduction before the fusion: the shard's bias, then its pairs."""
        bias = vocab.project_head(head, markov_embed)
        shape = scratch_shape(pairs.shape[0], shard_vocab, top2=top2)
        greedy_markov_shard_pair(
            base_logits[:, :shard_vocab],
            bias[:, :shard_vocab],
            vocab_start,
            pairs,
            torch.empty(shape, device=device),
            torch.empty(shape, dtype=torch.int32, device=device),
            top2=top2,
        )

    model = SimpleNamespace(
        supports_local_draft_argmax=lambda: False,
        vocab_parallel_greedy=True,
        draft_id_to_target_id=None,
        draft_vocab_shard=(vocab_start, shard_vocab),
        compute_draft_logits_local=lambda hidden: base[: hidden.shape[0]],
        markov_embed_table=lambda: table,
        model=SimpleNamespace(markov_head=SimpleNamespace(markov_w2=head)),
    )
    fused_pairs = MethodType(
        DSparkDeepseekV4ForCausalLM.markov_greedy_pairs_local, model
    )
    hidden = torch.empty((max_rows * n_spec, 8), device=device)
    for rows in (1, 2, 5, 8, 16, 17, 33, 48):
        drafted = []
        for pairs_of in (materialized, fused_pairs):
            model.markov_greedy_pairs_local = pairs_of
            spec = _vocab_parallel_speculator(model, rows, n_spec, rank, top2, device)
            DSparkSpeculator._sample_sequential(spec, rows, hidden)
            drafted.append(
                (
                    spec.draft_tokens,
                    spec.draft_runner_up_tokens,
                    spec.draft_top2_margins.view(torch.int32),
                    spec._markov_step_embed.view(torch.int16),
                    spec._markov_confidence_embeds.view(torch.int16),
                )
            )
        for materialized_out, fused_out in zip(*drafted):
            assert torch.equal(fused_out, materialized_out), (rows, dtype, top2)
        tokens = drafted[0][0]
        in_shard = (tokens >= vocab_start) & (tokens < vocab_start + shard_vocab)
        assert bool(in_shard.all())
        if rows >= 8:
            # The drafts differ: the steps compared more than one token.
            assert tokens.unique().numel() > n_spec


@pytest.mark.parametrize("fuses", [False, True])
def test_vocab_parallel_warmups_need_the_fused_markov_projection(fuses, monkeypatch):
    """Kernel preparation fails for a Markov head without the fused projection,
    and otherwise declares each draft position's selection alone."""
    from spark_ds41.spec_decode.dflash import DFlashSpeculator
    from spark_ds41.spec_decode import dspark as speculator
    from spark_ds41.spec_decode.dspark import DSparkSpeculator

    monkeypatch.setattr(
        DFlashSpeculator, "register_warmups", lambda self, layouts: None
    )
    monkeypatch.setattr(speculator, "get_tensor_model_parallel_world_size", lambda: 3)
    selections = []
    monkeypatch.setattr(
        speculator,
        "register_select_first_argmax_warmup",
        lambda **kwargs: selections.append(kwargs),
    )
    spec = object.__new__(DSparkSpeculator)
    spec.__dict__.update(
        _draft_topk=None,
        num_speculative_steps=5,
        sample_from_anchor=True,
        draft_logits=None,
        acceptance_estimator=None,
        _enable_top2_branch=False,
        draft_tokens=torch.zeros((4, 5), dtype=torch.int64),
        model=SimpleNamespace(
            supports_local_draft_argmax=lambda: False,
            vocab_parallel_greedy=True,
            draft_id_to_target_id=None,
            fuses_markov_greedy=fuses,
            markov_embed_table=lambda: None,
        ),
    )
    if not fuses:
        with pytest.raises(RuntimeError, match="Markov projection"):
            spec.register_warmups([])
        assert selections == []
        return
    spec.register_warmups([])
    assert [kwargs["ranks"] for kwargs in selections] == [3] * 5


@pytest.mark.parametrize("base_vocab,bias_vocab", [(2049, 2048), (2048, 2049)])
def test_greedy_markov_rejects_mismatched_vocabulary_before_dispatch(
    base_vocab, bias_vocab
):
    """An invalid model head must fail before any GPU buffer is accessed."""
    base = torch.empty((2, base_vocab))
    bias = torch.empty((2, bias_vocab))
    output = torch.empty(2, dtype=torch.int64)
    shape = scratch_shape(2, max(base_vocab, bias_vocab))
    with pytest.raises(ValueError, match="identical shapes"):
        sample_greedy_markov(
            base,
            bias,
            output,
            torch.empty(shape),
            torch.empty(shape, dtype=torch.int32),
        )


@pytest.mark.parametrize("short_values", [False, True])
def test_greedy_markov_rejects_insufficient_scratch_before_dispatch(short_values):
    base = torch.empty((2, 2049))
    bias = torch.empty_like(base)
    output = torch.empty(2, dtype=torch.int64)
    values = torch.empty(3 if short_values else 4)
    indices = torch.empty(4 if short_values else 3, dtype=torch.int32)
    with pytest.raises(ValueError, match="scratch is smaller"):
        sample_greedy_markov(base, bias, output, values, indices)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("vocab", [1, 2047, 2048, 2049, 129280])
@pytest.mark.parametrize("rows", [1, 4])
def test_greedy_markov_exact_replay(dtype, vocab, rows):
    torch.manual_seed(41612)
    storage = torch.randn((rows, 7, vocab), device="cuda", dtype=dtype)
    base = storage[:, 3]
    bias = torch.randn_like(base)
    result = torch.full((rows, 7), -77, device="cuda", dtype=torch.int64)
    output = result[:, 3]
    shape = scratch_shape(rows, vocab)
    values = torch.full(shape, float("nan"), device="cuda")
    indices = torch.full(shape, -1, device="cuda", dtype=torch.int32)
    run = lambda: sample_greedy_markov(base, bias, output, values, indices)
    run()
    torch.testing.assert_close(output, (base + bias).argmax(-1), rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for case in ("mutated", "ties", "negative-infinity", "nan"):
        if case == "mutated":
            base.normal_()
            bias.normal_()
        elif case == "ties":
            base.fill_(-1)
            bias.zero_()
            base[:, 0] = 2
            base[:, -1] = 2
        elif case == "negative-infinity":
            base.fill_(-float("inf"))
            bias.zero_()
        else:
            base.zero_()
            base[:, -1] = float("nan")
            base[:, vocab // 2] = float("nan")
        values.fill_(float("nan"))
        indices.fill_(-1)
        allocated = torch.accelerator.memory_allocated()
        graph.replay()
        torch.accelerator.synchronize()
        assert torch.accelerator.memory_allocated() == allocated
        torch.testing.assert_close(output, (base + bias).argmax(-1), rtol=0, atol=0)
        assert torch.all(result[:, :3] == -77)
        assert torch.all(result[:, 4:] == -77)


def test_vocab_parallel_and_local_greedy_stay_enabled_when_confidence_head_uses_estimator(
    monkeypatch,
):
    """Calibrating confidence_head with OnlineAcceptanceEstimator does not need
    draft logits, so vocabulary-parallel greedy and tp_invariant_confidence stay active."""
    import spark_ds41.spec_decode.dspark as dspark_spec_mod
    from spark_ds41.spec_decode.dspark import (
        DSparkSpeculator,
        _needs_logits_for_acceptance,
    )

    monkeypatch.setattr(
        dspark_spec_mod, "get_tensor_model_parallel_world_size", lambda: 4
    )
    monkeypatch.setattr(
        DSparkSpeculator.__mro__[1], "register_warmups", lambda self, _: None
    )
    selections = []
    monkeypatch.setattr(
        dspark_spec_mod,
        "register_select_first_argmax_warmup",
        lambda **kwargs: selections.append(kwargs),
    )

    spec = DSparkSpeculator.__new__(DSparkSpeculator)
    spec.__dict__.update(
        _draft_topk=None,
        num_speculative_steps=5,
        sample_from_anchor=True,
        draft_logits=None,
        use_confidence_head=True,
        acceptance_estimator=object(),
        _enable_top2_branch=False,
        draft_tokens=torch.zeros((4, 5), dtype=torch.int64),
        model=SimpleNamespace(
            supports_local_draft_argmax=lambda: False,
            vocab_parallel_greedy=True,
            draft_id_to_target_id=None,
            fuses_markov_greedy=True,
            markov_embed_table=lambda: None,
            model=SimpleNamespace(
                confidence_head=SimpleNamespace(tp_invariant=True),
            ),
        ),
    )
    assert not _needs_logits_for_acceptance(spec)
    assert spec._vocab_parallel_greedy(False)
    assert spec.tp_invariant_confidence
    spec.register_warmups([])
    assert [kwargs["ranks"] for kwargs in selections] == [4] * 5

    spec.use_confidence_head = False
    assert _needs_logits_for_acceptance(spec)
    assert not spec._vocab_parallel_greedy(False)
    assert not spec.tp_invariant_confidence


@pytest.mark.parametrize("tp_size", [1, 3, 4])
def test_vocab_parallel_markov_dispatch_and_warmups(tp_size, monkeypatch):
    """Multi-rank TP dispatches step 0 (rows >= 3) to the fused projection and
    L2-hot steps (step >= 1 or rows <= 2) to markov_bias_local +
    greedy_markov_shard_pair, declaring both warmup sets when tp_size > 1."""
    from spark_ds41.spec_decode.dflash import DFlashSpeculator
    from spark_ds41.spec_decode import dspark as speculator
    from spark_ds41.spec_decode.dspark import (
        DSparkSpeculator,
        _use_fused_markov_greedy_step,
    )

    for step in range(5):
        for rows in (1, 2, 3, 4, 8, 16):
            expected = tp_size <= 1 or (step == 0 and rows >= 3)
            assert _use_fused_markov_greedy_step(tp_size, step, rows) is expected

    monkeypatch.setattr(
        DFlashSpeculator, "register_warmups", lambda self, layouts: None
    )
    monkeypatch.setattr(
        speculator, "get_tensor_model_parallel_world_size", lambda: tp_size
    )
    shard_warmups = []
    selections = []
    monkeypatch.setattr(
        speculator,
        "register_greedy_markov_shard_pair_warmup",
        lambda **kwargs: shard_warmups.append(kwargs),
    )
    monkeypatch.setattr(
        speculator,
        "register_select_first_argmax_warmup",
        lambda **kwargs: selections.append(kwargs),
    )
    spec = object.__new__(DSparkSpeculator)
    spec.__dict__.update(
        _draft_topk=None,
        num_speculative_steps=5,
        sample_from_anchor=True,
        draft_logits=None,
        use_confidence_head=True,
        acceptance_estimator=None,
        _enable_top2_branch=True,
        draft_tokens=torch.zeros((4, 5), dtype=torch.int64),
        model=SimpleNamespace(
            supports_local_draft_argmax=lambda: False,
            vocab_parallel_greedy=True,
            draft_id_to_target_id=None,
            fuses_markov_greedy=True,
            draft_vocab_shard=(86272, 43008),
            draft_logits_local_layout=(torch.bfloat16, 43136, 43136),
            markov_embed_table=lambda: None,
        ),
    )
    spec.register_warmups([])
    assert [kwargs["ranks"] for kwargs in selections] == [tp_size] * 5
    if tp_size > 1:
        assert len(shard_warmups) == 5
        assert all(w["vocab"] == 43008 and w["top2"] is True for w in shard_warmups)
    else:
        assert shard_warmups == []


@pytest.mark.parametrize("sample_from_anchor", [False, True])
@pytest.mark.parametrize("active_spec", [1, 2, 4])
def test_pre_drafting_markov_truncation_bit_exact(
    sample_from_anchor, active_spec, monkeypatch
):
    """When adaptive verification lowers num_speculative_tokens below N,
    DSpark slices sample_hidden before lm_head, stops sequential Markov steps at
    active_spec, and produces bit-identical drafts and calibrated confidences."""
    from spark_ds41.sampling import tilelang_inputs
    from spark_ds41.spec_decode import dspark as dspark_spec_mod
    from spark_ds41.spec_decode.dspark import DSparkSpeculator

    n_spec = 5
    num_reqs = 3
    hidden = 16
    rank = 8
    vocab = 32
    torch.manual_seed(1115)

    head_w = torch.randn((vocab, hidden), dtype=torch.float32) * 0.2
    markov_table_w = torch.randn((vocab, rank), dtype=torch.float32) * 0.2
    markov_w2 = torch.randn((vocab, rank), dtype=torch.float32) * 0.2
    conf_w = torch.randn((hidden + rank,), dtype=torch.float32) * 0.1
    slope = torch.tensor([1.15], dtype=torch.float32)
    intercepts = torch.tensor([0.1, -0.2, 0.3, -0.4, 0.5], dtype=torch.float32)

    raw_hidden = torch.randn((num_reqs * (n_spec + 1), hidden), dtype=torch.float32)
    sample_indices = torch.tensor(
        [r * (n_spec + 1) + 1 + s for r in range(num_reqs) for s in range(n_spec)],
        dtype=torch.int64,
    )
    req_slots = torch.tensor([2, 0, 4], dtype=torch.int32)
    sample_idx_mapping = req_slots.repeat_interleave(n_spec)
    anchor_ids = torch.randint(0, vocab, (num_reqs * 2,), dtype=torch.int32)
    anchor_idx = torch.tensor([1, 3, 5], dtype=torch.int64)

    monkeypatch.setattr(
        tilelang_inputs,
        "gather_hidden_rows",
        lambda source, indices: source[indices],
    )
    monkeypatch.setattr(dspark_spec_mod, "_needs_logits_for_acceptance", lambda s: False)

    def make_case():
        draft_calls = []
        markov_calls = []

        def compute_draft_logits(h):
            draft_calls.append(h.shape[0])
            return h @ head_w.t()

        def markov_embed(ids):
            return markov_table_w[ids.long()]

        def markov_bias(embed):
            markov_calls.append(embed.shape[0])
            return embed @ markov_w2.t()

        def prob_and_cal(h, e, out, sl, ic, idx_m, feats, preds):
            logits = (torch.cat([h, e], dim=-1) * conf_w).sum(dim=-1)
            raw = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
            feat = torch.log(raw / (1.0 - raw)).clamp(-40.0, 40.0)
            steps_n = ic.numel()
            m_steps = torch.arange(h.shape[0]) % steps_n
            cal = torch.sigmoid(sl[0] * feat + ic[m_steps])
            out.copy_(cal)
            for m in range(h.shape[0]):
                slot = int(idx_m[m].item())
                if slot >= 0:
                    st = int(m_steps[m].item())
                    feats[slot, st] = feat[m]
                    preds[slot, st] = cal[m]
            return out

        def compute_and_calibrate_confidence(h, e, out, est, idx_m):
            return prob_and_cal(
                h, e, out, est.slope, est.intercepts, idx_m, est.features, est.predictions
            )

        est = SimpleNamespace(
            slope=slope.clone(),
            intercepts=intercepts.clone(),
            features=torch.full((6, n_spec), -99.0, dtype=torch.float32),
            predictions=torch.full((6, n_spec), -99.0, dtype=torch.float32),
        )
        model = SimpleNamespace(
            supports_local_draft_argmax=lambda: False,
            vocab_parallel_greedy=False,
            draft_id_to_target_id=torch.arange(vocab, dtype=torch.int64),
            map_draft_to_target=lambda x: x,
            compute_draft_logits=compute_draft_logits,
            markov_embed=markov_embed,
            markov_bias=markov_bias,
            compute_and_calibrate_confidence=compute_and_calibrate_confidence,
        )
        spec = SimpleNamespace(
            _draft_topk=None,
            num_speculative_steps=n_spec,
            sample_from_anchor=sample_from_anchor,
            model=model,
            sample_indices=sample_indices,
            sample_idx_mapping=sample_idx_mapping,
            sample_pos=torch.arange(num_reqs * n_spec, dtype=torch.int32),
            use_confidence_head=True,
            draft_logits=None,
            acceptance_estimator=est,
            draft_tokens=torch.zeros((num_reqs, n_spec), dtype=torch.int64),
            draft_token_confidence_probs=torch.full(
                (num_reqs, n_spec), 0.77, dtype=torch.float32
            ),
            input_buffers=SimpleNamespace(input_ids=anchor_ids),
            _anchor_idx=anchor_idx,
            _sample_logits=lambda logits, *args: logits.argmax(-1),
            _run_model=lambda *args, **kwargs: raw_hidden,
        )
        spec._vocab_parallel_greedy = MethodType(
            DSparkSpeculator._vocab_parallel_greedy, spec
        )
        spec._sample_sequential = MethodType(
            DSparkSpeculator._sample_sequential, spec
        )
        return spec, est, draft_calls, markov_calls

    full_spec, full_est, full_draft_calls, full_markov_calls = make_case()
    DSparkSpeculator._generate_draft(full_spec, num_reqs, num_reqs * n_spec, None, None, None)

    trunc_spec, trunc_est, trunc_draft_calls, trunc_markov_calls = make_case()
    DSparkSpeculator._generate_draft(
        trunc_spec,
        num_reqs,
        num_reqs * n_spec,
        None,
        None,
        None,
        num_speculative_tokens=active_spec,
    )

    assert full_draft_calls == [num_reqs * n_spec]
    assert full_markov_calls == [num_reqs] * n_spec
    assert trunc_draft_calls == [num_reqs * active_spec]
    assert trunc_markov_calls == [num_reqs] * active_spec

    assert torch.equal(
        trunc_spec.draft_tokens[:, :active_spec],
        full_spec.draft_tokens[:, :active_spec],
    )
    assert torch.equal(
        trunc_spec.draft_token_confidence_probs[:, :active_spec],
        full_spec.draft_token_confidence_probs[:, :active_spec],
    )
    assert torch.all(trunc_spec.draft_token_confidence_probs[:, active_spec:] == 0)

    live = req_slots.long()
    assert torch.equal(
        trunc_est.features[live, :active_spec],
        full_est.features[live, :active_spec],
    )
    assert torch.equal(
        trunc_est.predictions[live, :active_spec],
        full_est.predictions[live, :active_spec],
    )
    assert torch.all(trunc_est.features[:, active_spec:] == -99.0)
    assert torch.all(trunc_est.predictions[:, active_spec:] == -99.0)


def test_dflash_propose_uses_eager_for_partial_adaptive_spec_cap(monkeypatch):
    """Partial adaptive verification caps (0 < k < N) force eager query
    execution and pass num_speculative_tokens into _generate_draft."""
    from spark_ds41.sampling import tilelang_inputs
    from spark_ds41.spec_decode import dflash as dflash_mod
    from spark_ds41.spec_decode.dflash import DFlashSpeculator

    recorded = []

    def fake_dispatch(cg_manager, num_reqs, num_tokens, *, need_eager, **kwargs):
        recorded.append(("dispatch", need_eager))
        return SimpleNamespace(num_tokens=num_tokens, cg_mode=SimpleNamespace(name="NONE")), None

    monkeypatch.setattr(dflash_mod, "dispatch_cg_and_sync_dp", fake_dispatch)
    monkeypatch.setattr(
        tilelang_inputs, "padding_rows", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        dflash_mod, "build_slot_mappings_by_layer", lambda *args, **kwargs: {}
    )
    monkeypatch.setattr(
        dflash_mod, "prepare_dflash_inputs", lambda *args, **kwargs: None
    )

    spec = object.__new__(DFlashSpeculator)
    spec.__dict__.update(
        num_speculative_steps=5,
        num_query_per_req=5,
        max_num_tokens=64,
        max_num_reqs=4,
        max_model_len=128,
        dp_size=1,
        dp_rank=0,
        sample_from_anchor=True,
        parallel_drafting_token_id=0,
        draft_cp_rank=0,
        draft_cp_size=1,
        draft_cp_interleave=0,
        draft_kv_cache_group_id=0,
        draft_kv_cache_group_ids=[0],
        kv_cache_config=None,
        pcp_manager=None,
        model_state=None,
        _context_preparer=None,
        _layer_group_idx=None,
        _group_causal=False,
        _padding_live=None,
        query_cudagraph_manager=object(),
        draft_tokens=torch.zeros((4, 5), dtype=torch.int64),
        hidden_states=torch.zeros((32, 8)),
        context_positions=torch.zeros((32,), dtype=torch.int32),
        _context_slot_mappings=[torch.zeros((32,), dtype=torch.int64)],
        _is_padding=torch.zeros((32,), dtype=torch.bool),
        sample_indices=torch.zeros((32,), dtype=torch.int32),
        sample_pos=torch.zeros((32,), dtype=torch.int32),
        sample_idx_mapping=torch.zeros((32,), dtype=torch.int32),
        temperature=torch.zeros((4,)),
        seeds=torch.zeros((4,), dtype=torch.int64),
        input_buffers=SimpleNamespace(
            input_ids=torch.zeros((32,), dtype=torch.int32),
            positions=torch.zeros((32,), dtype=torch.int32),
            query_start_loc=torch.zeros((5,), dtype=torch.int32),
            seq_lens=torch.zeros((4,), dtype=torch.int32),
        ),
        block_tables=SimpleNamespace(
            slot_mappings=torch.zeros((1, 64), dtype=torch.int64),
            input_block_tables=[torch.zeros((4, 8), dtype=torch.int32)],
            block_sizes=[16],
        ),
        model=SimpleNamespace(
            precompute_and_store_context_kv=lambda *args, **kwargs: None,
            combine_hidden_states=lambda x: x,
        ),
        _prepare_eplb_forward=lambda n: None,
        _build_uniform_attn_metadata=lambda **kwargs: {},
        _generate_draft=lambda *args, **kwargs: recorded.append(
            ("gen", kwargs.get("num_speculative_tokens"))
        ),
    )

    input_batch = SimpleNamespace(
        num_reqs=2,
        num_tokens=2,
        num_scheduled_tokens=torch.ones((2,), dtype=torch.int32),
        positions=torch.zeros((2,), dtype=torch.int32),
        query_start_loc=torch.arange(3, dtype=torch.int32),
        idx_mapping=torch.arange(2, dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([16, 16]),
    )
    zeros_r = torch.zeros((2,), dtype=torch.int32)

    spec.propose(
        input_batch, {}, {}, torch.zeros((2, 8)), None, zeros_r, zeros_r, zeros_r, zeros_r,
        torch.zeros((2,)), torch.zeros((2,), dtype=torch.int64),
        num_speculative_tokens=2,
    )
    assert recorded == [("dispatch", True), ("gen", 2)]

    recorded.clear()
    spec.propose(
        input_batch, {}, {}, torch.zeros((2, 8)), None, zeros_r, zeros_r, zeros_r, zeros_r,
        torch.zeros((2,)), torch.zeros((2,), dtype=torch.int64),
        num_speculative_tokens=5,
    )
    assert recorded == [("dispatch", False), ("gen", 5)]


def test_dspark_dynamic_5_to_7_switching_policy_and_graph_dispatch(monkeypatch):
    """DSpark configured with 7 speculative steps defaults to q=5 across all batches,
    switches to q=7 only for small batches (num_reqs <= 4) after an all-5-accepted
    streak, drops back to q=5 on miss or high concurrency, and replays native FULL
    graphs for both q=5 and q=7 without eager fallback."""
    from types import MethodType

    import numpy as np

    from spark_ds41.sampling import tilelang_inputs
    from spark_ds41.spec_decode import dflash as dflash_mod
    from spark_ds41.spec_decode.dspark import DSparkSpeculator

    dispatched = []
    prepared = []

    def fake_dispatch(
        cg_manager, num_reqs, num_tokens, *, uniform_token_count, need_eager, **kwargs
    ):
        dispatched.append((num_reqs, num_tokens, uniform_token_count, need_eager))
        return (
            SimpleNamespace(
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                uniform_token_count=uniform_token_count,
                cg_mode=dflash_mod.CUDAGraphMode.FULL,
            ),
            None,
        )

    def fake_prepare(*args):
        # args[22]=num_query_per_req, args[23]=num_speculative_steps
        prepared.append((args[22], args[23]))

    monkeypatch.setattr(dflash_mod, "dispatch_cg_and_sync_dp", fake_dispatch)
    monkeypatch.setattr(dflash_mod, "prepare_dflash_inputs", fake_prepare)
    monkeypatch.setattr(
        tilelang_inputs, "padding_rows", lambda *args, **kwargs: None
    )

    spec = object.__new__(DSparkSpeculator)
    spec.__dict__.update(
        num_speculative_steps=7,
        num_query_per_req=7,
        max_num_tokens=128,
        max_num_reqs=8,
        max_model_len=128,
        dp_size=1,
        dp_rank=0,
        sample_from_anchor=True,
        parallel_drafting_token_id=0,
        draft_logits=None,
        acceptance_estimator=SimpleNamespace(),
        use_confidence_head=True,
        draft_cp_rank=0,
        draft_cp_size=1,
        draft_cp_interleave=0,
        draft_kv_cache_group_id=0,
        draft_kv_cache_group_ids=[0],
        kv_cache_config=None,
        pcp_manager=None,
        model_state=None,
        _context_preparer=None,
        _layer_group_idx=None,
        _group_causal=False,
        _padding_live=None,
        _full_cg_needs_attn_metadata_build=False,
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=8)
        ),
        draft_tokens=torch.zeros((8, 7), dtype=torch.int64),
        hidden_states=torch.zeros((128, 8)),
        context_positions=torch.zeros((128,), dtype=torch.int32),
        _context_slot_mappings=[torch.zeros((128,), dtype=torch.int64)],
        _is_padding=torch.zeros((128,), dtype=torch.bool),
        sample_indices=torch.zeros((56,), dtype=torch.int32),
        sample_pos=torch.zeros((56,), dtype=torch.int32),
        sample_idx_mapping=torch.zeros((56,), dtype=torch.int32),
        temperature=torch.zeros((8,)),
        seeds=torch.zeros((8,), dtype=torch.int64),
        input_buffers=SimpleNamespace(
            input_ids=torch.zeros((128,), dtype=torch.int32),
            positions=torch.zeros((128,), dtype=torch.int32),
            query_start_loc=torch.zeros((9,), dtype=torch.int32),
            seq_lens=torch.zeros((8,), dtype=torch.int32),
        ),
        block_tables=SimpleNamespace(
            slot_mappings=torch.zeros((1, 128), dtype=torch.int64),
            input_block_tables=[torch.zeros((8, 8), dtype=torch.int32)],
            block_sizes=[16],
        ),
        model=SimpleNamespace(
            precompute_and_store_context_kv=lambda *args, **kwargs: None,
            combine_hidden_states=lambda x: x,
        ),
        _prepare_eplb_forward=lambda n: None,
    )
    spec._init_dynamic_draft_depth_state(torch.device("cpu"))
    assert spec._cudagraph_decode_query_lens() == {5: 8, 7: 4}
    replayed = []
    spec.query_cudagraph_manager = SimpleNamespace(
        decode_max_reqs=spec._cudagraph_decode_query_lens(),
        run_fullgraph=lambda desc: replayed.append(
            (desc.num_reqs, desc.num_tokens, desc.uniform_token_count)
        ),
    )

    def run_step(slots, num_sampled_vals, *, prefilling=None):
        n = len(slots)
        slots_np = np.asarray(slots, dtype=np.intp)
        ib = SimpleNamespace(
            num_reqs=n,
            num_tokens=n,
            num_scheduled_tokens=torch.ones((n,), dtype=torch.int32),
            positions=torch.zeros((n,), dtype=torch.int32),
            query_start_loc=torch.arange(n + 1, dtype=torch.int32),
            idx_mapping=torch.tensor(slots, dtype=torch.int32),
            idx_mapping_np=slots_np,
            is_prefilling_np=(
                np.zeros(n, dtype=bool)
                if prefilling is None
                else np.asarray(prefilling, dtype=bool)
            ),
            seq_lens_cpu_upper_bound=torch.full((n,), 16, dtype=torch.int32),
        )
        ns = torch.tensor(num_sampled_vals, dtype=torch.int32)
        nr = torch.zeros((n,), dtype=torch.int32)
        spec._observe_dynamic_draft_streak(ib, ns)
        spec.propose(
            ib,
            {},
            {},
            torch.zeros((n, 8)),
            None,
            ns,
            nr,
            torch.zeros((8,), dtype=torch.int32),
            torch.zeros((8,), dtype=torch.int32),
            torch.zeros((8,)),
            torch.zeros((8,), dtype=torch.int64),
            num_speculative_tokens=7,
        )

    # 1. Partial acceptance (3 drafts accepted -> num_sampled=4): stays at q=5, FULL CG.
    run_step([0], [4])
    assert dispatched[-1] == (1, 5, 5, False)
    assert prepared[-1] == (5, 5)
    assert replayed[-1] == (1, 5, 5)
    assert spec.get_slot_draft_depths(np.array([0])).tolist() == [5]

    # 2a. Single isolated all-5 hit (streak=1 < 2): stays at q=5 (avoids prose flukes).
    run_step([0], [6])
    assert dispatched[-1] == (1, 5, 5, False)
    assert prepared[-1] == (5, 5)
    assert replayed[-1] == (1, 5, 5)
    assert spec.get_slot_draft_depths(np.array([0])).tolist() == [5]

    # 2b. Second consecutive all-5 hit (streak=2): widens to q=7, FULL CG.
    run_step([0], [6])
    assert dispatched[-1] == (1, 7, 7, False)
    assert prepared[-1] == (7, 7)
    assert replayed[-1] == (1, 7, 7)
    assert spec.get_slot_draft_depths(np.array([0])).tolist() == [7]

    # 3. High concurrency (num_reqs=5 > 4) with all slots streaking: forced to q=5!
    run_step([0, 1, 2, 3, 4], [6, 6, 6, 6, 6])
    assert dispatched[-1] == (5, 25, 5, False)
    assert prepared[-1] == (5, 5)
    assert replayed[-1] == (5, 25, 5)
    assert spec.get_slot_draft_depths(np.array([0, 1, 2, 3, 4])).tolist() == [5] * 5

    # 4. Small batch (num_reqs=4 <= 4) with streak active: widens to q=7!
    run_step([0, 1, 2, 3], [6, 2, 2, 2])
    assert dispatched[-1] == (4, 28, 7, False)
    assert prepared[-1] == (7, 7)
    assert replayed[-1] == (4, 28, 7)

    # 5. Miss on all slots drops back to q=5 and resets streak; slot reuse clears streak.
    run_step([0], [3])
    assert dispatched[-1] == (1, 5, 5, False)
    assert spec.get_slot_draft_depths(np.array([0])).tolist() == [5]
    assert spec._slot_accept_streak[0] == 0

    # Prefill-only batch stays at q=5 even if slot had prior streak flag.
    spec._slot_wide_draft[0] = True
    run_step([0], [6], prefilling=[True])
    assert dispatched[-1] == (1, 5, 5, False)

    # Slot reset clears streak.
    spec._slot_accept_streak[2] = 3
    spec._slot_wide_draft[2] = True
    spec.reset_state()
    assert not spec._slot_wide_draft.any()
    assert not spec._slot_accept_streak.any()
    assert (spec._slot_draft_depth == 5).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("with_margins", [False, True])
def test_tilelang_confidence_calibrate_active_steps_gpu(with_margins):
    """dspark_confidence_calibrate writes exact calibrated probabilities for
    active_steps=5 and active_steps=7 inside a steps=7 output buffer and leaves
    tail columns 5..6 untouched when active_steps=5."""
    pytest.importorskip("tilelang")
    from spark_ds41.tilelang.confidence import MARGIN_GAIN, dspark_confidence_calibrate

    torch.manual_seed(42)
    device = torch.device("cuda")
    num_reqs, max_steps, hidden, rank = 4, 7, 256, 64
    weight = torch.randn(hidden + rank, dtype=torch.float32, device=device) * 0.05
    slope = torch.tensor([0.85], dtype=torch.float32, device=device)
    intercepts = torch.linspace(-0.2, -1.4, max_steps, dtype=torch.float32, device=device)
    req_slots = torch.tensor([2, 0, 3, 1], dtype=torch.int32, device=device)

    for active_steps in (5, 7):
        h = torch.randn(num_reqs * active_steps, hidden, dtype=torch.bfloat16, device=device)
        m = torch.randn(num_reqs * active_steps, rank, dtype=torch.bfloat16, device=device)
        idx_map = req_slots.repeat_interleave(active_steps)
        margins = (
            torch.rand(num_reqs * active_steps, dtype=torch.float32, device=device) * 4.0
            if with_margins
            else None
        )
        prob_out = torch.full((num_reqs * max_steps,), -9.0, dtype=torch.float32, device=device)
        feat_out = torch.full((num_reqs, max_steps), -9.0, dtype=torch.float32, device=device)
        pred_out = torch.full((num_reqs, max_steps), -9.0, dtype=torch.float32, device=device)

        dspark_confidence_calibrate(
            h,
            m,
            weight,
            prob_out,
            slope,
            intercepts,
            idx_map,
            feat_out,
            pred_out,
            margins,
            active_steps=active_steps,
        )
        torch.cuda.synchronize()

        raw_dot = (
            h.float() @ weight[:hidden] + m.float() @ weight[hidden:]
        ).view(num_reqs, active_steps)
        raw_prob = torch.sigmoid(raw_dot).clamp(1e-6, 1.0 - 1e-6)
        head_feat = torch.log(raw_prob / (1.0 - raw_prob)).clamp(-40.0, 40.0)
        if with_margins:
            assert margins is not None
            ref_feat = (
                head_feat + MARGIN_GAIN * torch.log1p(margins.view(num_reqs, active_steps))
            ).clamp(-40.0, 40.0)
        else:
            ref_feat = head_feat
        ref_prob = torch.sigmoid(slope * ref_feat + intercepts[:active_steps])

        prob_2d = prob_out.view(num_reqs, max_steps)
        torch.testing.assert_close(prob_2d[:, :active_steps], ref_prob, atol=2e-3, rtol=2e-3)
        for r in range(num_reqs):
            s = int(req_slots[r].item())
            torch.testing.assert_close(feat_out[s, :active_steps], ref_feat[r], atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(pred_out[s, :active_steps], ref_prob[r], atol=2e-3, rtol=2e-3)
        if active_steps < max_steps:
            assert torch.all(prob_2d[:, active_steps:] == -9.0)
            assert torch.all(pred_out[:, active_steps:] == -9.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_dspark_cudagraph_capture_and_replay_5_and_7_gpu(monkeypatch):
    """Capture and replay real CUDA graphs for DSparkSpeculator._generate_draft at
    both active_steps=5 and active_steps=7, verifying 0-ULP parity vs eager,
    sentinel tail padding (-1 / 0.0) on q=5, and alternating q=5 -> q=7 -> q=5."""
    pytest.importorskip("tilelang")
    from spark_ds41.model.dspark import DSparkDeepseekV4ForCausalLM
    from spark_ds41.spec_decode import dspark as dspark_mod
    from spark_ds41.spec_decode.dspark import DSparkSpeculator
    from spark_ds41.tilelang.confidence import TileLangConfidenceHead
    from vllm.config.compilation import CUDAGraphMode

    torch.manual_seed(7)
    device = torch.device("cuda")
    max_reqs, n_spec, hidden, rank, vocab = 4, 7, 128, 64, 256

    monkeypatch.setattr(dspark_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        dspark_mod, "tensor_model_parallel_all_gather", lambda x, dim=-1: x
    )

    lm_head_w = torch.randn(vocab, hidden, dtype=torch.bfloat16, device=device) * 0.1
    markov_embed_w = torch.randn(vocab, rank, dtype=torch.bfloat16, device=device) * 0.1
    markov_bias_w = torch.randn(vocab, rank, dtype=torch.bfloat16, device=device) * 0.1
    conf_head = object.__new__(TileLangConfidenceHead)
    conf_head.hidden_size = hidden
    conf_head.markov_rank = rank
    conf_head.proj = SimpleNamespace(
        weight=torch.randn(1, hidden + rank, dtype=torch.float32, device=device) * 0.05
    )

    class _FakeModel:
        draft_id_to_target_id = None
        draft_vocab_shard = (0, vocab)
        vocab_parallel_greedy = True
        fuses_screened_markov_greedy = False
        confidence_takes_margin = True

        def __init__(self):
            self.model = SimpleNamespace(
                markov_head=SimpleNamespace(
                    embed=SimpleNamespace(weight=markov_embed_w)
                ),
                confidence_head=conf_head,
            )

        def supports_local_draft_argmax(self):
            return False

        def markov_embed_table(self):
            return markov_embed_w

        def compute_draft_logits_local(self, sample_hidden):
            return torch.matmul(sample_hidden, lm_head_w.t())

        def markov_greedy_pairs_local(self, markov_embed, base_logits, pairs, top2=False):
            logits = base_logits.float() + torch.matmul(
                markov_embed, markov_bias_w.t()
            ).float()
            top2_vals, top2_idx = logits.topk(2, dim=-1)
            pairs[:, 0] = top2_vals[:, 0]
            pairs[:, 1] = top2_idx[:, 0].to(torch.int32).view(torch.float32)
            pairs[:, 2] = top2_vals[:, 1]
            pairs[:, 3] = top2_idx[:, 1].to(torch.int32).view(torch.float32)

        def compute_and_calibrate_confidence(
            self,
            h,
            m,
            out,
            estimator,
            idx_mapping,
            *,
            margins=None,
            active_steps=None,
        ):
            return DSparkDeepseekV4ForCausalLM.compute_and_calibrate_confidence(
                self,
                h,
                m,
                out,
                estimator,
                idx_mapping,
                margins=margins,
                active_steps=active_steps,
            )

    spec = object.__new__(DSparkSpeculator)
    backbone_buf = torch.zeros(max_reqs * n_spec, hidden, dtype=torch.bfloat16, device=device)
    input_ids_buf = torch.zeros(max_reqs * n_spec, dtype=torch.int32, device=device)
    sample_idx_map_buf = torch.zeros(max_reqs * n_spec, dtype=torch.int32, device=device)
    sample_pos_buf = torch.zeros(max_reqs * n_spec, dtype=torch.int32, device=device)
    sample_indices_buf = torch.arange(max_reqs * n_spec, dtype=torch.int32, device=device)

    estimator = SimpleNamespace(
        slope=torch.tensor([0.9], dtype=torch.float32, device=device),
        intercepts=torch.linspace(-0.1, -1.0, n_spec, dtype=torch.float32, device=device),
        features=torch.zeros(max_reqs, n_spec, dtype=torch.float32, device=device),
        predictions=torch.zeros(max_reqs, n_spec, dtype=torch.float32, device=device),
    )

    spec.__dict__.update(
        num_speculative_steps=n_spec,
        num_query_per_req=n_spec,
        max_num_reqs=max_reqs,
        sample_from_anchor=True,
        _draft_topk=None,
        model=_FakeModel(),
        sample_indices=sample_indices_buf,
        sample_idx_mapping=sample_idx_map_buf,
        sample_pos=sample_pos_buf,
        use_confidence_head=True,
        _confidence_margin=True,
        _enable_top2_branch=True,
        _markov_conf_weight=torch.zeros(rank, dtype=torch.float32, device=device),
        _top2_branch_margin=0.0,
        _top2_branch_weight=1.0,
        input_buffers=SimpleNamespace(input_ids=input_ids_buf),
        _anchor_idx=torch.arange(max_reqs, dtype=torch.int64, device=device) * n_spec,
        _anchor_idx_by_q={
            5: torch.arange(max_reqs, dtype=torch.int64, device=device) * 5,
            7: torch.arange(max_reqs, dtype=torch.int64, device=device) * 7,
        },
        draft_tokens=torch.full((max_reqs, n_spec), -1, dtype=torch.int64, device=device),
        draft_runner_up_tokens=torch.full(
            (max_reqs, n_spec), -1, dtype=torch.int64, device=device
        ),
        draft_top2_margins=torch.zeros(max_reqs, n_spec, dtype=torch.float32, device=device),
        _draft_top2_margins_flat=torch.zeros(
            max_reqs * n_spec, dtype=torch.float32, device=device
        ),
        draft_logits=None,
        draft_token_confidence_probs=torch.zeros(
            max_reqs, n_spec, dtype=torch.float32, device=device
        ),
        acceptance_estimator=estimator,
        _greedy_shard_pairs=torch.empty(max_reqs, 4, dtype=torch.float32, device=device),
        _markov_step_embed=torch.empty(max_reqs, rank, dtype=torch.bfloat16, device=device),
        _markov_confidence_embeds=torch.empty(
            max_reqs, n_spec, rank, dtype=torch.bfloat16, device=device
        ),
        _markov_confidence_embeds_flat=torch.empty(
            max_reqs * n_spec, rank, dtype=torch.bfloat16, device=device
        ),
        _run_model=lambda n_tok, *args, **kwargs: backbone_buf[:n_tok],
    )

    # Capture real CUDA graphs for (num_reqs, active_steps) in {(1,5),(2,5),(4,5),(1,7),(2,7)}.
    graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
    configs = [(1, 5), (2, 5), (4, 5), (1, 7), (2, 7)]
    for nr, q in configs:
        sample_idx_map_buf[: nr * q].copy_(
            torch.arange(nr, dtype=torch.int32, device=device).repeat_interleave(q)
        )
        spec._generate_draft(
            nr, nr * q, None, None, None, CUDAGraphMode.NONE, num_speculative_tokens=q
        )
    torch.cuda.synchronize()

    for nr, q in configs:
        sample_idx_map_buf[: nr * q].copy_(
            torch.arange(nr, dtype=torch.int32, device=device).repeat_interleave(q)
        )
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            spec._generate_draft(
                nr,
                nr * q,
                None,
                None,
                None,
                CUDAGraphMode.FULL,
                num_speculative_tokens=q,
            )
        graphs[(nr, q)] = g
    torch.cuda.synchronize()

    # Replay alternating q=5 -> q=7 -> q=5 with fresh randomized inputs and verify 0-ULP vs eager.
    sequence = [(1, 5), (1, 7), (2, 5), (2, 7), (4, 5), (1, 5)]
    for step_idx, (nr, q) in enumerate(sequence):
        torch.manual_seed(100 + step_idx)
        backbone_buf[: nr * q].copy_(
            torch.randn(nr * q, hidden, dtype=torch.bfloat16, device=device)
        )
        input_ids_buf[: nr * q].copy_(
            torch.randint(0, vocab, (nr * q,), dtype=torch.int32, device=device)
        )
        slots = torch.randperm(max_reqs, dtype=torch.int32, device=device)[:nr]
        sample_idx_map_buf[: nr * q].copy_(slots.repeat_interleave(q))

        spec.draft_tokens.fill_(999)
        spec.draft_token_confidence_probs.fill_(0.99)
        graphs[(nr, q)].replay()
        torch.cuda.synchronize()
        cg_tokens = spec.draft_tokens[:nr].clone()
        cg_probs = spec.draft_token_confidence_probs[:nr].clone()

        spec.draft_tokens.fill_(999)
        spec.draft_token_confidence_probs.fill_(0.99)
        spec._generate_draft(
            nr, nr * q, None, None, None, CUDAGraphMode.NONE, num_speculative_tokens=q
        )
        torch.cuda.synchronize()
        eager_tokens = spec.draft_tokens[:nr].clone()
        eager_probs = spec.draft_token_confidence_probs[:nr].clone()

        assert torch.equal(cg_tokens, eager_tokens), f"step {step_idx} ({nr},{q}) token mismatch"
        assert torch.equal(cg_probs, eager_probs), f"step {step_idx} ({nr},{q}) prob mismatch"
        assert torch.all(cg_tokens[:, :q] >= 0)
        assert torch.all(cg_tokens[:, :q] < vocab)
        assert torch.all((cg_probs[:, :q] >= 0.0) & (cg_probs[:, :q] <= 1.0))
        if q < n_spec:
            assert torch.all(cg_tokens[:, q:] == -1)
            assert torch.all(cg_probs[:, q:] == 0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_dspark_dynamic_streak_async_d2h_ring_cuda():
    """The three-slot D2H ring survives reuse of the sampler's output."""
    import numpy as np
    from spark_ds41.spec_decode.dspark import DSparkSpeculator

    device = torch.device("cuda")
    spec = object.__new__(DSparkSpeculator)
    spec.num_speculative_steps = 7
    spec.max_num_reqs = 8
    spec.sample_from_anchor = True
    spec.draft_logits = None
    spec.acceptance_estimator = SimpleNamespace()
    spec.use_confidence_head = True
    spec._init_dynamic_draft_depth_state(device)

    # 3-slot pipelined async ring (matches async_scheduling depth 2):
    # observation from step t drains on step t+2 with zero in-flight GPU stall,
    # and widening triggers once streak reaches 2 consecutive hits (>= 6).
    expected = [
        ([0], [6], 5),  # step 0: queues hit #1 (slot 0) -> stays 5
        ([0], [6], 5),  # step 1: queues hit #2 (slot 1) -> stays 5
        ([0], [8], 5),  # step 2: drains step 0 (streak=1) -> stays 5; queues 8
        ([0], [8], 7),  # step 3: drains step 1 (streak=2) -> widens to 7; queues 8
        ([0], [5], 7),  # step 4: drains step 2 (8, streak=3) -> stays 7; queues miss 5
        ([0], [4], 7),  # step 5: drains step 3 (8, streak=4) -> stays 7; queues 4
        ([0], [4], 5),  # step 6: drains step 4 (5, streak=0) -> drops back to 5; queues 4
        ([0, 1], [6, 2], 5),  # step 7: drains step 5 (4) -> stays 5; queues slot 0 hit #1
        ([0, 1], [6, 2], 5),  # step 8: drains step 6 (4) -> stays 5; queues slot 0 hit #2
        ([0, 1], [2, 2], 5),  # step 9: drains step 7 (streak=1) -> stays 5
        ([0, 1], [2, 2], 7),  # step 10: drains step 8 (streak=2) -> n=2<=4 widens to 7
        ([0, 1, 2, 3, 4], [6, 6, 6, 6, 6], 5),  # step 11: n=5 > 4 -> forced to 5
    ]
    for slots, sampled_vals, want_depth in expected:
        ib = SimpleNamespace(
            num_reqs=len(slots),
            idx_mapping_np=np.asarray(slots, dtype=np.intp),
            is_prefilling_np=np.zeros(len(slots), dtype=bool),
        )
        ns = torch.tensor(sampled_vals, dtype=torch.int32, device=device)
        spec._observe_dynamic_draft_streak(ib, ns)
        ns.zero_()
        got = spec._resolve_propose_spec_steps(ib, 7, dummy_run=False)
        assert got == want_depth, f"slots={slots} sampled={sampled_vals}: got {got}, want {want_depth}"

    # Verify per-slot reset blocks stale queued hits after slot reuse.
    spec.reset_state()
    for _ in range(2):
        ib = SimpleNamespace(
            num_reqs=1,
            idx_mapping_np=np.asarray([0], dtype=np.intp),
            is_prefilling_np=np.zeros(1, dtype=bool),
        )
        spec._observe_dynamic_draft_streak(ib, torch.tensor([6], dtype=torch.int32, device=device))
    # Request finishes and a new request reuses slot 0 while hits are in the 3-slot ring.
    spec._slot_accept_streak[0] = 0
    spec._slot_wide_draft[0] = False
    for ring_slot, pending_n in enumerate(spec._accept_pending_n):
        if pending_n > 0:
            spec._accept_slot_resets[ring_slot].append(0)
    for _ in range(2):
        ib = SimpleNamespace(
            num_reqs=1,
            idx_mapping_np=np.asarray([0], dtype=np.intp),
            is_prefilling_np=np.zeros(1, dtype=bool),
        )
        spec._observe_dynamic_draft_streak(ib, torch.tensor([2], dtype=torch.int32, device=device))
        assert spec._resolve_propose_spec_steps(ib, 7, dummy_run=False) == 5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_tilelang_copy_apply_block7_respects_5_draft_sentinel_gpu():
    """When block=7 and a dynamic 5-draft step leaves dspark_drafts[:, 5:7] = -1,
    tilelang_copy.copy_apply caps short-suffix splicing to the 5 valid drafts
    and never emits -1 inside the spliced continuation."""
    pytest.importorskip("tilelang")
    from spark_ds41.sampling import tilelang_copy as tlc

    device = torch.device("cuda")
    block, lookahead = 7, 16
    # History at source=10 agrees on first 2 drafts [11, 12], then continues [501..505].
    history = torch.zeros((2, 64), dtype=torch.int32, device=device)
    history[0, 10:17] = torch.tensor([11, 12, 501, 502, 503, 504, 505], dtype=torch.int32)
    idx_mapping = torch.tensor([0], dtype=torch.int64, device=device)
    # chosen: [source=10, offered=-7 (short-suffix splice up to 7), after=7]
    chosen = torch.tensor([[10, -7, 7]], dtype=torch.int32, device=device)
    estimates = torch.tensor([0.9], dtype=torch.float32, device=device)
    int_state = torch.zeros((2, tlc.STATE_COLUMNS), dtype=torch.int32, device=device)
    # Dynamic 5-draft step inside a block=7 buffer: cols 5..6 are -1 / 0.0; col 2 has low conf.
    dspark_drafts = torch.tensor(
        [[11, 12, 13, 14, 15, -1, -1]], dtype=torch.int64, device=device
    )
    dspark_conf = torch.tensor(
        [[0.8, 0.7, 0.1, 0.5, 0.4, 0.0, 0.0]], dtype=torch.float32, device=device
    )
    out_drafts = torch.full((1, lookahead), -99, dtype=torch.int64, device=device)
    out_conf = torch.full((1, lookahead), -9.0, dtype=torch.float32, device=device)
    out_planned = torch.full((1, lookahead), -9.0, dtype=torch.float32, device=device)

    tlc.copy_apply(
        idx_mapping,
        history,
        chosen,
        estimates,
        int_state,
        dspark_drafts,
        dspark_conf,
        out_drafts,
        out_conf,
        out_planned,
    )
    torch.cuda.synchronize()

    # Splice capped at dspark_valid=5: [11, 12, 501, 502, 503], cols 5..15 are -1 / 0.0.
    assert out_drafts[0, :5].tolist() == [11, 12, 501, 502, 503]
    assert torch.all(out_drafts[0, 5:] == -1)
    assert torch.all(out_conf[0, 5:] == 0.0)


def test_dynamic_depth_uses_leader_counts_without_mutating_sampler(monkeypatch):
    import numpy as np
    from spark_ds41.spec_decode import dspark

    spec = object.__new__(dspark.DSparkSpeculator)
    spec.num_speculative_steps = 7
    spec.max_num_reqs = 3
    spec.draft_logits = None
    spec.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=2)
    )
    spec._init_dynamic_draft_depth_state(torch.device("cpu"))
    batch = SimpleNamespace(num_reqs=1, idx_mapping_np=np.array([2]))
    local = torch.tensor([1], dtype=torch.int32)
    counts = iter([6, 6, 1])

    def broadcast(snapshot, src):
        assert src == 0 and snapshot.shape == (4,)
        assert snapshot[0].item() == 1
        snapshot[0] = next(counts)

    group = SimpleNamespace(broadcast=broadcast)
    monkeypatch.setattr(dspark, "get_tp_group", lambda: group)
    for expected in [5, 7, 5]:
        spec._observe_dynamic_draft_streak(batch, local)
        assert spec._resolve_propose_spec_steps(batch, 7) == expected
        assert local.item() == 1

    # Fixed-depth deployments never submit an acceptance collective.
    spec.num_speculative_steps = 5
    spec._observe_dynamic_draft_streak(batch, local)
    assert spec._resolve_propose_spec_steps(batch, 5) == 5


def test_dspark_dynamic_5_to_7_fillin_switching_and_graph_dispatch(monkeypatch):
    """DSpark with sample_from_anchor=False (1+N fill-in layout, e.g. 1214) and
    num_speculative_steps=7 enables dynamic 5 <-> 7 switching (q=6 <-> q=8),
    dispatches native FULL CUDA graphs for both q=6 and q=8, passes matching
    (query_per_req, spec_steps, sample_from_anchor=False) to prepare_dflash_inputs,
    maps capture query lengths 6->5 and 8->7, and reports slot draft depths 5/7."""
    import numpy as np

    from spark_ds41.sampling import tilelang_inputs
    from spark_ds41.spec_decode import dflash as dflash_mod
    from spark_ds41.spec_decode.dspark import DSparkSpeculator

    dispatched = []
    prepared = []

    def fake_dispatch(
        cg_manager, num_reqs, num_tokens, *, uniform_token_count, need_eager, **kwargs
    ):
        dispatched.append((num_reqs, num_tokens, uniform_token_count, need_eager))
        return (
            SimpleNamespace(
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                uniform_token_count=uniform_token_count,
                cg_mode=dflash_mod.CUDAGraphMode.FULL,
            ),
            None,
        )

    def fake_prepare(*args):
        # args[22]=num_query_per_req, args[23]=num_speculative_steps, args[27]=sample_from_anchor
        prepared.append((args[22], args[23], args[27]))

    monkeypatch.setattr(dflash_mod, "dispatch_cg_and_sync_dp", fake_dispatch)
    monkeypatch.setattr(dflash_mod, "prepare_dflash_inputs", fake_prepare)
    monkeypatch.setattr(
        tilelang_inputs, "padding_rows", lambda *args, **kwargs: None
    )

    spec = object.__new__(DSparkSpeculator)
    spec.__dict__.update(
        num_speculative_steps=7,
        num_query_per_req=8,
        max_num_tokens=128,
        max_num_reqs=8,
        max_model_len=128,
        dp_size=1,
        dp_rank=0,
        sample_from_anchor=False,
        parallel_drafting_token_id=0,
        draft_logits=None,
        acceptance_estimator=SimpleNamespace(),
        use_confidence_head=True,
        draft_cp_rank=0,
        draft_cp_size=1,
        draft_cp_interleave=0,
        draft_kv_cache_group_id=0,
        draft_kv_cache_group_ids=[0],
        kv_cache_config=None,
        pcp_manager=None,
        model_state=None,
        _context_preparer=None,
        _layer_group_idx=None,
        _group_causal=False,
        _padding_live=None,
        _full_cg_needs_attn_metadata_build=False,
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=8)
        ),
        draft_tokens=torch.zeros((8, 7), dtype=torch.int64),
        hidden_states=torch.zeros((128, 8)),
        context_positions=torch.zeros((128,), dtype=torch.int32),
        _context_slot_mappings=[torch.zeros((128,), dtype=torch.int64)],
        _is_padding=torch.zeros((128,), dtype=torch.bool),
        sample_indices=torch.zeros((56,), dtype=torch.int64),
        sample_pos=torch.zeros((56,), dtype=torch.int64),
        sample_idx_mapping=torch.zeros((56,), dtype=torch.int32),
        temperature=torch.zeros((8,)),
        seeds=torch.zeros((8,), dtype=torch.int64),
        input_buffers=SimpleNamespace(
            input_ids=torch.zeros((128,), dtype=torch.int32),
            positions=torch.zeros((128,), dtype=torch.int32),
            query_start_loc=torch.zeros((9,), dtype=torch.int32),
            seq_lens=torch.zeros((8,), dtype=torch.int32),
        ),
        block_tables=SimpleNamespace(
            slot_mappings=torch.zeros((1, 128), dtype=torch.int64),
            input_block_tables=[torch.zeros((8, 8), dtype=torch.int32)],
            block_sizes=[16],
        ),
        model=SimpleNamespace(
            precompute_and_store_context_kv=lambda *args, **kwargs: None,
            combine_hidden_states=lambda x: x,
        ),
        _prepare_eplb_forward=lambda n: None,
    )
    spec._init_dynamic_draft_depth_state(torch.device("cpu"))
    assert spec._supports_dynamic_draft_depth() is True
    assert spec._cudagraph_decode_query_lens() == {6: 8, 8: 4}
    assert spec._query_len_to_spec_steps(6) == 5
    assert spec._query_len_to_spec_steps(8) == 7

    replayed = []
    spec.query_cudagraph_manager = SimpleNamespace(
        decode_max_reqs=spec._cudagraph_decode_query_lens(),
        run_fullgraph=lambda desc: replayed.append(
            (desc.num_reqs, desc.num_tokens, desc.uniform_token_count)
        ),
    )

    def run_step(slots, num_sampled_vals, *, prefilling=None):
        n = len(slots)
        slots_np = np.asarray(slots, dtype=np.intp)
        ib = SimpleNamespace(
            num_reqs=n,
            num_tokens=n,
            num_scheduled_tokens=torch.ones((n,), dtype=torch.int32),
            positions=torch.zeros((n,), dtype=torch.int32),
            query_start_loc=torch.arange(n + 1, dtype=torch.int32),
            idx_mapping=torch.tensor(slots, dtype=torch.int32),
            idx_mapping_np=slots_np,
            is_prefilling_np=(
                np.zeros(n, dtype=bool)
                if prefilling is None
                else np.asarray(prefilling, dtype=bool)
            ),
            seq_lens_cpu_upper_bound=torch.full((n,), 16, dtype=torch.int32),
        )
        ns = torch.tensor(num_sampled_vals, dtype=torch.int32)
        nr = torch.zeros((n,), dtype=torch.int32)
        spec._observe_dynamic_draft_streak(ib, ns)
        spec.propose(
            ib,
            {},
            {},
            torch.zeros((n, 8)),
            None,
            ns,
            nr,
            torch.zeros((8,), dtype=torch.int32),
            torch.zeros((8,), dtype=torch.int32),
            torch.zeros((8,)),
            torch.zeros((8,), dtype=torch.int64),
            num_speculative_tokens=7,
        )

    # 1. Partial acceptance (3 drafts accepted -> num_sampled=4): base q=6 (1+5), FULL CG.
    run_step([0], [4])
    assert dispatched[-1] == (1, 6, 6, False)
    assert prepared[-1] == (6, 5, False)
    assert replayed[-1] == (1, 6, 6)
    assert spec.get_slot_draft_depths(np.array([0])).tolist() == [5]

    # 2a. Single all-5 hit (streak=1): stays at base q=6 (1+5).
    run_step([0], [6])
    assert dispatched[-1] == (1, 6, 6, False)
    assert prepared[-1] == (6, 5, False)
    assert replayed[-1] == (1, 6, 6)
    assert spec.get_slot_draft_depths(np.array([0])).tolist() == [5]

    # 2b. Second consecutive all-5 hit (streak=2): widens to q=8 (1+7), FULL CG.
    run_step([0], [6])
    assert dispatched[-1] == (1, 8, 8, False)
    assert prepared[-1] == (8, 7, False)
    assert replayed[-1] == (1, 8, 8)
    assert spec.get_slot_draft_depths(np.array([0])).tolist() == [7]

    # 3. High concurrency (num_reqs=5 > 4) with all slots streaking: forced to q=6 (1+5).
    run_step([0, 1, 2, 3, 4], [6, 6, 6, 6, 6])
    assert dispatched[-1] == (5, 30, 6, False)
    assert prepared[-1] == (6, 5, False)
    assert replayed[-1] == (5, 30, 6)
    assert spec.get_slot_draft_depths(np.array([0, 1, 2, 3, 4])).tolist() == [5] * 5

    # 4. Small batch (num_reqs=4 <= 4) with streak active: widens to q=8 (1+7).
    run_step([0, 1, 2, 3], [6, 2, 2, 2])
    assert dispatched[-1] == (4, 32, 8, False)
    assert prepared[-1] == (8, 7, False)
    assert replayed[-1] == (4, 32, 8)
    assert spec.get_slot_draft_depths(np.array([0, 1, 2, 3])).tolist() == [7] * 4

    # 5. Miss drops back to q=6 (1+5); prefill stays at q=6.
    run_step([0], [3])
    assert dispatched[-1] == (1, 6, 6, False)
    assert prepared[-1] == (6, 5, False)
    assert spec.get_slot_draft_depths(np.array([0])).tolist() == [5]

    spec._slot_wide_draft[0] = True
    run_step([0], [6], prefilling=[True])
    assert dispatched[-1] == (1, 6, 6, False)
    assert prepared[-1] == (6, 5, False)

    # 6. Slot reset clears streak and restores base depth 5.
    spec._slot_wide_draft[2] = True
    spec._slot_draft_depth[2] = 7
    spec.reset_state()
    assert not spec._slot_wide_draft.any()
    assert (spec._slot_draft_depth == 5).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_dspark_cudagraph_capture_and_replay_5_and_7_fillin_gpu(monkeypatch):
    """Capture and replay real CUDA graphs for DSparkSpeculator._generate_draft with
    sample_from_anchor=False (1+N fill-in layout) at both q=6 (active_steps=5) and
    q=8 (active_steps=7), verifying embed_query_block(query_per_req), gather_hidden_rows
    on int64 sample_indices, padded request rows, 0-ULP parity vs eager, and sentinel
    tail padding (-1 / 0.0) on q=6."""
    pytest.importorskip("tilelang")
    from spark_ds41.model.dspark import DSparkDeepseekV4ForCausalLM
    from spark_ds41.spec_decode import dspark as dspark_mod
    from spark_ds41.spec_decode.dspark import DSparkSpeculator
    from spark_ds41.tilelang.confidence import TileLangConfidenceHead
    from vllm.config.compilation import CUDAGraphMode

    torch.manual_seed(11)
    device = torch.device("cuda")
    max_reqs, n_spec, hidden, rank, vocab = 4, 7, 128, 64, 256
    wide_q = 1 + n_spec  # 8
    base_q = 1 + 5  # 6

    monkeypatch.setattr(dspark_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        dspark_mod, "tensor_model_parallel_all_gather", lambda x, dim=-1: x
    )

    lm_head_w = torch.randn(vocab, hidden, dtype=torch.bfloat16, device=device) * 0.1
    markov_embed_w = torch.randn(vocab, rank, dtype=torch.bfloat16, device=device) * 0.1
    markov_bias_w = torch.randn(vocab, rank, dtype=torch.bfloat16, device=device) * 0.1
    conf_head = object.__new__(TileLangConfidenceHead)
    conf_head.hidden_size = hidden
    conf_head.markov_rank = rank
    conf_head.proj = SimpleNamespace(
        weight=torch.randn(1, hidden + rank, dtype=torch.float32, device=device) * 0.05
    )

    seen_query_per_req: list[int] = []

    class _FakeModel:
        draft_id_to_target_id = None
        draft_vocab_shard = (0, vocab)
        vocab_parallel_greedy = True
        fuses_screened_markov_greedy = False
        confidence_takes_margin = True

        def __init__(self):
            self.model = SimpleNamespace(
                markov_head=SimpleNamespace(
                    embed=SimpleNamespace(weight=markov_embed_w)
                ),
                confidence_head=conf_head,
            )

        def supports_local_draft_argmax(self):
            return False

        def markov_embed_table(self):
            return markov_embed_w

        def compute_draft_logits_local(self, sample_hidden):
            return torch.matmul(sample_hidden, lm_head_w.t())

        def markov_greedy_pairs_local(self, markov_embed, base_logits, pairs, top2=False):
            logits = base_logits.float() + torch.matmul(
                markov_embed, markov_bias_w.t()
            ).float()
            top2_vals, top2_idx = logits.topk(2, dim=-1)
            pairs[:, 0] = top2_vals[:, 0]
            pairs[:, 1] = top2_idx[:, 0].to(torch.int32).view(torch.float32)
            pairs[:, 2] = top2_vals[:, 1]
            pairs[:, 3] = top2_idx[:, 1].to(torch.int32).view(torch.float32)

        def compute_and_calibrate_confidence(
            self,
            h,
            m,
            out,
            estimator,
            idx_mapping,
            *,
            margins=None,
            active_steps=None,
        ):
            return DSparkDeepseekV4ForCausalLM.compute_and_calibrate_confidence(
                self,
                h,
                m,
                out,
                estimator,
                idx_mapping,
                margins=margins,
                active_steps=active_steps,
            )

    spec = object.__new__(DSparkSpeculator)
    backbone_buf = torch.zeros(max_reqs * wide_q, hidden, dtype=torch.bfloat16, device=device)
    input_ids_buf = torch.zeros(max_reqs * wide_q, dtype=torch.int32, device=device)
    sample_idx_map_buf = torch.full((max_reqs * n_spec,), -1, dtype=torch.int32, device=device)
    sample_pos_buf = torch.zeros(max_reqs * n_spec, dtype=torch.int64, device=device)
    sample_indices_buf = torch.zeros(max_reqs * n_spec, dtype=torch.int64, device=device)

    estimator = SimpleNamespace(
        slope=torch.tensor([0.9], dtype=torch.float32, device=device),
        intercepts=torch.linspace(-0.1, -1.0, n_spec, dtype=torch.float32, device=device),
        features=torch.zeros(max_reqs, n_spec, dtype=torch.float32, device=device),
        predictions=torch.zeros(max_reqs, n_spec, dtype=torch.float32, device=device),
    )

    def fake_run_model(n_tok, *args, num_query_per_req=None, **kwargs):
        qpr = spec.num_query_per_req if num_query_per_req is None else int(num_query_per_req)
        assert n_tok % qpr == 0
        seen_query_per_req.append(qpr)
        return backbone_buf[:n_tok]

    spec.__dict__.update(
        num_speculative_steps=n_spec,
        num_query_per_req=wide_q,
        max_num_reqs=max_reqs,
        sample_from_anchor=False,
        _draft_topk=None,
        model=_FakeModel(),
        sample_indices=sample_indices_buf,
        sample_idx_mapping=sample_idx_map_buf,
        sample_pos=sample_pos_buf,
        use_confidence_head=True,
        _confidence_margin=True,
        _enable_top2_branch=True,
        _markov_conf_weight=torch.zeros(rank, dtype=torch.float32, device=device),
        _top2_branch_margin=0.0,
        _top2_branch_weight=1.0,
        input_buffers=SimpleNamespace(input_ids=input_ids_buf),
        _anchor_idx=torch.arange(max_reqs, dtype=torch.int64, device=device) * wide_q,
        _anchor_idx_by_q={
            base_q: torch.arange(max_reqs, dtype=torch.int64, device=device) * base_q,
            wide_q: torch.arange(max_reqs, dtype=torch.int64, device=device) * wide_q,
        },
        draft_tokens=torch.full((max_reqs, n_spec), -1, dtype=torch.int64, device=device),
        draft_runner_up_tokens=torch.full(
            (max_reqs, n_spec), -1, dtype=torch.int64, device=device
        ),
        draft_top2_margins=torch.zeros(max_reqs, n_spec, dtype=torch.float32, device=device),
        _draft_top2_margins_flat=torch.zeros(
            max_reqs * n_spec, dtype=torch.float32, device=device
        ),
        draft_logits=None,
        draft_token_confidence_probs=torch.zeros(
            max_reqs, n_spec, dtype=torch.float32, device=device
        ),
        acceptance_estimator=estimator,
        _greedy_shard_pairs=torch.empty(max_reqs, 4, dtype=torch.float32, device=device),
        _markov_step_embed=torch.empty(max_reqs, rank, dtype=torch.bfloat16, device=device),
        _markov_confidence_embeds=torch.empty(
            max_reqs, n_spec, rank, dtype=torch.bfloat16, device=device
        ),
        _markov_confidence_embeds_flat=torch.empty(
            max_reqs * n_spec, rank, dtype=torch.bfloat16, device=device
        ),
        _run_model=fake_run_model,
    )

    def fill_fillin_indices(live_reqs: int, active_steps: int, slots: torch.Tensor) -> None:
        q = 1 + active_steps
        sample_indices_buf.zero_()
        sample_idx_map_buf.fill_(-1)
        idx_2d = (
            torch.arange(live_reqs, dtype=torch.int64, device=device)[:, None] * q
            + torch.arange(1, q, dtype=torch.int64, device=device)[None, :]
        )
        sample_indices_buf[: live_reqs * active_steps].copy_(idx_2d.reshape(-1))
        sample_idx_map_buf[: live_reqs * active_steps].copy_(
            slots.repeat_interleave(active_steps)
        )

    # Warmup & capture CUDA graphs for (nr_cg, active_steps) with 1+N query lengths (q=6 and q=8).
    graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
    configs = [(1, 5), (2, 5), (4, 5), (1, 7), (2, 7)]
    for nr, act in configs:
        q = 1 + act
        sample_indices_buf.zero_()
        sample_idx_map_buf.fill_(-1)
        spec._generate_draft(
            nr, nr * q, None, None, None, CUDAGraphMode.NONE, num_speculative_tokens=act
        )
    torch.cuda.synchronize()
    assert seen_query_per_req == [6, 6, 6, 8, 8]

    for nr, act in configs:
        q = 1 + act
        sample_indices_buf.zero_()
        sample_idx_map_buf.fill_(-1)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            spec._generate_draft(
                nr,
                nr * q,
                None,
                None,
                None,
                CUDAGraphMode.FULL,
                num_speculative_tokens=act,
            )
        graphs[(nr, act)] = g
    torch.cuda.synchronize()

    # Replay alternating q=6 <-> q=8 including padded requests (live_reqs=3 in nr_cg=4 graph).
    sequence = [(1, 1, 5), (1, 1, 7), (2, 2, 5), (2, 2, 7), (3, 4, 5), (1, 1, 5)]
    for step_idx, (live_reqs, cg_reqs, act) in enumerate(sequence):
        q = 1 + act
        torch.manual_seed(200 + step_idx)
        backbone_buf[: cg_reqs * q].copy_(
            torch.randn(cg_reqs * q, hidden, dtype=torch.bfloat16, device=device)
        )
        # Put distinct extreme values in anchor rows (offset 0) so any wrong gather index fails.
        for r in range(cg_reqs):
            backbone_buf[r * q].fill_(7.5)
        input_ids_buf[: cg_reqs * q].copy_(
            torch.randint(0, vocab, (cg_reqs * q,), dtype=torch.int32, device=device)
        )
        slots = torch.randperm(max_reqs, dtype=torch.int32, device=device)[:live_reqs]
        fill_fillin_indices(live_reqs, act, slots)

        spec.draft_tokens.fill_(999)
        spec.draft_token_confidence_probs.fill_(0.99)
        graphs[(cg_reqs, act)].replay()
        torch.cuda.synchronize()
        cg_tokens = spec.draft_tokens[:live_reqs].clone()
        cg_probs = spec.draft_token_confidence_probs[:live_reqs].clone()

        spec.draft_tokens.fill_(999)
        spec.draft_token_confidence_probs.fill_(0.99)
        spec._generate_draft(
            cg_reqs,
            cg_reqs * q,
            None,
            None,
            None,
            CUDAGraphMode.NONE,
            num_speculative_tokens=act,
        )
        torch.cuda.synchronize()
        eager_tokens = spec.draft_tokens[:live_reqs].clone()
        eager_probs = spec.draft_token_confidence_probs[:live_reqs].clone()

        assert torch.equal(cg_tokens, eager_tokens), f"step {step_idx} token mismatch"
        assert torch.equal(cg_probs, eager_probs), f"step {step_idx} prob mismatch"
        assert torch.all(cg_tokens[:, :act] >= 0)
        assert torch.all(cg_tokens[:, :act] < vocab)
        assert torch.all((cg_probs[:, :act] >= 0.0) & (cg_probs[:, :act] <= 1.0))
        if act < n_spec:
            assert torch.all(cg_tokens[:, act:] == -1)
            assert torch.all(cg_probs[:, act:] == 0.0)
