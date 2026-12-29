# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A step with a grammar, sampled from masked vocabulary shards, against the same step
sampled from the gathered vocabulary: same tokens, counts, alternates and draft marks."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("triton")
pytest.importorskip("tilelang")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

import spark_ds41.runner.mixin as runner_mixin
import spark_ds41.sampling.gpu_sink as sink_module
import spark_ds41.sampling.greedy_verification as pairs_module
from spark_ds41.runner.mixin import SparkModelRunnerMixin
from spark_ds41.sampling.gpu_sink import SinkSampler
from spark_ds41.sampling.gumbel import gumbel_sample
from spark_ds41.sampling.rejection_sampler import RejectionSampler
from spark_ds41.sampling.sampler import Sampler
from spark_ds41.sampling.sink import SinkConfig
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.gpu.structured_outputs import StructuredOutputsWorker

pytestmark = pytest.mark.skipif(
    not current_platform.is_device_capability_family(120),
    reason="TileLang sampler kernels target SM120/SM121",
)

DEVICE = torch.device("cuda")
DRAFTS = 5
STRIDE = 8  # a request's block in the grammar's bitmask, wider than its rows
SHARD = 10016  # 313 bitmask words, two reduction blocks
GREEDY = [dict(temperature=0.0)] * 4
SAMPLED = [
    dict(temperature=0.0),
    dict(temperature=0.7, seed=202),
    dict(temperature=1.0, seed=303),
    dict(temperature=1.3, seed=404),
]
# Slot 3 needs the whole vocabulary: a grammar with top_p splits the batch.
CONTROL = [*SAMPLED[:3], dict(temperature=0.8, top_p=0.9, seed=505)]


def _vocab(ranks):
    """The last shard is short: its padding columns hold junk no draw may see."""
    return ranks * SHARD - 21


def _runner(rank, ranks, params, flags, dead_row_cut):
    vocab = _vocab(ranks)
    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=32,
        num_speculative_steps=DRAFTS,
        vocab_size=vocab,
        device=DEVICE,
    )
    for slot in range(4):
        req_states.add_request(
            req_id=f"req-{slot}",
            prompt_len=4,
            all_token_ids=[1, 2, 3, 4, 5],
            num_computed_tokens=5,
            max_tokens=32,
        )
    req_states.apply_staged_writes()
    sampler = Sampler(
        max_num_reqs=4,
        vocab_size=vocab,
        device=DEVICE,
        req_states=req_states,
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(seed=0), reasoning_config=None
        ),
    )
    sink = SinkSampler(
        SinkConfig(column=0, threshold=85000.0, max_retries=3),
        max_num_reqs=4,
        hidden_size=16,
        vocab_size=vocab,
        num_speculative_steps=DRAFTS,
        device=DEVICE,
        use_fp64_gumbel=False,
    )
    sampler.use_flashinfer = False
    sampler.sink = sink
    for slot, values in enumerate(params):
        sampler.add_request(slot, 4, SamplingParams(**values))
    sampler.apply_staged_writes()
    rejection = RejectionSampler.__new__(RejectionSampler)
    rejection.sampler = sampler
    rejection.watermark_key = None
    rejection.sink = sink
    rejection.num_speculative_steps = rejection.num_draft_steps = DRAFTS
    rejection.enable_adaptive_verification = False
    rejection.use_block_verification = True
    rejection.synthetic_conditional_rates = None
    rejection.shared_noise_drafts = True

    class _Runner(SparkModelRunnerMixin):
        _use_spark_tilelang = True

        def _sync_lite_thinking_budget(self, batch):
            pass

        def _sink_flags(self, batch, hidden=None):
            return flags

        def _finalize_spark_sample(self, output, *args):
            return output

    runner = _Runner()
    runner.sampler, runner.rejection_sampler, runner.sink = sampler, rejection, sink
    runner.req_states = req_states
    runner.speculator = SimpleNamespace(draft_logits=None, _coupled_temperature=1.0)
    runner.batch_sharder = runner.masked_token_ids = runner.input_buffers = None
    runner.vocab_size = vocab
    runner._greedy_verification = runner._sampled_verification = True
    runner._coupled_verification = True
    runner._dead_row_cut = dead_row_cut
    runner.structured_outputs_worker = StructuredOutputsWorker(vocab, STRIDE)
    start = rank * SHARD
    runner.model = SimpleNamespace(
        lm_head=SimpleNamespace(
            shard_indices=SimpleNamespace(
                org_vocab_start_index=start,
                num_org_elements=min(SHARD, vocab - start),
                num_elements_padded=SHARD,
            )
        ),
    )
    return runner


class _Unanswered(Exception):
    pass


def _on_every_rank(monkeypatch, ranks, run):
    """``run(rank, gather)`` of every rank, one rank at a time: a collective is
    answered once every rank has sent its part, by running the ranks again."""
    answers = []
    while True:
        sent, outputs = [], []
        for rank in range(ranks):
            call = iter(range(16))

            def gather(tensor, dim=-1, call=call):
                assert dim == -1
                index = next(call)
                if index < len(answers):
                    return answers[index].clone()
                sent.append(tensor.clone())
                raise _Unanswered

            for module in (pairs_module, sink_module):
                monkeypatch.setattr(module, "tensor_model_parallel_all_gather", gather)
            try:
                outputs.append(run(rank, gather))
            except _Unanswered:
                pass
        if not sent:
            return outputs, answers
        assert len(sent) == ranks and not outputs
        answers.append(torch.cat(sent, dim=-1))


def _batch(counts, input_ids):
    slots = np.arange(4, dtype=np.intp)
    rows, counts_gpu = sum(counts), torch.tensor(counts, device=DEVICE)
    fields = {f.name: None for f in dataclasses.fields(InputBatch) if f.init}
    fields |= dict(
        req_ids=[f"req-{slot}" for slot in slots],
        num_reqs=4,
        num_reqs_after_padding=4,
        num_scheduled_tokens=np.array(counts, dtype=np.int32),
        num_tokens=rows,
        num_tokens_after_padding=rows,
        num_draft_tokens=rows - 4,
        num_draft_tokens_per_req=np.array(counts, dtype=np.int32) - 1,
        idx_mapping=torch.from_numpy(slots).to(DEVICE),
        idx_mapping_np=slots,
        expanded_idx_mapping=torch.arange(4, device=DEVICE).repeat_interleave(
            counts_gpu
        ),
        expanded_local_pos=torch.cat([torch.arange(c) for c in counts]).to(
            dtype=torch.int32, device=DEVICE
        ),
        cu_num_logits=torch.tensor(
            [0, *np.cumsum(counts)], dtype=torch.int32, device=DEVICE
        ),
        cu_num_logits_np=np.array([0, *np.cumsum(counts)], dtype=np.int32),
        seq_lens=torch.full((4,), 9, dtype=torch.int32, device=DEVICE),
        input_ids=input_ids.clone(),
        positions=torch.arange(rows, dtype=torch.int64, device=DEVICE) + 10,
        logits_indices=torch.arange(rows, dtype=torch.int64, device=DEVICE),
        has_prefill=False,
    )
    return InputBatch(**fields)


def _bitmask(allowed):
    """Rows of token flags as the grammar's packed int32 words."""
    rows, vocab = allowed.shape
    words = -(-vocab // 32)
    bits = np.zeros((rows, words * 32), dtype=np.uint8)
    bits[:, :vocab] = allowed.cpu().numpy()
    return np.packbits(bits, axis=1, bitorder="little").view(np.int32)


def _step(monkeypatch, ranks, params, counts, logits, input_ids, grammar, **state):
    """The step on every rank from masked shards, and from the gathered vocabulary."""
    vocab = _vocab(ranks)
    padded = torch.full((logits.shape[0], ranks * SHARD), 1e30, device=DEVICE)
    padded = padded.to(logits.dtype)
    padded[:, :vocab] = logits
    hidden = torch.zeros((logits.shape[0], 16), dtype=torch.bfloat16, device=DEVICE)
    calls = {"gathered": 0}

    def run(rank, gather, on_shard=True):
        runner = _runner(rank, ranks, params, state["flags"], state["dead"])
        runner.model.compute_logits_local = lambda _: padded[
            :, rank * SHARD : (rank + 1) * SHARD
        ].clone()
        runner.model.logits_processor = SimpleNamespace(
            use_all_gather=True, _gather_logits=gather
        )

        def gathered(_):
            calls["gathered"] += 1
            return logits.clone()

        runner.model_state = SimpleNamespace(compute_sample_logits=gathered)
        if not on_shard:
            runner._grammar_masks_on_shard = lambda: False
        batch = _batch(counts, input_ids)
        try:
            return runner._spark_try_sample(hidden, batch, grammar), batch
        finally:
            # The kernels read the sampling settings and the bitmask from this runner's
            # pinned buffers. An engine keeps them; here they go when the runner does, and
            # the next runner's would take their place under a kernel that still reads.
            torch.cuda.synchronize()

    monkeypatch.setattr(
        runner_mixin, "get_tensor_model_parallel_world_size", lambda: ranks
    )
    outputs, _ = _on_every_rank(monkeypatch, ranks, run)
    assert calls["gathered"] == 0, "the step gathered the vocabulary"
    monkeypatch.setattr(runner_mixin, "get_tensor_model_parallel_world_size", lambda: 1)
    reference = run(0, None, on_shard=False)
    assert calls["gathered"] == 1
    return outputs, reference


def _same(outputs, reference):
    expected, expected_batch = reference
    counts = expected.num_sampled.tolist()
    tokens = expected.sampled_token_ids.view(4, -1)
    for output, batch in outputs:
        assert output.num_sampled.tolist() == counts
        assert torch.equal(output.num_rejected, expected.num_rejected)
        for req, n in enumerate(counts):
            assert torch.equal(
                output.sampled_token_ids.view(4, -1)[req, :n], tokens[req, :n]
            ), req
        # A coupled step ranks no alternates: nothing reads their tokens.
        alternates = output.sink_alternates.tokens
        if not bool((alternates == -1).all()):
            assert torch.equal(alternates, expected.sink_alternates.tokens)
        assert torch.equal(batch.input_ids, expected_batch.input_ids)
    return [tokens[req, :n].tolist() for req, n in enumerate(counts)]


def _draws(params, counts, logits):
    """Each row's own draw from ``logits``, whatever was drafted."""
    slots = torch.arange(4, device=DEVICE).repeat_interleave(
        torch.tensor(counts, device=DEVICE)
    )
    runner = _runner(0, 1, params, None, None)
    states = runner.sampler.sampling_states
    drawn = gumbel_sample(
        logits.float(),
        slots,
        states.temperature.gpu,
        states.seeds.gpu,
        torch.arange(len(slots), dtype=torch.int64, device=DEVICE) + 10,
        apply_temperature=True,
        is_drafting=False,
    )
    torch.cuda.synchronize()  # as in ``_step``: the runner's buffers go now
    return drawn


def _case(ranks, params, counts, masked, seed, kept=0.5):
    """Random logits and grammars, each row's draw without and with its grammar, and
    the requests' first rows."""
    vocab, rows = _vocab(ranks), sum(counts)
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    logits = (torch.randn((rows, vocab), generator=gen, device=DEVICE) * 3).to(
        torch.bfloat16
    )
    allowed = torch.rand((rows, vocab), generator=gen, device=DEVICE) < kept
    first = np.cumsum([0, *counts]).tolist()
    for req in range(4):
        if req not in masked:
            allowed[first[req] : first[req + 1]] = True
    raw = _draws(params, counts, logits)
    # Every other constrained row refuses the token it would have drawn.
    for req in masked:
        for row in range(first[req], first[req + 1]):
            allowed[row, raw[row]] = (row - first[req]) % 2 == 0
    constrained = _draws(params, counts, logits.masked_fill(~allowed, -torch.inf))
    return logits, allowed, raw, constrained, first


def _grammar(allowed, first, counts, masked, invalid=None):
    """What the scheduler sends: a block of STRIDE rows a request, spare rows full."""
    blocks = torch.ones((len(masked) * STRIDE, allowed.shape[1]), dtype=torch.bool)
    for i, req in enumerate(masked):
        rows = allowed[first[req] : first[req + 1]].cpu()
        blocks[i * STRIDE : i * STRIDE + counts[req]] = rows
    return SimpleNamespace(
        structured_output_request_ids=[f"req-{req}" for req in masked],
        grammar_bitmask=_bitmask(blocks),
        num_invalid_spec_tokens=invalid,
    )


@pytest.mark.parametrize("ranks", [2, 4])
@pytest.mark.parametrize("params", [GREEDY, SAMPLED, CONTROL], ids=["greedy", "seeded", "top_p"])
@pytest.mark.parametrize("masked", [(1,), (0, 2), (0, 1, 2, 3)], ids=str)
def test_refusals_inside_a_draft(monkeypatch, ranks, params, masked):
    """Every constrained request refuses its raw draw at every second row. Drafts of
    the constrained draws are kept past a refusal; a draft of the refused token ends
    the block with the constrained draw in its place."""
    counts = [6, 6, 4, 6]
    logits, allowed, raw, constrained, first = _case(ranks, params, counts, masked, 7)
    if params is CONTROL:
        # Slot 3's own draw also depends on its top_p: its drafts just miss.
        constrained[first[3] :] = 0
    drafts = torch.zeros(sum(counts), dtype=torch.int32, device=DEVICE)
    for req, n in enumerate(counts):
        for position in range(1, n):
            drafts[first[req] + position] = constrained[first[req] + position - 1]
    refused_at = {}
    for req in masked:
        assert raw[first[req] + 1] != constrained[first[req] + 1] or params is CONTROL
        if req != masked[0]:
            # The draft after the second refusal is the refused token itself.
            refused_at[req] = 3 if counts[req] > 4 else 1
            row = first[req] + refused_at[req]
            drafts[row + 1] = raw[row]
    # The grammar's validation marks the refused draft and those after it.
    invalid = {f"req-{req}": counts[req] - 1 - at for req, at in refused_at.items()}
    outputs, reference = _step(
        monkeypatch, ranks, params, counts, logits, drafts,
        _grammar(allowed, first, counts, masked, invalid),
        flags=torch.zeros(sum(counts), dtype=torch.int8, device=DEVICE), dead=None,
    )  # fmt: skip
    tokens = _same(outputs, reference)
    for req in range(3 if params is CONTROL else 4):
        n = refused_at.get(req, counts[req] - 1) + 1
        assert tokens[req] == constrained[first[req] : first[req] + n].tolist(), req
    for req, at in refused_at.items():
        assert (reference[1].input_ids[first[req] + at + 1 : first[req + 1]] == -1).all()


@pytest.mark.parametrize("ranks", [2, 4])
@pytest.mark.parametrize("params", [GREEDY, SAMPLED, CONTROL], ids=["greedy", "seeded", "top_p"])
@pytest.mark.parametrize("dead", [False, True])
def test_sunk_drafts_and_dead_rows(monkeypatch, ranks, params, dead):
    """The sink's cut and adaptive verification's dead rows act on masked shards as
    they do on the masked vocabulary."""
    counts, masked = [6, 4, 6, 6], (0, 1)
    logits, allowed, _, constrained, first = _case(ranks, params, counts, masked, 11)
    drafts = torch.zeros(sum(counts), dtype=torch.int32, device=DEVICE)
    drafts[1:] = constrained[:-1]
    flags = torch.zeros(sum(counts), dtype=torch.int8, device=DEVICE)
    flags[first[0] + 2] = flags[first[2] + 1] = 1
    cut = torch.tensor([4, 2, 3, 1], dtype=torch.int32, device=DEVICE) if dead else None
    outputs, reference = _step(
        monkeypatch, ranks, params, counts, logits, drafts,
        _grammar(allowed, first, counts, masked), flags=flags, dead=cut,
    )  # fmt: skip
    _same(outputs, reference)


@pytest.mark.parametrize("ranks", [2, 4])
@pytest.mark.parametrize("params", [GREEDY, SAMPLED, CONTROL], ids=["greedy", "seeded", "top_p"])
def test_a_step_without_drafts(monkeypatch, ranks, params):
    counts, masked = [1, 1, 1, 1], (0, 2)
    logits, allowed, raw, constrained, first = _case(ranks, params, counts, masked, 13)
    allowed[0, raw[0]] = False
    constrained = _draws(params, counts, logits.masked_fill(~allowed, -torch.inf))
    outputs, reference = _step(
        monkeypatch, ranks, params, counts, logits,
        torch.full((4,), 9, dtype=torch.int32, device=DEVICE),
        _grammar(allowed, first, counts, masked),
        flags=torch.zeros(4, dtype=torch.int8, device=DEVICE), dead=None,
    )  # fmt: skip
    tokens = _same(outputs, reference)
    assert raw[0] != constrained[0]
    assert [t[0] for t in tokens[:3]] == constrained[:3].tolist()


@pytest.mark.parametrize("ranks", [2, 4])
@pytest.mark.parametrize("params", [GREEDY, SAMPLED], ids=["greedy", "seeded"])
@pytest.mark.parametrize("choices", [1, 2, 3])
def test_few_tokens_allowed(monkeypatch, ranks, params, choices):
    """A grammar often allows one token: fewer than the draw's alternates."""
    counts, masked = [6, 6, 6, 6], (0, 1, 2, 3)
    vocab = _vocab(ranks)
    gen = torch.Generator(device=DEVICE).manual_seed(17 + choices)
    logits = torch.randn((24, vocab), generator=gen, device=DEVICE).to(torch.bfloat16)
    allowed = torch.zeros((24, vocab), dtype=torch.bool, device=DEVICE)
    columns = torch.randint(0, vocab, (24, choices), generator=gen, device=DEVICE)
    allowed.scatter_(1, columns, True)
    constrained = _draws(params, counts, logits.masked_fill(~allowed, -torch.inf))
    drafts = torch.zeros(24, dtype=torch.int32, device=DEVICE)
    drafts[1:] = constrained[:-1]
    first = np.cumsum([0, *counts]).tolist()
    outputs, reference = _step(
        monkeypatch, ranks, params, counts, logits, drafts,
        _grammar(allowed, first, counts, masked),
        flags=torch.zeros(24, dtype=torch.int8, device=DEVICE), dead=None,
    )  # fmt: skip
    tokens = _same(outputs, reference)
    assert tokens == constrained.view(4, 6).tolist()


def test_tied_logits_go_to_the_first_allowed_token(monkeypatch):
    """Equal logits on both sides of a shard boundary, the first of them refused."""
    counts, masked, vocab = [2, 2, 2, 2], (0, 1), _vocab(4)
    logits = torch.zeros((8, vocab), dtype=torch.bfloat16, device=DEVICE)
    allowed = torch.ones((8, vocab), dtype=torch.bool, device=DEVICE)
    logits[:, [SHARD - 1, SHARD, 3 * SHARD + 5]] = 8.0
    allowed[:2, SHARD - 1] = False
    allowed[2:4, [SHARD - 1, SHARD]] = False
    drafts = torch.zeros(8, dtype=torch.int32, device=DEVICE)
    outputs, reference = _step(
        monkeypatch, 4, GREEDY, counts, logits, drafts,
        _grammar(allowed, [0, 2, 4, 6, 8], counts, masked),
        flags=torch.zeros(8, dtype=torch.int8, device=DEVICE), dead=None,
    )  # fmt: skip
    tokens = _same(outputs, reference)
    assert [t[0] for t in tokens] == [SHARD, 3 * SHARD + 5, SHARD - 1, SHARD - 1]


def test_steps_that_keep_the_whole_vocabulary(monkeypatch):
    """One rank, a shard that splits a bitmask word, and an engine-wide token mask."""
    world = [1]
    monkeypatch.setattr(
        runner_mixin, "get_tensor_model_parallel_world_size", lambda: world[0]
    )
    runner = _runner(0, 2, GREEDY, None, None)
    assert not runner._grammar_masks_on_shard()
    world[0] = 2
    assert runner._grammar_masks_on_shard()
    runner.model.lm_head.shard_indices.num_elements_padded = SHARD + 16
    assert not runner._grammar_masks_on_shard()
    runner.model.lm_head.shard_indices.num_elements_padded = SHARD
    runner.masked_token_ids = torch.tensor([1], device=DEVICE)
    assert not runner._grammar_masks_on_shard()
