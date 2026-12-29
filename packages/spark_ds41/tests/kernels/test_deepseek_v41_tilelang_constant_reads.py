# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The chains we serve read nothing as constant memory that the kernel launched just
before may still write (``deepseek_v41_pdl_launches``). The plugin
``deepseek_v41_pdl_sources`` asks the same of every launch in a test session."""

import pytest
import torch

from vllm.platforms import current_platform

if not (
    current_platform.is_cuda() and current_platform.is_device_capability_family(120)
):
    pytest.skip("TileLang V4.1 kernels target SM120/SM121", allow_module_level=True)

tilelang = pytest.importorskip("tilelang")

import tilelang.language as T  # noqa: E402

from spark_ds41.tilelang import pdl, vocab  # noqa: E402
from tests.kernels.deepseek_v41_pdl_launches import problems, recording  # noqa: E402

DEVICE = "cuda"
THREADS = 128
_CONSTANT_COPY = r"""
__device__ __forceinline__ void pdl_constant_copy(
    const float* __restrict__ src, float* dst, int i) {
  dst[i] = src[i];
}
"""


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def copy(n: int, constant: bool):
    """``dst = src`` on the PDL chain; with ``constant``, ``src`` is read through a
    ``const ... __restrict__`` parameter (a kernel the session check exempts)."""

    @T.prim_func
    def pdl_plain_reader(
        src: T.Tensor((n,), T.float32),
        dst: T.Tensor((n,), T.float32),
    ):
        with T.Kernel(T.ceildiv(n, THREADS), threads=THREADS) as bx:
            pdl.chain()
            i = bx * THREADS + T.get_thread_binding()
            dst[i] = src[i]

    @T.prim_func
    def pdl_constant_reader(
        src: T.Tensor((n,), T.float32),
        dst: T.Tensor((n,), T.float32),
    ):
        with T.Kernel(T.ceildiv(n, THREADS), threads=THREADS) as bx:
            pdl.chain()
            T.import_source(_CONSTANT_COPY)
            T.call_extern(
                "handle",
                "pdl_constant_copy",
                T.address_of(src[0]),
                T.address_of(dst[0]),
                bx * THREADS + T.get_thread_binding(),
            )

    return pdl_constant_reader if constant else pdl_plain_reader


def _found(launch):
    with recording() as launches:
        launch()
        torch.cuda.synchronize()
    assert not launches.unnamed, launches.unnamed
    return launches.findings()


def test_a_constant_read_of_the_kernel_before_is_found(n=4 * THREADS):
    """Also across a joined stream, and only for the kernel launched just before."""
    a, b, c, d = (torch.zeros(n, device=DEVICE) for _ in range(4))
    plain, constant = copy(n, False), copy(n, True)
    side = torch.cuda.Stream()

    def joined():
        with torch.cuda.stream(side):
            plain(a, b)
        torch.cuda.current_stream().wait_stream(side)
        constant(b, c)

    def reused():
        first = torch.zeros(n, device=DEVICE)
        plain(a, first)
        address = first.data_ptr()
        del first
        again = torch.ones(n, device=DEVICE)  # written by torch, after the kernel
        assert again.data_ptr() == address
        constant(again, c)

    source, other = "pdl_plain_reader_kernel", "pdl_constant_reader_kernel"
    wrong = [(other, "src", source, "dst", True)]
    assert _found(lambda: (plain(a, b), constant(b, c))) == wrong
    assert _found(joined) == wrong
    assert "reads src as constant memory" in problems(wrong)[0]
    right = _found(lambda: (plain(a, b), plain(b, c)))
    assert right == [(source, "src", source, "dst", False)] and not problems(right)
    # One kernel later the writer has finished.
    assert _found(lambda: (plain(a, b), plain(a, d), constant(b, c))) == []
    # Neither is memory that was freed and handed out again.
    assert _found(reused) == []


def _heads(n=1000, k=512, rank=256, halves=False):
    from tests.kernels.quantization.test_deepseek_v41_tilelang_vocab import (
        _head,
        _packed_layer,
    )

    head, markov = _packed_layer(_head(n, k, 3)), _packed_layer(_head(n, rank, 4))
    markov.tilelang_markov_head = True
    head.tilelang_head_halves = halves  # as where one rank holds the whole head
    dtype = torch.float32 if halves else torch.bfloat16
    vocab.prepare_packed_head(head, dtype)
    vocab.prepare_packed_head(markov, dtype)
    assert vocab.prepare_drafter_accelerated_heads(head, markov)
    hidden = (torch.randn(40, k, device=DEVICE) * 0.5).bfloat16()
    embed = (torch.randn(4, rank, device=DEVICE) * 0.5).bfloat16()
    return head, markov, hidden, embed


def _greedy(halves=False):
    head, _, x, _ = _heads(halves=halves)
    cut = torch.full((40,), -1, dtype=torch.int32, device=DEVICE)
    # Two halves: two passes for the best token of 6 and 20 rows and the best four of 6, one pass for the rest.
    for rows in (6, 20, 40) if halves else (6, 20):
        vocab.project_head_greedy_pairs(head, x[:rows], vocab=990, vocab_start=0)
        vocab.project_head_greedy_pairs(
            head, x[:rows], vocab=990, vocab_start=0, cut_cols=cut[:rows], top_k=4
        )


def _sampled(halves=False):
    head, _, x, _ = _heads(halves=halves)
    for rows in (6, 40) if halves else (6,):
        vocab.project_head_coupled_pairs(
            head,
            x[:rows],
            vocab=990,
            vocab_start=0,
            expanded_idx_mapping=torch.arange(rows, device=DEVICE) * 2 // rows,
            temperature=torch.tensor([0.0, 0.7], device=DEVICE),
            seeds=torch.tensor([11, 12], device=DEVICE),
            pos=torch.arange(rows, device=DEVICE) + 100,
        )


def _markov():
    head, markov, x, embed = _heads()
    upper, norm = vocab.screen_head_base(head, x[:4], vocab=990)
    vocab.project_head_screened_markov_greedy_pairs(
        head,
        markov,
        x[:1],
        upper[:1],
        norm[:1],
        embed[:1],
        vocab=990,
        vocab_start=0,
        top2=True,
    )
    for top2 in (False, True):
        vocab.project_head_markov_greedy_pairs(
            markov,
            embed,
            vocab.project_head(head, x[:4]),
            vocab=990,
            vocab_start=0,
            top2=top2,
        )


def _drafter(halves=False):
    from spark_ds41.sampling.greedy_markov import markov_anchor_embed
    from spark_ds41.sampling.tilelang_sampling import select_first_argmax

    head, markov, x, embed = _heads(halves=halves)
    table = (torch.randn(1000, 256, device=DEVICE) * 0.5).bfloat16()
    base = vocab.drafter_mxfp4_project_base(markov, x[:8]).view(4, 2, -1)
    ids = torch.arange(4, dtype=torch.int64, device=DEVICE)
    tokens = torch.empty(4, dtype=torch.int64, device=DEVICE)
    confidence = torch.empty_like(embed)
    markov_anchor_embed(ids, ids, table, embed, confidence)
    for step in range(2):
        pairs = vocab.drafter_mxfp8_markov_rescore_greedy_pairs(
            head,
            markov,
            embed,
            x[:8].view(4, 2, -1)[:, step],
            base[:, step],
            vocab=990,
            vocab_start=0,
            top2=True,
        )
        select_first_argmax(
            pairs, tokens, pair_width=4, embed=(table, embed, confidence)
        )


def _greedy_in_halves():
    _greedy(halves=True)


def _sampled_in_halves():
    _sampled(halves=True)


def _drafter_in_halves():
    _drafter(halves=True)


def _index():
    from spark_ds41.tilelang.indexer import INDEX_TOPK, IndexerV41Plan, quantize_mxfp4
    from tests.kernels.attention.test_deepseek_v41_tilelang import (
        INDEX_DIM,
        _index_inputs,
        _mxfp4_inputs,
        rope_table,
    )

    for rows in (1, 6):
        given = _index_inputs(rows, 2048, 64)
        heads = given["weights"].shape[1]
        query = _mxfp4_inputs(rows * heads, 5).view(rows, heads, INDEX_DIM)
        plan = IndexerV41Plan(2048, 64)
        picked = torch.empty((rows, INDEX_TOPK), dtype=torch.int32, device=DEVICE)
        scratch = [
            torch.empty(shape, dtype=dtype, device=DEVICE)
            for shape, dtype in plan.scratch_specs(rows)
        ]
        positions = torch.zeros(rows, dtype=torch.int64, device=DEVICE)
        quantize_mxfp4(
            query,
            given["q_packed"],
            given["q_scales"],
            positions=positions,
            cos_sin=rope_table(),
        )
        plan.run(
            *(given[n] for n in ("q_packed", "q_scales", "weights", "pool")),
            *(given[n] for n in ("page_table", "lengths", "active")),
            out=picked,
            scratch=scratch,
        )


def _experts():
    from tests.kernels.moe import test_deepseek_v41_tilelang_moe as moe

    hidden, intermediate, count, topk = 384, 576, 32, 6
    w13, w13_scales, _ = moe._experts(count, 2 * intermediate, hidden, 211)
    w2, w2_scales, _ = moe._experts(count, hidden, intermediate, 212)
    for dtype in (torch.float32, torch.bfloat16):
        plan = moe._plan(
            count, topk, hidden, intermediate, swiglu_limit=moe.LIMIT, out_dtype=dtype
        )
        weights = plan.prepare_weights(w13, w13_scales, w2, w2_scales)
        for rows in (1, 2, 12, 64, 600):
            x = (torch.randn((rows, hidden), device=DEVICE) * 0.5).bfloat16()
            ids, routes = moe._routes(rows, count, topk, rows, torch.int32)
            tokens = moe.cast_mxfp8(x)
            out = torch.empty((rows, hidden), dtype=dtype, device=DEVICE)
            plan.run(tokens, ids, routes, weights, out)
            out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=DEVICE)
            plan.run(tokens, ids, routes, weights, out, shared=x)


# Chain -> kernels that must be seen reading what the kernel before them writes, so
# that a chain which no longer runs them does not pass for nothing.
CHAINS = {
    _greedy: {
        "vocab_screen_greedy_partials",
        "vocab_row_thresholds",
        "vocab_compact_tiles",
        "vocab_active_greedy_finish",
    },
    _sampled: {
        "vocab_screen_coupled_partials",
        "vocab_coupled_row_thresholds",
        "vocab_active_coupled_finish",
    },
    _markov: {"vocab_markov_row_thresholds", "vocab_compact_tiles"},
    _drafter: {
        "vocab_drafter_mxfp8_markov_partials",
        "vocab_drafter_select_top16",
        "vocab_drafter_rescore_cand",
        "vocab_drafter_pick_top2",
    },
    _greedy_in_halves: {
        "vocab_input_norms",
        "vocab_first_half_partials",
        "vocab_both_halves_partials",
        "vocab_row_thresholds",
        "vocab_compact_tiles",
        "vocab_second_half_columns",
        "vocab_active_greedy_finish",
    },
    _sampled_in_halves: {
        "vocab_input_norms",
        "vocab_first_half_partials",
        "vocab_both_halves_partials",
        "vocab_coupled_row_thresholds",
        "vocab_second_half_columns",
        "vocab_active_coupled_finish",
    },
    _drafter_in_halves: {
        "vocab_drafter_mxfp8_markov_partials",
        "vocab_drafter_select_top16",
        "vocab_drafter_rescore_cand",
        "vocab_drafter_pick_top2",
    },
    _index: {"indexer_score"},
    _experts: {"moe_w13_fused_swiglu_1bit", "moe_mega_decode_1bit"},
}


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize("chain", CHAINS, ids=lambda chain: chain.__name__[1:])
def test_no_constant_read_of_what_the_kernel_before_writes(chain):
    with recording() as launches:
        chain()
        torch.cuda.synchronize()
    found = launches.findings()
    readers = {name.removesuffix("_kernel") for name, *_ in found}
    assert CHAINS[chain] <= readers, sorted(readers)
    assert not problems(found), "\n".join(problems(found))
