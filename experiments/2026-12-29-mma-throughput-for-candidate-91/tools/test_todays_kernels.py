"""Kernels that came after the directive's timings, or that now serve row counts it was never timed at. Run with ../../2026-12-28-mma-throughput/tools/tests.sh under mma_pairs.py.

Attention: decode steps up to today's limits on four, three and two Sparks. Head in two halves: one Spark. Drafter's head: four, three and two Sparks."""
import importlib.util

import pytest
import torch
from spark_ds41.tilelang import vocab as V
from spark_ds41.tilelang import vocab_halves as H
from tilelang import language as T

DEVICE = "cuda"


def load(path):
    spec = importlib.util.spec_from_file_location(path.rsplit("/", 1)[1][:-3], "/w/packages/spark_ds41/tests/kernels/" + path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LAYERS = [(128, 0, 256), (192, 0, 256), (128, 512, 128), (128, 512, 256)]  # window, indexed rows, page of the indexed cache
DECODE = {16: (1, 6, 12, 16, 20, 24, 28, 32), 24: (1, 6, 12, 18, 24), 32: (1, 6, 12, 18)}  # 6 rows a request, up to the limit of the shape
EXTEND = {16: (36, 48, 64), 24: (30, 36, 48, 64), 32: (6, 12, 24, 30, 48, 64)}


@pytest.mark.parametrize("window,idx_width,page", LAYERS)
@pytest.mark.parametrize("heads", [16, 24, 32])
def test_attention(heads, window, idx_width, page, monkeypatch):
    tests = load("attention/test_deepseek_v41_tilelang.py")
    for rows in sorted({*DECODE[heads], *EXTEND[heads]}):
        with monkeypatch.context() as patch:
            patch.setattr(tests, "SparseMlaV41Plan", lambda *args, **kw: None)  # the case's own plan has another output type
            case = tests._mla_case(idx_width, heads, rows, swa_width=window, idx_page=page)
        steps = rows if rows in DECODE[heads] else 0
        plan = tests.SparseMlaV41Plan(heads, window, idx_width, page, swa_page_size=128, max_rows=rows, decode_max_rows=steps, split_max_rows=steps, emit_mxfp8=True)
        pool, indexed = tests._paged(case["swa"], 128), {}
        if idx_width:
            indexed = dict(idx_cache=tests._paged(case["idx"], page), idx_indices=case["idx_logical"], idx_lengths=case["idx_len"], idx_page_table=case["table"])
        outs = []
        for kernel in plan.kernels:
            if kernel == "extend" and rows not in EXTEND[heads]:
                continue
            out = torch.empty((rows, heads, 512), dtype=torch.float8_e4m3fn, device=DEVICE), torch.empty((rows, heads, 16), dtype=torch.uint8, device=DEVICE)
            plan.run(case["q"], pool, case["swa_idx"], case["swa_len"], case["sinks"], case["positions"], case["rope"], out, kernel=kernel, **indexed)
            outs.append(out)
        for out in outs[1:]:
            assert torch.equal(out[0].view(torch.uint8), outs[0][0].view(torch.uint8)) and torch.equal(out[1], outs[0][1])


@pytest.mark.parametrize("sampled", [False, True])
def test_head_in_two_halves(sampled, n=129280, k=5120):
    tests = load("quantization/test_deepseek_v41_tilelang_head_halves.py")
    weight = tests._head(n, k, seed=1)
    layer = tests._layer(weight)
    gen = torch.Generator(DEVICE).manual_seed(1)
    for rows in (1, 6, 12, 16, 24, 32, 48):
        tokens = torch.randint(0, n, (rows,), generator=gen, device=DEVICE)
        x = torch.randn((rows, k), generator=gen, device=DEVICE) * 0.5  # one token stands out, as in text
        x = (x + weight[tokens].float() * (30 * 0.02 / weight[tokens].float().clamp(-1, 1).std())).bfloat16()
        if sampled:
            V.project_head_coupled_pairs(layer, x, vocab=n, vocab_start=0, expanded_idx_mapping=torch.arange(rows, device=DEVICE) % 4,
                temperature=torch.full((4,), 0.6, device=DEVICE), seeds=torch.tensor([101, 20202, 99991, 7], device=DEVICE), pos=torch.arange(10, 10 + rows, device=DEVICE))
        else:
            pairs, _ = V.project_head_greedy_pairs(layer, x, vocab=n, vocab_start=0, pair_width=4, scratch_pairs=False, top_k=1)
            assert torch.isfinite(pairs[:, 0]).all()
    if not sampled:  # the same upper half scores the drafts
        halves = H.ensure(layer)
        kernels = {tile: H.first_half_scores(n, k, block_M=tile, **V.screen_tile_config(tile, k, H.FIRST_CONFIGS)) for tile in (16, 32, 64)}
        for rows in (5, 10, 15, 20, 30, 40):
            x = (torch.randn((rows, k), generator=gen, device=DEVICE) * 0.5).bfloat16()
            H.approximate_scores(halves, kernels, x)


@pytest.mark.parametrize("n", [32320, 43136, 64640])
def test_drafter_head(n, k=5120):
    gen = torch.Generator(DEVICE).manual_seed(28)
    some = lambda *shape, low=0, high=256: torch.randint(low, high, shape, generator=gen, device=DEVICE, dtype=torch.uint8)
    weight, scales = some(n, k // 2), some(n // 64, k // 128, 64 * 4, low=124, high=131).view(torch.uint32)
    tiles = {16: (4, 128, (5, 10, 15)), 32: (4, 128, (20, 30)), 64: (4, 128, (40, 60)), 128: (2, 256, (80, 120)), 256: (0, 256, (160, 192, 240, 320))}
    for tile, (stages, threads, counts) in tiles.items():
        if tile == 256:
            kernel = V.drafter_mxfp4_lm_head_pp256_kernel(n, k, block_N=64, block_K=128, threads=threads)
        else:
            kernel = V.drafter_mxfp4_lm_head_kernel(n, k, block_M=tile, block_N=64, block_K=128, stages=stages, threads=threads)
        for rows in counts:
            x = some(rows, k, high=0x7F).view(torch.float8_e4m3fn)  # no NaN
            x_scales = some(rows, k // 128 * 4, low=112, high=119).view(torch.uint32)
            kernel(x, x_scales, weight, scales, torch.empty((rows, n), dtype=torch.bfloat16, device=DEVICE))


@pytest.mark.parametrize("rows", [1, 6, 12, 24])
@pytest.mark.parametrize("out", [T.float32, T.bfloat16])
@pytest.mark.parametrize("n", [32320, 43136, 64640, 129280])
def test_row_thresholds(n, out, rows, k=5120):
    """The case of test_vocab_widths.py for the kernel's inputs of today."""
    randn = lambda *shape, scale=1.0: torch.randn(shape, generator=torch.Generator(DEVICE).manual_seed(sum(shape)), device=DEVICE) * scale
    kernel = V.row_thresholds_kernel(n, k, 112, block_N=32, out_dtype=out)
    tiles, entries = n // 32, int(0.814 * n)
    gen = torch.Generator(DEVICE).manual_seed(n)
    packed = torch.randint(0, 256, (n, k * 3 // 2), dtype=torch.uint8, generator=gen, device=DEVICE)
    best, places = randn(rows, tiles), torch.arange(tiles, dtype=torch.int32, device=DEVICE).mul(32).repeat(rows, 1)
    kernel(randn(rows, k).bfloat16(), packed, torch.randint(0, k, (entries,), dtype=torch.int32, generator=gen, device=DEVICE),
           (torch.arange(n + 1, device=DEVICE) * entries // n).to(torch.int32), torch.ones(rows, device=DEVICE), torch.ones(n, device=DEVICE) * 1e-3,
           best, places, best + 1, randn(rows, n), torch.empty(rows, device=DEVICE), n, 1, float("inf"))
