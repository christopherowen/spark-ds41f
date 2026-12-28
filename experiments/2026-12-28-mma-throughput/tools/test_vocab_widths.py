"""The drafter's Markov partials and the head's row thresholds at the vocabulary rows a node holds: four Sparks, three, two and one.

Random weights with the checkpoint's shapes. Run with tests.sh under mma_pairs.py."""
import pytest
import torch
from spark_ds41.tilelang import vocab
from tilelang import language as T

WIDTHS = [32320, 43136, 64640, 129280]


def randn(*shape, dtype=torch.float32, scale=1.0):
    gen = torch.Generator("cuda").manual_seed(sum(shape))
    return (torch.randn(shape, generator=gen, device="cuda") * scale).to(dtype)


@pytest.mark.parametrize("rows,tile", [(1, 16), (4, 16), (8, 16), (24, 32), (32, 32)])
@pytest.mark.parametrize("n", WIDTHS)
def test_drafter_partials(n, rows, tile):
    kernel = vocab.drafter_mxfp8_markov_partials_kernel(n, 256, block_M=tile, block_N=64, block_K=128, threads=128, tiles_per_cta=4)
    tiles = n // 64
    values, places = torch.zeros((rows, tiles), device="cuda"), torch.zeros((rows, tiles), dtype=torch.int32, device="cuda")
    kernel(randn(rows, 256, dtype=torch.bfloat16), randn(n, 256).to(torch.float8_e4m3fn), torch.full((tiles, 2, 64), 0x7F7F7F7F, dtype=torch.uint32, device="cuda"),
           randn(rows, n, dtype=torch.bfloat16, scale=4), values, places, torch.arange(rows, dtype=torch.int32, device="cuda"),
           torch.arange(rows, device="cuda"), torch.zeros(rows, device="cuda"), torch.zeros(rows, dtype=torch.int64, device="cuda"), n, 0, 0)
    assert torch.isfinite(values).all() and int(places.max()) < n


@pytest.mark.parametrize("rows", [1, 6])
@pytest.mark.parametrize("out", [T.float32, T.bfloat16])
@pytest.mark.parametrize("n", WIDTHS)
def test_row_thresholds(n, out, rows):
    kernel = vocab.row_thresholds_kernel(n, 5120, 112, block_N=32, out_dtype=out)
    tiles = n // 32
    gen = torch.Generator("cuda").manual_seed(n)
    packed = torch.randint(0, 256, (n, 7680), dtype=torch.uint8, generator=gen, device="cuda")
    best = randn(rows, tiles)
    places = torch.arange(tiles, dtype=torch.int32, device="cuda").mul(32).repeat(rows, 1)
    limit = torch.empty(rows, device="cuda")
    entries = int(0.814 * n)  # the checkpoint's share of values outside the packed window, spread evenly
    offsets = (torch.arange(n + 1, device="cuda") * entries // n).to(torch.int32)
    kernel(randn(rows, 5120, dtype=torch.bfloat16), packed, torch.randint(0, 5120, (entries,), dtype=torch.int32, generator=gen, device="cuda"), offsets,
           torch.ones(rows, device="cuda"), torch.ones(n, device="cuda") * 1e-3, best, places, best + 1, randn(rows, n), limit, n, 4)
