"""The output head's two passes at the shard widths of one and four Sparks, and the router's packed partials. Run under mma_pairs.py (tests.sh).

Every row has one token that stands out, as in real text, so the second pass visits few tiles."""
import importlib.util

import pytest
import torch
from spark_ds41.tilelang import vocab
from spark_ds41.tilelang.gemm import packed_bf16_gemm_partials

spec = importlib.util.spec_from_file_location("vocab_tests", "/w/packages/spark_ds41/tests/kernels/quantization/test_deepseek_v41_tilelang_vocab.py")
tests = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tests)


def layer_of(n, k, base):
    """Packed random weights whose exponent window starts where the checkpoint's does: the kernels are made for it."""
    weight = tests._head(n, k, seed=n)
    for _ in range(3):
        layer = tests._packed_layer(weight)
        if layer.packed_bf16_exponent_base == base:
            break
        weight = (weight.float() * 2.0 ** (base - layer.packed_bf16_exponent_base)).bfloat16()
    assert layer.packed_bf16_exponent_base == base
    return layer, weight


@pytest.mark.parametrize("k,base", [(5120, 112), (256, 114)])
@pytest.mark.parametrize("n", [129280, 32320])
def test_greedy_head(n, k, base):
    layer, weight = layer_of(n, k, base)
    vocab.prepare_packed_head(layer, torch.float32)
    gen = torch.Generator("cuda").manual_seed(1)
    for rows in (8, 16, 32, 64, 128):  # 1 to 12 are in runs/third/head-1
        tokens = torch.randint(0, n, (rows,), generator=gen, device="cuda")
        x = torch.randn((rows, k), generator=gen, device="cuda") * 0.5
        x = (x + weight[tokens].float() * (30 * 0.02 / weight[tokens].float().clamp(-1, 1).std())).bfloat16()
        pairs, _ = vocab.project_head_greedy_pairs(layer, x, vocab=n, vocab_start=0, pair_width=4, scratch_pairs=False, top_k=4)
        assert torch.isfinite(pairs[:, 0]).all()


@pytest.mark.parametrize("n,shards,base", [(384, 8, 110), (384, 8, 111), (128, 20, 111)])
def test_router_partials(n, shards, base):
    layer, _ = layer_of(n, 5120, base)
    gen = torch.Generator("cuda").manual_seed(2)
    for tile, counts in ((16, (1, 2, 4, 6, 8, 12, 16)), (32, (17, 24, 32)), (48, (33, 40, 48)), (64, (49, 56, 64, 256, 1024, 4096, 8192))):
        kernel = packed_bf16_gemm_partials(n, 5120, shards, base, block_M=tile, threads=256 if tile == 16 else 128, evict_first=True)
        for rows in counts:
            x = torch.randn((rows, 5120), generator=gen, device="cuda").bfloat16()
            out = torch.empty((shards, rows, n), dtype=torch.float32, device="cuda")
            kernel(x, layer.weight, layer.weight_exception_entries, layer.weight_row_offsets, out)
