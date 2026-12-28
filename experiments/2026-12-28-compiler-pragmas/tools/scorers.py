"""Launches the attention index selection at the shapes we serve, for pairs.py to time its kernels: `python3 -m scorers` with PAIRS_* set.

Decode: 1 to 16 requests with 2 to 6 rows each. Prefill: 256 rows of one request. Contexts of 4K to 256K tokens, 1M-token cache, 128-position pages.
"""
import torch

import pairs  # noqa: F401  (installs itself)
from spark_ds41.tilelang.indexer import INDEX_HEADS, INDEX_TOPK, IndexerV41Plan, page_bytes
from vllm.config import VllmConfig, set_current_vllm_config

PAGE, WIDTH, LAYERS, PAD, DEVICE = 128, 524288, 3, 256, "cuda"
SHAPES = [(1, 2), (1, 6), (4, 3), (8, 3), (16, 3), (16, 6), (1, 256)]  # requests, rows each


def inputs(context, requests, rows, gen):
    positions, total = context // 2, requests * rows
    pages = positions // PAGE
    size = page_bytes(PAGE)
    pool = torch.randint(0, 256, (pages * requests + 3, LAYERS, size + PAD), generator=gen, device=DEVICE, dtype=torch.uint8)[:, 1]
    # Block exponents near one; random bytes there would overflow the scores.
    pool[:, PAGE * 64: PAGE * 68] = torch.randint(124, 131, (len(pool), PAGE * 4), generator=gen, device=DEVICE, dtype=torch.uint8)
    order = torch.randperm(len(pool), generator=gen, device=DEVICE)[: pages * requests].to(torch.int32).view(requests, pages)
    table = torch.zeros((total, WIDTH // PAGE), dtype=torch.int32, device=DEVICE)
    table[:, :pages] = order.repeat_interleave(rows, 0)
    lengths = positions - (rows - 1 - torch.arange(rows, device=DEVICE).repeat(requests)) // 2
    return (
        torch.randint(0, 256, (total, INDEX_HEADS, 64), generator=gen, device=DEVICE, dtype=torch.uint8),
        torch.randint(124, 131, (total, INDEX_HEADS, 4), generator=gen, device=DEVICE, dtype=torch.uint8),
        (torch.randn((total, INDEX_HEADS), generator=gen, device=DEVICE) / 64).bfloat16(),
        pool, table, lengths.to(torch.int32), torch.tensor([positions], dtype=torch.int32, device=DEVICE),
    )


def main():
    torch.cuda.set_device(0)
    gen = torch.Generator(device=DEVICE).manual_seed(28)
    with set_current_vllm_config(VllmConfig()):
        plan = IndexerV41Plan(WIDTH, PAGE)
        for requests, rows in SHAPES:
            total = requests * rows
            picked = torch.empty((total, INDEX_TOPK), dtype=torch.int32, device=DEVICE)
            scratch = [torch.empty(shape, dtype=dtype, device=DEVICE) for shape, dtype in plan.scratch_specs(total)]
            for context in (4096, 32768, 131072, 262144):
                args = inputs(context, requests, rows, gen)
                plan.run(*args, out=picked, scratch=scratch)
                torch.cuda.synchronize()
                print(requests, rows, context, "blockmax" if plan._should_use_blockmax(total) else "dense", flush=True)


main()
