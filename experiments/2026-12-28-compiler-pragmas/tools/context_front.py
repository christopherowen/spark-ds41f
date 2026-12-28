"""Launches the drafter's three-layer context front at the row counts we serve, for pairs.py: a decode step's tokens for 1 to 32 requests, and prefill."""
import torch

import pairs  # noqa: F401  (installs itself)
from spark_ds41.tilelang.cache_writer import RECORD_BYTES
from spark_ds41.tilelang.front import KV_LATENT, ROPE_DIM, context_kv_front_3layer
from vllm.config import VllmConfig, set_current_vllm_config

PAGE, PAGES, POSITIONS, DEVICE = 128, 1024, 65536, "cuda"


def main():
    torch.cuda.set_device(0)
    gen = torch.Generator(device=DEVICE).manual_seed(28)
    random = lambda *shape: torch.randn(shape, generator=gen, device=DEVICE)
    table = random(POSITIONS, ROPE_DIM)
    caches = [torch.zeros((PAGES, PAGE * RECORD_BYTES["swa"]), dtype=torch.uint8, device=DEVICE) for _ in range(3)]
    weights = [(random(KV_LATENT) * 0.3 + 1).bfloat16() for _ in range(3)]
    with set_current_vllm_config(VllmConfig()):
        for rows in (1, 2, 3, 6, 16, 48, 96, 192, 512, 4608, 18432):
            inputs = (random(rows, 3 * KV_LATENT) * 3).bfloat16().split(KV_LATENT, dim=1)
            slots = torch.randperm(PAGES, generator=gen, device=DEVICE)[: rows // PAGE + 1, None] * PAGE + torch.arange(PAGE, device=DEVICE)
            context_kv_front_3layer(inputs, weights, 1e-6, torch.arange(rows, device=DEVICE), table, caches, [slots.reshape(-1)[:rows]] * 3, PAGE)
            torch.cuda.synchronize()
            print(rows, flush=True)


main()
