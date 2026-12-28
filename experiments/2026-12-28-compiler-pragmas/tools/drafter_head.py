"""Launches the drafter's 4-bit head for more than 128 rows at the four-Spark size, for pairs.py: 26 and 32
requests with 5 drafts each (32 seats is the four-Spark limit), and more rows for comparison."""
import torch

import pairs  # noqa: F401  (installs itself)
from spark_ds41.tilelang.vocab import drafter_mxfp4_lm_head_pp256_kernel
from vllm.config import VllmConfig, set_current_vllm_config

N, K, DEVICE = 32320, 5120, "cuda"


def main():
    torch.cuda.set_device(0)
    gen = torch.Generator(device=DEVICE).manual_seed(28)
    bytes_ = lambda *shape, low=0, high=256: torch.randint(low, high, shape, generator=gen, device=DEVICE, dtype=torch.uint8)
    with set_current_vllm_config(VllmConfig()):
        kernel = drafter_mxfp4_lm_head_pp256_kernel(N, K, block_N=64, block_K=128, threads=256)
        weight = bytes_(N, K // 2)
        scales = bytes_(N // 64, K // 128, 64 * 4, low=124, high=131).view(torch.uint32)
        for rows in (130, 160, 240, 256, 480):
            x = bytes_(rows, K, low=0, high=0x7F).view(torch.float8_e4m3fn)  # no NaN
            x_scales = bytes_(rows, K // 128 * 4, low=112, high=119).view(torch.uint32)
            out = torch.empty((rows, N), dtype=torch.bfloat16, device=DEVICE)
            kernel(x, x_scales, weight, scales, out)
            torch.cuda.synchronize()
            print(rows, bool(out.isfinite().all()), flush=True)


main()
