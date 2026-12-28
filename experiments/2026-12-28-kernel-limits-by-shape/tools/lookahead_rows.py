"""The top-k of the next layer's guessed experts, by rows: a barrier at each of eight stages against shuffles inside a warp. `lookahead_rows.py`

Half of the cases have logits rounded to quarters, so that many scores are equal and the lower index has to win in both.
"""
import torch

from ab import bytes_in, compare, copies
from base import load, sources
from spark_ds41.tilelang import expert_offload as new
from vllm.config import VllmConfig, set_current_vllm_config

EXPERTS, DEVICE = 384, "cuda"


def main():
    gen = torch.Generator(device=DEVICE).manual_seed(28)
    old = load("expert_offload")
    with set_current_vllm_config(VllmConfig()):
        for top_k in (6, 8):
            kernels = {"base": old.router_lookahead_topk_kernel("bfloat16", top_k), "new": new.router_lookahead_topk_kernel("bfloat16", top_k)}
            print("router_lookahead_topk", top_k, sources(kernels), flush=True)
            for rows in (1, 6, 12, 48, 128):
                for ties in (False, True):
                    logits = torch.randn((rows, EXPERTS), generator=gen, device=DEVICE) * 3
                    logits = ((logits * 4).round() / 4 if ties else logits).bfloat16()
                    bias = torch.zeros(EXPERTS, device=DEVICE) if ties else torch.randn(EXPERTS, generator=gen, device=DEVICE) / 10
                    sets = copies([logits, bias, torch.empty((rows, top_k), dtype=torch.int32, device=DEVICE)])
                    run = lambda kernel: lambda i: kernel(*sets[i], 1)
                    compare({k: run(v) for k, v in kernels.items()}, "base", lambda i: [sets[i][2]], count=len(sets), each=bytes_in(sets[0]), served=lambda i: sets[i][0].copy_(logits),
                            note=dict(kernel="router_lookahead_topk", top_k=top_k, rows=rows, ties=ties))


main()
