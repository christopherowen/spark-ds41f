"""Launches the vocabulary, sampled and drafter chains at the shapes we serve, for `pairs` to compare and time their kernels: `python3 -m heads` with PAIRS_* set.

Shards of four Sparks (32,320 columns) and of one Spark (129,280). Rows: 1 and 6 (one stream), 24, 48 and 96 (4, 8 and 16 streams with six rows each).
Drafter: 1 to 16 requests, five steps. HEADS_COLUMNS, HEADS_PARTS: comma-separated subsets (greedy, sampled, drafter, screened).
"""
import os

import torch

import plain  # noqa: F401  (adds the setting to pairs, which installs itself)
from tests.kernels.quantization.test_deepseek_v41_tilelang_vocab import DEVICE, _head, _packed_layer
from spark_ds41.tilelang import vocab
from vllm.config import VllmConfig, set_current_vllm_config

K, RANK = 5120, 256
PARTS = os.environ.get("HEADS_PARTS", "greedy,sampled,drafter,screened").split(",")


def main():
    torch.cuda.set_device(0)
    torch.manual_seed(28)
    for n in map(int, os.environ.get("HEADS_COLUMNS", "32320,129280").split(",")):
        head_weight = _head(n, K, seed=1)
        head, markov = _packed_layer(head_weight), _packed_layer((torch.randn(n, RANK, device=DEVICE) * 0.35).bfloat16())
        markov.tilelang_markov_head = True
        vocab.prepare_packed_head(head, torch.bfloat16)
        vocab.prepare_packed_head(markov, torch.bfloat16)
        assert vocab.prepare_drafter_accelerated_heads(head, markov)
        size, start = n - 37, 0 if n == 129280 else n
        # Rows that point at one column, as real ones do, so that few tiles stay open.
        hidden = lambda rows: (torch.randn(rows, K, device=DEVICE) * 0.2 + 40 * head_weight[torch.randint(0, size, (rows,), device=DEVICE)].clamp(-1, 1).float()).bfloat16()
        for rows in (1, 6, 24, 48, 96):
            x = hidden(rows)
            if "greedy" in PARTS:
                cut = torch.where(torch.arange(rows, device=DEVICE) % 6 == 5, 3, -1).to(torch.int32)
                vocab.project_head_greedy_pairs(head, x, vocab=size, vocab_start=start)
                vocab.project_head_greedy_pairs(head, x, vocab=size, vocab_start=start, cut_cols=cut, top_k=4)
            if "sampled" in PARTS:
                requests = -(-rows // 6)
                vocab.project_head_coupled_pairs(
                    head, x, vocab=size, vocab_start=start,
                    expanded_idx_mapping=torch.arange(rows, device=DEVICE) // 6, temperature=torch.tensor([0.0, 0.7] * requests, device=DEVICE)[-requests:],
                    seeds=torch.arange(requests, device=DEVICE) + 11, pos=torch.arange(rows, device=DEVICE) + 100)
            print(n, "head", rows, flush=True)
        for rows in (1, 4, 8, 16):
            embed = (torch.randn(rows, RANK, device=DEVICE) * 0.4).bfloat16()
            steps = hidden(rows * 5).contiguous()
            if "drafter" in PARTS:
                base = vocab.drafter_mxfp4_project_base(markov, steps).view(rows, 5, n)
                for step in range(5):
                    vocab.drafter_mxfp8_markov_rescore_greedy_pairs(head, markov, embed, steps.view(rows, 5, K)[:, step], base[:, step], vocab=size, vocab_start=start,
                                                                    top2=True, reverse=bool(step & 1))
            if "screened" in PARTS:
                x = steps[:rows].contiguous()
                upper, norm = vocab.screen_head_base(head, x, vocab=size)
                vocab.project_head_screened_markov_greedy_pairs(head, markov, x[:1], upper[:1], norm[:1], embed[:1], vocab=size, vocab_start=start, top2=True)
                logits = vocab.project_head(head, x)
                vocab.project_head_markov_greedy_pairs(markov, embed, logits, vocab=size, vocab_start=start, top2=True)
            print(n, "drafter", rows, flush=True)
        del head, markov, head_weight
        torch.cuda.empty_cache()


with set_current_vllm_config(VllmConfig()):
    main()
