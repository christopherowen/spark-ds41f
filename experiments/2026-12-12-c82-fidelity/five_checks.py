"""CPU-only control checks inside the pinned r20 container."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spark_five as five
from spark_five_rank import best, select


class Five(unittest.TestCase):
    def test_signed_ranking_and_ties(self):
        for x in (torch.tensor([[-2., -1., 0., -0., 0., -torch.inf, 1., 1.00001]]),
                  torch.randn(4, 4096, generator=torch.Generator().manual_seed(7))):
            for n in (1, 3, 5):
                expected = x.argsort(dim=1, descending=True, stable=True)[:, :n].sort().values
                self.assertTrue(torch.equal(best(x, n)[1], expected))

    def test_default_bf16_does_not_narrow_the_pinned_group(self):
        default = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            x = torch.zeros(1, 16, dtype=torch.float32)
            _, pool, counts = select(x, torch.tensor([16]), 1, publish=True)
            self.assertEqual(pool[0, :2].tolist(), [0, 1])
            self.assertEqual(counts.item(), 16)
        finally:
            torch.set_default_dtype(default)

    def test_newest_block_and_reindex(self):
        lengths = torch.tensor([0, 7, 512, 16384, 16385, 19321, 32768], dtype=torch.int32)
        width = 32768
        x = torch.arange(width).float().remainder(47).expand(len(lengths), -1).clone()
        y = x.flip(-1)
        x.masked_fill_(torch.arange(width) >= lengths[:, None], -torch.inf)
        y.masked_fill_(torch.arange(width) >= lengths[:, None], -torch.inf)
        plain, _, _ = select(x, lengths, 512)
        src, pool, counts = select(x, lengths, 512, publish=True)
        positions = (pool.long().clamp_min(0)[:, :, None] * 8 + torch.arange(8)).flatten(1)
        cand = y.gather(1, positions)
        cand.masked_fill_(torch.arange(cand.shape[1]) >= counts[:, None], -torch.inf)
        consumer, _, _ = select(cand, counts, 512, candidates=pool)

        for i, size in enumerate(lengths.tolist()):
            def chosen(row, ids):
                return sorted(sorted(ids, key=lambda j: -row[j].item())[:512])
            blocks = list(range((size + 7) // 8))
            if len(blocks) > 2048:
                blocks = sorted(sorted(blocks[:-1], key=lambda j: -x[i, 8*j:8*j+8].max().item())[:2047]
                                + blocks[-1:])
            self.assertEqual(pool[i].tolist(), blocks + [-1] * (2048 - len(blocks)))
            ids = [8*b+j for b in blocks for j in range(8) if 8*b+j < size]
            self.assertEqual(counts[i].item(), len(ids))
            for actual, expected in ((plain[i], chosen(x[i], range(size))),
                                     (src[i], chosen(x[i], ids)), (consumer[i], chosen(y[i], ids))):
                self.assertEqual(actual.tolist(), expected + [-1] * (512 - len(expected)))

    def test_full_moe_handoff_keeps_low_bits(self):
        class Layer:
            n_routed_experts = 384

            def forward(self, x, *, fail=False):
                if not fail:
                    five.keep_sum(x)
                return x.bfloat16()
        five.carry_moe(Layer)
        layer = Layer()
        x = torch.tensor([1 + 2**-10])
        with self.assertRaises(RuntimeError):
            layer.forward(x, fail=True)
        self.assertTrue(torch.equal(layer.forward(x), x))
        layer.n_routed_experts = 128
        self.assertFalse(torch.equal(layer.forward(x, fail=True), x))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
