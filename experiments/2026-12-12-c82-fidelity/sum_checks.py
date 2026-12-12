"""Device-independent checks of the TP4 arithmetic diagnostic, run inside r20."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spark_tp4_sums as sums


class PrecisionChecks(unittest.TestCase):
    def test_masked_routes_and_slot_order(self):
        # The invalid position is mapped to a NaN row, which must not escape.
        for dtype in (torch.float32, torch.bfloat16):
            y = torch.tensor([[float("nan")], [2**25], [-2**25], [1]], dtype=dtype)
            pos = torch.tensor([[1, 2, 3, -1, -1, -1],
                                [1, 3, 2, -1, -1, -1],
                                [-1, -1, -1, -1, -1, -1]], dtype=torch.int32)
            shared = torch.tensor([[1.], [1.], [2.]], dtype=dtype)
            got = sums.sum_routes(y, pos, shared)
            self.assertEqual(got.dtype, torch.float32)
            self.assertEqual(got.tolist(), [[2.], [1.], [2.]])
            for i in range(len(pos)):
                self.assertTrue(torch.equal(got[i:i+1], sums.sum_routes(y, pos[i:i+1], shared[i:i+1])))

    def test_sp_sums_all_ranks_before_cast_and_pads(self):
        rows = torch.zeros(4, 5, 5120)
        rows[0].fill_(1 + 2**-10)
        rows[1].fill_(-1)
        rows[2, :, 1] = torch.arange(5)
        rows[3, :, 2] = torch.arange(5)
        expected = torch.nn.functional.pad(rows.double().sum(0).bfloat16(), (0, 0, 0, 3))
        self.assertNotEqual(float(expected[0, 0]), 0.)
        for rank in range(4):
            for deferred in (False, True):
                events = []

                def project(lo, hi, out):
                    self.assertEqual((lo, hi), (0, 5))
                    self.assertEqual(out.dtype, torch.float32)
                    events.append("project")
                    out.copy_(rows[rank])

                def reduce(partial):
                    self.assertTrue(torch.equal(partial, rows[rank]))
                    events.append("sum")
                    return rows.sum(0)

                def local_slice(x):
                    self.assertEqual(x.dtype, torch.bfloat16)
                    return torch.nn.functional.pad(x, (0, 0, 0, 3)).chunk(4)[rank]

                sp = SimpleNamespace(num_tokens=5, padded_rows=8, world_size=4,
                                     local_slice=local_slice, unreduced=deferred)
                got = sums.distribute(sp, project, 5, 8, (5120,), torch.bfloat16, "cpu",
                                      lambda: events.append("prefetch"), torch,
                                      SimpleNamespace(all_reduce=reduce))
                self.assertEqual(events, ["project", "prefetch", "sum"])
                if deferred:
                    self.assertFalse(got[1:].count_nonzero().item())
                    got = got[0]
                self.assertTrue(torch.equal(expected.chunk(4)[rank], got))

    def test_wide_down_keeps_gate_scratch_and_input(self):
        class Plan:
            num_experts = 384
            topk = 6

            def _kernels_for(self, n):
                return None, None, lambda values, out: out.copy_(values)

            def run_routed(self, x):
                _, _, down = self._kernels_for(len(x))
                buf = torch.empty_like(x, dtype=torch.bfloat16)
                down(x, buf)
                return None, None, buf

            def kernels(self):
                raise AssertionError

        plan = Plan()
        x = torch.tensor([[1.0 + 2**-10]])
        self.assertFalse(torch.equal(plan.run_routed(x)[2].float(), x))
        sums.routed_projection(Plan, torch)
        self.assertTrue(torch.equal(plan.run_routed(x)[2], x))
        self.assertNotIn("_kernels_for", vars(plan))


if __name__ == "__main__":
    unittest.main()
