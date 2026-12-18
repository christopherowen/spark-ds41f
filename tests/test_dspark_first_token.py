# SPDX-License-Identifier: Apache-2.0
"""Enumerate the first-step coupling without a GPU or a sampling tolerance."""

import math
import unittest


def couple(p, q):
    output = [0.0] * len(p)
    accept = 0.0
    for x, mass in enumerate(q):
        if not mass:
            continue
        hit = min(p[x] / mass, 1.0)
        output[x] += mass * hit
        accept += mass * hit
        if hit == 1.0:
            continue
        # The packet masks x and the other proposal token y. Only y can
        # need a corrected score among the masked entries on rejection.
        y = 1 - x
        weights = list(p)
        weights[x] = weights[y] = 0.0
        if mass == 1.0:
            weights[y] = p[y]
        elif p[y] > q[y]:
            delta = math.log1p(-mass) - math.log(p[y])
            weights[y] = p[y] * -math.expm1(delta)
        total = sum(weights)
        for i, w in enumerate(weights):
            output[i] += mass * (1 - hit) * w / total
    return output, accept


class FirstTokenTest(unittest.TestCase):
    def test_first_token_marginal(self):
        for a in range(17):
            for b in range(17 - a):
                p = [a / 16, b / 16, (16 - a - b) / 16]
                for k in range(8, 17):
                    q = [k / 16, 1 - k / 16, 0.0]
                    observed, hit = couple(p, q)
                    for actual, expected in zip(observed, p):
                        self.assertAlmostEqual(actual, expected)
                    self.assertAlmostEqual(hit, sum(map(min, p, q)))

    def test_top_two_can_help_or_hurt(self):
        q = [0.75, 0.25, 0.0]
        self.assertAlmostEqual(couple([0.6, 0.4, 0.0], q)[1], 0.85)
        self.assertAlmostEqual(couple([1.0, 0.0, 0.0], q)[1], 0.75)


if __name__ == "__main__":
    unittest.main()
