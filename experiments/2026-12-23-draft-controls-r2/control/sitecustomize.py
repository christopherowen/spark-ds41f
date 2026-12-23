"""Put candidate-88 r6's cutoff back into this experiment's image, and nothing else.

Loaded through PYTHONPATH by control/tp4.json and correction/tp4.json. r6 cut every step below the smaller of
0.2 and 2c/(1+3c), c being the price of a row, whatever the step was earning; a step
that also prefilled took the break-even of a whole row, up to 0.25, where that was
higher. No request's confidences are corrected, unless DRAFT_CONTROL_CORRECTS is set:
that is the correction arm, r6's cutoff on corrected confidences.
"""

import importlib.abc
import importlib.util
import os
import sys

TARGET = "spark_ds41.spec_decode.adaptive_verification"


def restore_r6_cutoff(module, correct=False):
    manager = module.AdaptiveVerificationManager
    break_even, get_num_tokens = manager._break_even_cutoff, manager.get_num_tokens

    def r6_cutoff(self, tokens_per_cost, rows, *, num_requests, one_stream):
        price = self._calibrated_row_cost(num_reqs=num_requests)
        cutoff = min(0.2, 2.0 * price / (1.0 + 3.0 * price))
        if num_requests < self._r6_step_requests:
            cutoff = max(
                cutoff,
                break_even(
                    self,
                    tokens_per_cost,
                    rows,
                    num_requests=num_requests,
                    one_stream=one_stream,
                ),
            )
        return cutoff

    def counted(self, num_tokens_per_req, draft_tokens):
        self._r6_step_requests = len(num_tokens_per_req)
        return get_num_tokens(self, num_tokens_per_req, draft_tokens)

    module.DEAD_ROW_SAVING = 1.0
    manager._break_even_cutoff = r6_cutoff
    manager.get_num_tokens = counted
    if not correct:
        module.RequestCalibration.observe = lambda self, *args: None
    module.logger.info(
        "Draft cutoff: candidate-88 r6's (experiment arm), requests corrected: %s", correct
    )


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != TARGET:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        load = spec.loader.exec_module

        def exec_module(module):
            load(module)
            restore_r6_cutoff(module, os.environ.get("DRAFT_CONTROL_CORRECTS") == "1")

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _Finder())
