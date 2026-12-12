"""Smoke-test the installed r12 instrumentation and its rank comparison on CPU."""
from io import StringIO
import os
from types import SimpleNamespace as NS

import numpy as np
import torch

from compare import compare
from screen import ARMS, layout, WIDTH
from spark_dead_probe import record
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from spark_ds41.spec_decode.adaptive_verification import AdaptiveVerificationManager

assert GPUModelRunner.sample.__name__ == "trace"
assert AdaptiveVerificationManager.get_num_tokens.__code__.co_filename == "<host-filter-off>"
assert os.environ["SPARK_DEAD_ARM"] == "device"


def trace(token):
    trace = StringIO()
    runner = NS(
        _probe_out=trace, _probe_step=0, _probe_path="_verify_from_shards",
        _dead_row_cut=torch.tensor([1, 0]),
        adaptive_verification=NS(probe_tau=.2),
        copy_drafter=NS(int_state=torch.tensor([[0, 0], [1, 3]])),
    )
    batch = NS(
        num_reqs=2, idx_mapping=torch.tensor([1, 0]), cu_num_logits=torch.tensor([0,4,6]),
        input_ids=torch.tensor([1, 2, token, 3, 4, 5]), num_tokens=6,
        positions=torch.arange(6), has_prefill=False,
    )
    result = NS(sampled_token_ids=torch.tensor([[3,4], [5,-1]]))
    record(runner, batch, result, torch.tensor([2,1]))
    return trace.getvalue()


line = trace(9)
_, totals, _ = compare([[line]] * 3)
assert totals["admitted"] == 4 and totals["pruned"] == 3
assert totals["committed"] == 3 and totals["copy_accepted"] == 1
for different in ([], [trace(8)]):
    try:
        compare([[line], [line], different])
    except ValueError:
        pass
    else:
        raise AssertionError("missed a rank mismatch")
print("hook, positive/negative trace controls passed")
