# SPDX-License-Identifier: Apache-2.0
"""Sampling settings that kernels read from host memory."""

from collections.abc import Sequence

import torch
from vllm.v1.worker.gpu import buffer_utils


class UvaBackedTensor(buffer_utils.UvaBackedTensor):
    """One buffer more than steps are in flight.

    A step is prepared as soon as the tokens of the step two before it have left. That one's
    drafter, or another rank's sampler, may still read its settings then. What the step three
    before used is done on every rank, because the tokens that left needed it.
    """

    def __init__(self, size: int | Sequence[int], dtype: torch.dtype) -> None:
        super().__init__(size, dtype, buffer_utils._DEFAULT_MAX_CONCURRENCY + 1)
