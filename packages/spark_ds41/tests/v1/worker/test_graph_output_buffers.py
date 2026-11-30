# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify DeepSeek-V4.1 models expose persistent CUDA graph output buffers and
the model graph manager adopts declared buffers without redundant copies."""

from types import SimpleNamespace

import torch

from spark_ds41.model.model import DeepseekV41LLMForCausalLM
from spark_ds41.model.vl_model import DeepseekV41ForCausalLM


def test_ds41_models_expose_get_graph_output_buffers():
    inner_h = torch.zeros(16, 8, dtype=torch.bfloat16)
    inner_aux = [torch.zeros(16, 8, dtype=torch.bfloat16)]
    lm = DeepseekV41LLMForCausalLM.__new__(DeepseekV41LLMForCausalLM)
    torch.nn.Module.__init__(lm)
    lm._modules["model"] = SimpleNamespace(_graph_outputs=(inner_h, inner_aux))  # type: ignore[assignment]
    h, aux = lm.get_graph_output_buffers()
    assert h is inner_h and aux == inner_aux

    vl = DeepseekV41ForCausalLM.__new__(DeepseekV41ForCausalLM)
    torch.nn.Module.__init__(vl)
    vl._modules["language_model"] = lm
    vh, vaux = vl.get_graph_output_buffers()
    assert vh is inner_h and vaux == inner_aux


def test_declared_buffer_is_adopted_when_it_fits():
    from vllm.v1.worker.gpu.cudagraph_utils import _output_buffer

    declared = torch.zeros(8, 4, dtype=torch.bfloat16)
    output = torch.ones(6, 4, dtype=torch.bfloat16)
    assert _output_buffer(declared, output) is declared
    for other in (
        torch.zeros(5, 4, dtype=torch.bfloat16),  # too few rows
        torch.zeros(8, 3, dtype=torch.bfloat16),  # another width
        torch.zeros(8, 4, dtype=torch.float32),  # another dtype
    ):
        buffer = _output_buffer(other, output)
        assert buffer is not other and buffer.shape == output.shape
    assert _output_buffer(None, output).shape == output.shape


def test_output_written_in_place_is_not_copied():
    from vllm.v1.worker.gpu.cudagraph_utils import _store_output

    buffer = torch.zeros(8, 4)
    in_place = buffer[:6]
    in_place.fill_(3.0)
    _store_output(buffer, in_place, 6)
    assert (buffer[:6] == 3.0).all() and (buffer[6:] == 0).all()
    fresh = torch.full((6, 4), 5.0)
    _store_output(buffer, fresh, 6)
    assert (buffer[:6] == 5.0).all() and (buffer[6:] == 0).all()
    # A view at the buffer's start with other strides is still copied.
    column_major = torch.full((4, 6), 7.0).t()
    _store_output(buffer, column_major, 6)
    assert (buffer[:6] == 7.0).all()
