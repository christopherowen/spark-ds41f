# SPDX-License-Identifier: Apache-2.0
"""Verify DeepSeek-V4.1 models expose persistent CUDA graph output buffers."""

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
