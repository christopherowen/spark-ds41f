# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DS4.1 image path's row copies against the torch they replace, bit for bit:
the span (delimiter rows at their roles, aligner rows at the IMAGE slots) and the
spans' merge into the text embeddings at the host mask's slots."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

if not (
    current_platform.is_cuda() and current_platform.is_device_capability_family(120)
):
    pytest.skip("TileLang V4.1 kernels target SM120/SM121", allow_module_level=True)

pytest.importorskip("tilelang")

from spark_ds41.model.vl_model import (  # noqa: E402
    DeepseekV41ForCausalLM,
)
from vllm.models.deepseek_v41.common.mm_preprocess import (  # noqa: E402
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
    image_token_types,
)

DEVICE = torch.device("cuda")
HIDDEN = 5120


def _bits(x):
    return x.view(torch.int16)


def _model(gen):
    """The class's image-path state: the learned delimiters (FP32) and their table."""
    vectors = [torch.randn(HIDDEN, generator=gen, device=DEVICE) for _ in range(3)]
    model = SimpleNamespace(
        image_start=vectors[0],
        image_end=vectors[1],
        image_newline=vectors[2],
        _DELIMITERS=DeepseekV41ForCausalLM._DELIMITERS,
    )
    model._image_delimiters = torch.stack([v.to(torch.bfloat16) for v in vectors])
    return model


def _torch_span(model, image_embeds, types):
    """The torch span builder the row copies replace."""
    types = types.to(image_embeds.device)
    span = image_embeds.new_empty(types.numel(), image_embeds.shape[-1])
    dtype = image_embeds.dtype
    span[types == IMAGE_START] = model.image_start.to(dtype)
    span[types == IMAGE_END] = model.image_end.to(dtype)
    span[types == IMAGE_NEW_LINE] = model.image_newline.to(dtype)
    span[types == IMAGE] = image_embeds
    return span


@pytest.mark.parametrize("grid", [(1, 1), (3, 5), (27, 27), (16, 48)])
def test_image_span_matches_masked_assignments(grid):
    gen = torch.Generator(device=DEVICE).manual_seed(grid[0] * 97 + grid[1])
    model = _model(gen)
    types = image_token_types(*grid)
    image_embeds = torch.randn(
        grid[0] * grid[1], HIDDEN, generator=gen, device=DEVICE
    ).to(torch.bfloat16)
    image_embeds[0, :3] = torch.tensor([float("nan"), float("inf"), -float("inf")])
    ours = DeepseekV41ForCausalLM._build_image_span(model, image_embeds, types)
    expected = _torch_span(model, image_embeds, types)
    assert ours.shape == expected.shape
    assert torch.equal(_bits(ours), _bits(expected))


def test_image_span_refuses_device_roles_and_miscounts():
    gen = torch.Generator(device=DEVICE).manual_seed(5)
    model = _model(gen)
    types = image_token_types(2, 3)
    embeds = torch.zeros(6, HIDDEN, dtype=torch.bfloat16, device=DEVICE)
    with pytest.raises(ValueError, match="host data"):
        DeepseekV41ForCausalLM._build_image_span(model, embeds, types.to(DEVICE))
    with pytest.raises(ValueError, match="image slots"):
        DeepseekV41ForCausalLM._build_image_span(model, embeds[:5], types)


@pytest.mark.parametrize("tokens", [17, 4096])
def test_merge_matches_index_put(tokens):
    """Two spans (one cut short, as a prefill chunk cuts an image) scattered at the
    host mask's slots, against torch's index_put of the flattened spans."""
    gen = torch.Generator(device=DEVICE).manual_seed(tokens)
    text = torch.randn(tokens, HIDDEN, generator=gen, device=DEVICE).to(torch.bfloat16)
    mask = torch.zeros(tokens, dtype=torch.bool, pin_memory=True)
    slots = torch.randperm(tokens, generator=torch.Generator().manual_seed(tokens))
    count = min(tokens - 1, 600)
    mask[slots[:count]] = True
    spans = [
        torch.randn(n, HIDDEN, generator=gen, device=DEVICE).to(torch.bfloat16)
        for n in (count // 3, count - count // 3)
    ]
    expected = text.clone()
    expected[mask.to(DEVICE)] = torch.cat(spans)
    model = SimpleNamespace(
        _embed_text_input_ids=lambda ids, embed, is_multimodal: text.clone(),
        get_language_model=lambda: SimpleNamespace(embed_input_ids=None),
    )
    ours = DeepseekV41ForCausalLM.embed_input_ids(
        model,
        torch.zeros(tokens, dtype=torch.int32, device=DEVICE),
        spans,
        is_multimodal=mask,
    )
    assert torch.equal(_bits(ours), _bits(expected))
    with pytest.raises(ValueError, match="placeholders"):
        DeepseekV41ForCausalLM.embed_input_ids(
            model,
            torch.zeros(tokens, dtype=torch.int32, device=DEVICE),
            spans[:1],
            is_multimodal=mask,
        )


def test_process_image_input_normalizes_uint8_patches():
    """Raw uint8 patches emitted under mm_device_do_normalize=True must be
    rescaled to [-1, 1] before entering the TileLang ViT, matching CPU BF16
    normalization within 1 BF16 ULP, while already-normalized BF16 patches pass
    through unchanged."""
    captured: list[torch.Tensor] = []

    def fake_encode(_vision, _aligner, patches, vit_grid):
        captured.append(patches.detach().clone())
        n = int(vit_grid[0][0]) * int(vit_grid[0][1])
        return [torch.zeros((n, HIDDEN), dtype=patches.dtype, device=patches.device)]

    model = SimpleNamespace(
        use_data_parallel=False,
        vision=None,
        aligner=SimpleNamespace(w1=SimpleNamespace(weight=torch.empty(1, dtype=torch.bfloat16))),
        _encode_images=fake_encode,
        _build_image_span=lambda embeds, _types: embeds,
    )
    raw_u8 = torch.arange(256, dtype=torch.uint8, device=DEVICE).reshape(1, 1, 16, 16)
    img_u8 = SimpleNamespace(
        patches=raw_u8,
        vit_grid=torch.tensor([[1, 1]], dtype=torch.int64),
        llm_grid=torch.tensor([[1, 1]], dtype=torch.int64),
        types=image_token_types(1, 1),
    )
    DeepseekV41ForCausalLM._process_image_input(model, img_u8)
    got_u8 = captured[-1]
    assert got_u8.dtype == torch.bfloat16
    expected = ((raw_u8.to(torch.float32) / 255.0 - 0.5) / 0.5).to(torch.bfloat16)
    assert float(got_u8.min()) == -1.0 and float(got_u8.max()) == 1.0
    assert (got_u8.float() - expected.float()).abs().max().item() <= 1e-4

    img_bf16 = SimpleNamespace(
        patches=expected.clone(),
        vit_grid=img_u8.vit_grid,
        llm_grid=img_u8.llm_grid,
        types=img_u8.types,
    )
    DeepseekV41ForCausalLM._process_image_input(model, img_bf16)
    assert torch.equal(_bits(captured[-1]), _bits(expected))

