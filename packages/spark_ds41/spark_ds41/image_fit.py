# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1's own image resize, applied as each image is decoded.

The model resamples every image to at most `max_image_tokens` before it builds the
prompt. Until then the API server held each image at its source size and counted that
against `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES`, so a chat with a few dozen Retina
screenshots was refused. The loader now takes the same step first. The size arithmetic
and the filter are the model's functions, and its later pass leaves the result alone.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from PIL import Image


@dataclass(frozen=True)
class ImageFit:
    """The settings `load_image` resizes with."""

    patch_size: int
    downsample_ratio: int
    max_n_token: int
    min_pixels: int
    max_wh_ratio: float | None

    def shrink(self, image: Image.Image) -> Image.Image:
        """Resample an RGB image the model would shrink; return any other unchanged."""
        from vllm.models.deepseek_v41.common.mm_preprocess import fit_image, fit_size

        settings = asdict(self)
        width, height = fit_size(*image.size, **settings)[:2]
        if not 0 < width * height < image.width * image.height:
            return image
        # The model fits what it is given, so its second pass has to be a no-op.
        if fit_size(width, height, **settings)[:2] != (width, height):
            return image
        return fit_image(image, width, height, self.max_wh_ratio)


def image_fit(hf_config: Any) -> ImageFit | None:
    """The served model's fit, or None when it is not DeepSeek-V4.1 with vision."""
    if getattr(hf_config, "model_type", None) != "deepseek_v41":
        return None
    if not getattr(hf_config, "vision_n_layers", 0):
        return None
    return ImageFit(
        patch_size=hf_config.vision_patch_size,
        downsample_ratio=hf_config.vision_downsample_ratio,
        max_n_token=hf_config.vision_max_n_token,
        min_pixels=hf_config.vision_min_pixels,
        max_wh_ratio=hf_config.vision_max_wh_ratio,
    )
