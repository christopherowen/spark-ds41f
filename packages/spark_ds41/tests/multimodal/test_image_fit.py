# SPDX-License-Identifier: Apache-2.0
"""The loader's early resize: same model input, same cache key, less memory counted."""

import os
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

import vllm.envs as envs
from spark_ds41.image_fit import ImageFit, image_fit
from vllm.models.deepseek_v41.common.mm_preprocess import fit_size, load_image
from vllm.multimodal.hasher import MultiModalHasher
from vllm.multimodal.media.base import MediaDecodedBudget
from vllm.multimodal.media.image import (
    _VALIDATED_IMAGE_META_CACHE,
    ImageMediaIO,
    _LazyPILImage,
)

# The DeepSeek-V4.1-Flash checkpoint's vision_config.
SETTINGS = dict(
    patch_size=14, downsample_ratio=3, max_n_token=1024, min_pixels=295936, max_wh_ratio=None
)
FIT = ImageFit(**SETTINGS)
RETINA = (3024, 1964)


@pytest.fixture(autouse=True)
def _cold_metadata_cache():
    _VALIDATED_IMAGE_META_CACHE.clear()
    yield
    _VALIDATED_IMAGE_META_CACHE.clear()


def _encoded(size, mode="RGB", fmt="PNG", **save):
    """Blocky noise: hard edges like text, and quick to encode."""
    small = (max(1, size[0] // 4), max(1, size[1] // 4))
    raw = os.urandom(small[0] * small[1] * len(mode))
    image = Image.frombytes(mode, small, raw).resize(size, Image.Resampling.NEAREST)
    buffer = BytesIO()
    image.save(buffer, fmt, **save)
    return buffer.getvalue()


def _kept_bytes(size):
    width, height = fit_size(*size, **SETTINGS)[:2]
    return width * height * 4


def _assert_same_model_input(data):
    plain = ImageMediaIO().load_bytes(data)
    _VALIDATED_IMAGE_META_CACHE.clear()
    early = ImageMediaIO(image_fit=FIT).load_bytes(data)
    want = load_image(plain.media, **SETTINGS)
    got = load_image(early.media, **SETTINGS)
    assert want[1:] == got[1:]
    assert torch.equal(want[0], got[0])
    hashes = [MultiModalHasher.hash_kwargs("sha256", image=x) for x in (plain, early)]
    assert hashes[0] == hashes[1]
    return plain, early


@pytest.mark.parametrize(
    ("size", "mode", "fmt"),
    [
        (RETINA, "RGB", "PNG"),
        ((2560, 1440), "RGBA", "PNG"),
        ((1290, 2796), "RGB", "JPEG"),
        ((5000, 900), "L", "PNG"),
        ((3001, 1177), "RGB", "WEBP"),
    ],
)
def test_a_shrunk_image_gives_the_model_the_same_patches_and_hash(size, mode, fmt):
    plain, early = _assert_same_model_input(_encoded(size, mode, fmt))
    assert plain.media.size == size
    assert early.media.size == fit_size(*size, **SETTINGS)[:2]


def test_an_image_over_the_pixel_limit_or_rotated_by_exif_is_unchanged_for_the_model(
    monkeypatch,
):
    exif = Image.Exif()
    exif[Image.ExifTags.Base.Orientation] = 6
    exif[Image.ExifTags.Base.ImageID] = "screenshot-1"
    _assert_same_model_input(_encoded((2400, 1600), fmt="JPEG", exif=exif))
    monkeypatch.setattr(envs, "VLLM_MAX_IMAGE_PIXELS", 3_000_000)
    for fmt in ("PNG", "JPEG"):
        _assert_same_model_input(_encoded(RETINA, fmt=fmt))


@pytest.mark.parametrize("size", [(200, 200), (1280, 800), (2001, 777)])
def test_an_image_the_model_would_not_shrink_is_left_alone(size):
    _, early = _assert_same_model_input(_encoded(size))
    assert early.media.size == size


def test_the_request_is_charged_for_the_size_it_keeps(monkeypatch):
    kept = _kept_bytes(RETINA)
    full = RETINA[0] * RETINA[1] * 4
    assert kept * 3 < full
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", kept * 8)
    images = [_encoded(RETINA) for _ in range(8)]

    # Eight at once, as the connector's loader threads run them.
    budget = MediaDecodedBudget()
    media_io = ImageMediaIO(decoded_budget=budget, image_fit=FIT)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(media_io.load_bytes, images))
    assert (budget.used, budget._reserved) == (kept * 8, 0)
    with pytest.raises(ValueError, match="VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES"):
        media_io.load_bytes(_encoded(RETINA))

    # The next turn sends them again and does not decode them.
    budget = MediaDecodedBudget()
    media_io = ImageMediaIO(decoded_budget=budget, image_fit=FIT)
    again = [media_io.load_bytes(data) for data in images]
    assert budget.used == kept * 8
    assert all(isinstance(item.media, _LazyPILImage) for item in again)
    assert again[0].media.size == fit_size(*RETINA, **SETTINGS)[:2]

    # Without the fit the same request stops at its third image.
    _VALIDATED_IMAGE_META_CACHE.clear()
    media_io = ImageMediaIO(decoded_budget=MediaDecodedBudget())
    with pytest.raises(ValueError, match="VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES"):
        for data in images[:3]:
            media_io.load_bytes(data)


def test_a_broken_image_gives_its_reservation_back():
    budget = MediaDecodedBudget()
    media_io = ImageMediaIO(decoded_budget=budget, image_fit=FIT)
    data = _encoded(RETINA)
    with pytest.raises(ValueError, match="Failed to load image"):
        media_io.load_bytes(data[: len(data) // 2])
    assert (budget.used, budget._reserved) == (0, 0)


def test_only_rgb_pixels_are_resized_early():
    assert ImageMediaIO(image_mode=None, image_fit=FIT).image_fit is None


def _config(**changes):
    vision = {f"vision_{key}": value for key, value in SETTINGS.items()}
    return SimpleNamespace(model_type="deepseek_v41", vision_n_layers=24, **vision | changes)


def test_the_settings_come_from_the_served_checkpoint():
    assert image_fit(_config()) == FIT
    assert image_fit(_config(vision_max_n_token=512)).max_n_token == 512
    assert image_fit(SimpleNamespace(model_type="deepseek_v41", vision_n_layers=0)) is None
    assert image_fit(SimpleNamespace(model_type="qwen4_vl")) is None


def test_both_chat_parsers_hand_the_fit_to_the_loader():
    from vllm.renderers.chat_utils.item_tracker import (
        AsyncMultiModalItemTracker,
        MultiModalItemTracker,
    )

    model_config = SimpleNamespace(
        hf_config=_config(), allowed_local_media_path="", allowed_media_domains=None
    )
    for tracker in (MultiModalItemTracker, AsyncMultiModalItemTracker):
        connector = tracker(model_config).create_parser()._connector
        assert connector._image_io().image_fit == FIT
