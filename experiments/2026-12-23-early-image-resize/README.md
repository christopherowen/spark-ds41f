# Resize images as they are decoded

**Status: not built, not run in the server.** Base commit: `c3c070846af` (`exp/2026-12-22-candidate-88-performance`). CPU code in the API server only: vLLM patch `0048` and `packages/spark_ds41/spark_ds41/image_fit.py`. No kernel, model or recipe setting changes.

**One variable:** when an image takes the model's own resize. Today that is in the model's preprocessor, after the whole request is loaded. Here it is right after each image is decoded.

## Why

DeepSeek-V4.1 resamples every image to at most 1,024 tokens. A 3024 x 1964 screenshot becomes 1610 x 1050. Until that step the API server holds each image at its source size, and vLLM counts that size against `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES` (715,827,880 bytes, 683 MiB, for a whole request).

A chat resends its earlier screenshots every turn, so a long one ends in `400 Request decoded media exceeds VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES` although the recipe allows 67 images. Sending it again fails the same way.

## Change

- `load_image`'s size arithmetic and resample move into `fit_size` and `fit_image`, unchanged. `load_image` and the loader both call them, so there is one copy of the logic.
- The loader shrinks an image right after decoding it and counts the size it keeps. The full size is reserved while the image decodes.
- The settings come from the served checkpoint's `vision_config`.
- An image the model would enlarge or keep is not touched. The model still enlarges small ones itself.
- The image's hash is unchanged, so existing prefix-cache entries still match.

An image is also left alone when a second pass would change its size, which would give the model other pixels. That is limited to extreme shapes, such as a strip thousands of pixels long and a few wide.

## Checks

These ran on a Mac with Pillow 13.0.0, the version in the image, on the pinned vLLM files with the series applied. `torch` and `numpy` were stand-ins, so the comparison stops at the resized pixels, the last step before the patches are cut.

- `packages/spark_ds41/tests/multimodal/test_image_fit.py`: 14 of 14 pass. Four deliberate faults (another filter, counting the full size, a changed hash, one parser not passing the setting) each fail it.
- vLLM's own limit and budget tests from `tests/multimodal/media/test_image.py`, 9 of them: the same results with and without the patch. 8 pass, and the ninth is the one `config/release-tests.json` already skips.
- The host test suite: 1,186 tests, no failures.
- `fit_size` against the original `load_image` on 150,000 random shapes: no difference.
- One request of 67 different PNG screenshots through `MediaConnector` and its eight loader threads:

| Screenshots | Resize | Request limit | Loaded | Counted | Peak process memory |
|---|---|---:|---:|---:|---:|
| 3024 x 1964 | today | 683 MiB | 30 | 680 MiB | 967 MiB |
| 3024 x 1964 | early | 683 MiB | 67 | 432 MiB | 884 MiB |
| 3456 x 2234 | early | 683 MiB | 67 | 436 MiB | 1,049 MiB |
| 3024 x 1964 | today | 1,536 MiB | 67 | 1,518 MiB | 1,763 MiB |

The last row is the alternative, raising the limit.

## Not covered

vLLM's `decisions` endpoint builds its own image loader and still counts the source size.

## To run

The lock leaves vLLM's patch head and tree empty until the series is replayed:

```bash
bin/spark --cluster-config experiments/2026-12-23-early-image-resize/tp4.json build prepare --lock
```

In the built image:

```bash
python3 -m pytest packages/spark_ds41/tests/multimodal/test_image_fit.py packages/spark_ds41/tests/multimodal/test_prefix_cache_fastpath.py
```

On the cluster, send the same requests to candidate-88 and to this build:

- Up to 30 screenshots at temperature 0: the answers must be identical.
- 67 different 3024 x 1964 screenshots: candidate-88 returns the 400, this build answers.

**Pass:** both hold, and the image tests pass in the built image.
