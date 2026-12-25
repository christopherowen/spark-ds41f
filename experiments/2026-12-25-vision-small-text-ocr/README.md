# Small-text OCR with a larger Vision budget

Offer Vision 4096 as an optional serving profile for dense screenshots. The stock recipe keeps its 1024-token image budget. [Use the profile](REPRODUCE.md#use-vision-4096-on-a-switched-tp4-site)

## Method

One switched TP4 stack with four GB10s, 4 KiB host pages, r10g and the DeepSeek-V4.1-Flash-1214 checkpoint. See [base.json](base.json) for exact revisions. The three arms used the same checkpoint, image and runtime settings. The only changed serving argument was `vision_max_n_token`. Each arm ran 192 single-image requests using six synthetic tables, eight font sizes and four frame sizes. The score is the exact cell match rate across 24 fields per table. [Reproduction commands](REPRODUCE.md)

## Initial accuracy

| Image frame | Fields per budget | 1024 | 2048 | 4096 |
| --- | ---: | ---: | ---: | ---: |
| All | 4608 | 3467 (75.2%) | 3837 (83.3%) | 3969 (86.1%) |
| 4K | 1152 | 591 (51.3%) | 803 (69.7%) | 941 (81.7%) |
| QHD | 1152 | 864 (75.0%) | 994 (86.3%) | 988 (85.8%) |
| Full HD | 1152 | 989 (85.9%) | 1017 (88.3%) | 1017 (88.3%) |
| Cropped table | 1152 | 1023 (88.8%) | 1023 (88.8%) | 1023 (88.8%) |

On the 48 4K images in this sweep, 4096 gained 30.4 percentage points over 1024. Per-image scores improved on 45, tied on 3 and fell on 0. An independent second series is reported below.

## Latency and memory

End-to-end response time uses the same images with no observed other requests in any of the three arms. Samples flagged as overlapping or ambiguous per arm were 3/5/44 for 1024/2048/4096.

| Image frame | Matched images | 1024 median | 2048 median | 4096 median |
| --- | ---: | ---: | ---: | ---: |
| All | 140 | 1.88 s | 2.34 s | 2.38 s |
| 4K | 38 | 2.09 s | 2.90 s | 5.02 s |
| QHD | 28 | 1.91 s | 2.66 s | 3.00 s |
| Full HD | 39 | 1.86 s | 2.05 s | 2.03 s |
| Cropped table | 35 | 1.32 s | 1.32 s | 1.32 s |

Minimum sampled host MemAvailable during each run. This includes OS and workload effects on unified memory. Vision 4096 memory sampling paused for 3 h 54 min. Sampling resumed within half a second of the first scored request after the pause. The table covers the periods with samples.

| GB10 rank | 1024 | 2048 | 4096 |
| --- | ---: | ---: | ---: |
| 0 | 18.0 GiB | 16.4 GiB | 15.1 GiB |
| 1 | 19.8 GiB | 18.1 GiB | 17.5 GiB |
| 2 | 19.3 GiB | 17.6 GiB | 17.0 GiB |
| 3 | 20.0 GiB | 18.4 GiB | 17.7 GiB |

Vision 4096 resumed in the same API process. The arm order was 4096, 2048, 1024. Scope is small-text OCR on synthetic screenshots in Russian and English on this stack.

[Original answer text, per-image scoring and timing](runs/ocr.jsonl) · [Summary data](results.json)

## Independent repeat sweep

The same 192 cases per budget ran in the same order on new r10g API engine processes. All 576 per-image cell-match vectors reproduced exactly. [Engine start times and runtime figures](results.json) identify both sets of three starts. [Initial receipts](runs/ocr.jsonl) and [repeat receipts](runs/ocr-repeat.jsonl) are retained separately.

| Image frame | Repeat 1024 | Repeat 2048 | Repeat 4096 |
| --- | ---: | ---: | ---: |
| All | 75.2% (3467/4608) | 83.3% (3837/4608) | 86.1% (3969/4608) |
| 4K | 51.3% (591/1152) | 69.7% (803/1152) | 81.7% (941/1152) |
| QHD | 75.0% (864/1152) | 86.3% (994/1152) | 85.8% (988/1152) |
| Full HD | 85.9% (989/1152) | 88.3% (1017/1152) | 88.3% (1017/1152) |
| Cropped table | 88.8% (1023/1152) | 88.8% (1023/1152) | 88.8% (1023/1152) |

The 4K gain from 1024 to 4096 was +30.4 percentage points in the initial sweep and +30.4 in the repeat. In the repeat, 4096 won on 45 images, tied on 3 and lost on 0. The mean gain was +30.4 points, with a paired template-bootstrap 95% interval of +29.0 to +32.0 points conditional on these two sweeps. The observed sweep-to-sweep range describes repeatability across these starts.

| Vision budget | Initial 4K accuracy | Repeat 4K accuracy | Initial median 4K response | Repeat median 4K response |
| --- | ---: | ---: | ---: | ---: |
| 1024 | 51.3% (591/1152) | 51.3% (591/1152) | 2.09 s | 2.11 s |
| 2048 | 69.7% (803/1152) | 69.7% (803/1152) | 2.90 s | 2.95 s |
| 4096 | 81.7% (941/1152) | 81.7% (941/1152) | 5.02 s | 4.98 s |

The timing columns use the same 38 4K images with no observed overlapping requests at any budget in either sweep.

Minimum sampled host memory available during the repeat sweep.

| GB10 rank | 1024 | 2048 | 4096 |
| --- | ---: | ---: | ---: |
| 0 | 18.2 GiB | 17.3 GiB | 16.9 GiB |
| 1 | 19.9 GiB | 19.3 GiB | 18.6 GiB |
| 2 | 19.4 GiB | 18.7 GiB | 18.1 GiB |
| 3 | 20.1 GiB | 19.5 GiB | 18.9 GiB |
