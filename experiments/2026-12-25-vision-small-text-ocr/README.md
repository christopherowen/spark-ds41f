# Small-text OCR with a larger Vision budget

Offer Vision 4096 as an optional serving profile for dense screenshots. The stock recipe keeps its 1024-token image budget. [Use the profile](REPRODUCE.md#use-vision-4096-on-a-switched-tp4-site)

## Method

One switched TP4 stack with four GB10s, 4 KiB host pages, r10g and the DeepSeek-V4.1-Flash-1214 checkpoint. See [base.json](base.json) for exact revisions. The three arms used the same checkpoint, image and runtime settings. The only changed serving argument was `vision_max_n_token`. Each arm ran 192 single-image requests using six synthetic tables, eight font sizes and four frame sizes. The score is the exact cell match rate across 24 fields per table. [Reproduction commands](REPRODUCE.md)

## Preliminary accuracy

| Image frame | Fields per budget | 1024 | 2048 | 4096 |
| --- | ---: | ---: | ---: | ---: |
| All | 4608 | 3467 (75.2%) | 3837 (83.3%) | 3969 (86.1%) |
| 4K | 1152 | 591 (51.3%) | 803 (69.7%) | 941 (81.7%) |
| QHD | 1152 | 864 (75.0%) | 994 (86.3%) | 988 (85.8%) |
| Full HD | 1152 | 989 (85.9%) | 1017 (88.3%) | 1017 (88.3%) |
| Cropped table | 1152 | 1023 (88.8%) | 1023 (88.8%) | 1023 (88.8%) |

On the 48 4K images in this sweep, 4096 gained 30.4 percentage points over 1024. Per-image scores improved on 45, tied on 3 and fell on 0. Repeat-boot validation is pending. The current data gives one series per budget on this setup.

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
