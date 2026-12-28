# Copy the checked experts into memory the CPU has written first

**Status: keep, not promoted.** The check of the prepared expert files at start takes 5.7 s instead of 12.6 to 13.8 s on one Spark, and a warm start 86.6 s instead of 94.0 and 94.8 s. Same answers. Base commit: `037fb985604` (candidate-91 r5).

## The one variable

At start, `pack_expert_chunk_bytes` copies a sample of each layer's prepared experts from the GPU to the CPU and compares them with the file. `Tensor.cpu()` copies into memory that no one has touched yet. On GB10 with 4 KB pages that takes about 8 ms per MiB. `_to_host` writes the memory with zeros first and then copies, which takes 0.05 to 0.1 ms per MiB in all.

One block each, on sp7, the same bytes both ways:

| Size | `cpu()` into new memory | `_to_host` |
|---|---:|---:|
| 24 MiB | 167 ms | 2.8 ms |
| 47 MiB | 383 ms | 2.1 ms |

`cpu()` is also fast (0.5 to 0.9 ms) when it happens to get memory that was used before. The start check rarely does.

The nodes with 64 KB pages were not measured. They touch a sixteenth of the pages, so they should gain less.

## Starts on sp7

`arm.sh NAME PROFILE warm OUTDIR`, one after the other, 2026-12-28 02:55 to 03:09 UTC, kernel 7.0.0-1027 with 4 KB pages.

| Boot | Weights | Whole start | Kernels |
|---|---:|---:|---|
| `base-0` | 13.8 s | 144.5 s | first start of r5 on this node |
| `base-1` | 12.6 s | 94.0 s | ready |
| `copy-1` | 5.7 s | 140.9 s | first start with this package |
| `copy-2` | 5.7 s | 86.6 s | ready |
| `base-2` | 13.8 s | 94.8 s | ready |

The four answers of 192 tokens at temperature 0 are the same in all five boots. Only one start with the change had its kernels ready, so the 8 s of the whole start rest on that one; the weights' 7 to 8 s are in both.

## Tests

With the change, in the r5 image on sp7: 147 passed, 1 skipped in `test_direct_loader.py` and five files of `tests/kernels/moe`. `test_native_reader_failures.py`, which needs a folder and io_uring, passes on r5 as it is (17 passed).
