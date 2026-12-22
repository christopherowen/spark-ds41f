# Keep an expert's weights in L2 for its next tile

**Status: measured at Gate 1 (`weight-reuse-r2` on `dgx1` & `dgx4`), dropped.** Base commit: `3ac8f1e7f36`, on candidate-88's `r5` image (`sha256:74bcd796a3216c4e17e0ef82430a43c4d8a659c59b8a7a110e79f1b11bcd00b8`).

**One variable:** the L2 hint on the weight loads of the prefill down-projection (`moe_w2_l2_ticket_band`), for chunks above 5,383 rows on `tp4-ring`.

## Why

The kernel multiplies one 96-row tile at a time and reads that tile's expert weights from memory. A busy expert fills several tiles, and tiles of one expert are neighbours. Every weight load is marked `evict_first`, so L2 drops the weights before anything else, even when the next tile needs the same bytes.

The gate/up kernel before it already avoids this (`dyn_b_evict`). The down-projection never got the same rule.

Weights read in one layer on one rank, by calculation for an 18,432-token chunk of about 1,340 tiles:

| Case | Weights read |
|---|---:|
| Every tile reads them from memory | 1.98 GB |
| Each expert's are read once | 0.57 GB |

## What it could save

Nobody has counted this kernel's memory reads, so the saving is anywhere from nothing to most of that difference.

- At 16,384 rows the kernel takes 13.40 ms a layer. Reading everything for every tile, activations included, would need about 218 GB/s, near what this memory can deliver. Reading each expert once would need about 127 GB/s. The time allows either.
- Neighbouring tiles start on different cores within about a microsecond, so L2 may already serve several of them from one read.

## Change

Before a tile loads its weights it looks at the next tile's expert. If it is the same, the loads carry no hint. On an expert's last tile they are marked `evict_first`, as today. Two serving kernels use it: `tall_down_l2_ticket` and `prefill_down_l2_ticket`. Kernels for smaller chunks keep their activations in L2 and are unchanged, and so is the 64-column tail of the weights.

Outputs cannot change: only the hint differs, never an address or an operation.

## Risk

The running sums of the same kernel take 18 of the 24 MiB of L2. Weights that stay longer can push them out, and then the kernel gets slower.

## To run

1. `kernel.json` runs the bundle on dgx1 and dgx4. It needs no build: the changed `moe.py` is mounted beside the image's own.
2. If it passes, `screen.json` compares an image of this commit (`tp4.json`) with r5 on two boots. Its prefill step runs cold 32K and 256K prompts.

**Pass:** the same bytes in every run, and faster than `today` at 18,432 rows with skewed routing on both nodes by more than the spread of the repeats. Even routing must not be slower. Then a faster cold 256K prefill on both boots. If the kernel arms are level, drop the change without a build.

## Results (`weight-reuse-r2` on `r5`, `dgx1` & `dgx4`)

*(Note: `weight-reuse` `r1` hit `AttributeError: 'JITImpl' object has no attribute '__name__'` on line 74 of `bench.py`; fixed in `3ac8f1e7f36` and run as `weight-reuse-r2`.)*

Both `dgx1` and `dgx4` failed byte-identity (`runs_with_different_bytes = 10/10` on `reuse` vs `0/10` on `today`) and ran `-44.3%` to `-47.0%` slower across every row count and routing distribution:

| Rows | Routing | Tiles (`followed`) | `dgx1` `today -> reuse` (`us`) | `dgx1` change | `dgx4` `today -> reuse` (`us`) | `dgx4` change | `reuse` byte diffs |
|---:|---|---:|---:|---:|---:|---:|---:|
| `18,432` | `skewed` | `1,350` (`966`) | `11,072.9 -> 20,392.7` | **`-45.70%`** | `11,117.6 -> 20,475.7` | **`-45.70%`** | `10 / 10` |
| `18,432` | `even` | `1,335` (`951`) | `10,963.5 -> 20,395.6` | **`-46.25%`** | `10,999.5 -> 20,342.8` | **`-45.93%`** | `10 / 10` |
| `16,384` | `skewed` | `1,219` (`835`) | `10,313.2 -> 18,524.4` | **`-44.33%`** | `9,844.8 -> 18,421.7` | **`-46.56%`** | `10 / 10` |
| `16,384` | `even` | `1,164` (`780`) | `9,995.6 -> 18,535.2` | **`-46.07%`** | `9,861.2 -> 18,433.2` | **`-46.50%`** | `10 / 10` |
| `9,216` | `skewed` | `788` (`404`) | `6,420.5 -> 11,917.0` | **`-46.12%`** | `6,520.9 -> 11,767.3` | **`-44.58%`** | `10 / 10` |
| `9,216` | `even` | `768` (`384`) | `6,434.1 -> 12,139.9` | **`-47.00%`** | `6,423.0 -> 12,068.0` | **`-46.78%`** | `10 / 10` |

Two mechanisms explain the failure: branching `T.tma_copy` on `keep_b != 0` against the same `loaded[s]` mbarrier breaks TileLang's static barrier transaction-byte accounting in `moe_w2_l2_ticket_band` (causing `10/10` output byte mismatches), and retaining multi-tile expert weights in L2 evicts the `18 MiB` FP32 ticket accumulator out of GB10's `24 MiB` L2 cache.

- **Conclusion: drop without a build (keep `evict_first` on all `moe_w2_l2_ticket_band` weight loads).**
