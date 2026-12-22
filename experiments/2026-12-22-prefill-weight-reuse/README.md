# Keep an expert's weights in L2 for its next tile

**Status: not compiled, not measured on a GPU.** Base commit: `aa8c067b501`, on candidate-88's r5 image.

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
