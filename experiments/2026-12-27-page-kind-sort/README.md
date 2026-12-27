# Free memory handed out one DRAM half at a time

**Status: measured, works with 4 KiB and 64 KiB pages.** `tp4-ring` decodes one stream 0.6 to 1.0% faster and prefills 0.6 to 1.8% faster; eight streams gain 0 to 0.3%. Not promoted. Base commit: `01a738b523c` (`exp/2026-12-25-vllm-0.36.0`).

## Hypothesis

A Spark's 128 GB are two halves of 64 GiB, one after the other in the physical address space, with the border at `0x1080000000`. The GPU reads memory that lies in one half 7 to 9% faster than memory that mixes both. On a node that has been in use the kernel's free blocks of the two halves are shuffled, and `cluster start`'s cleanup leaves them so. If the free blocks are put in order before the engine starts, a large allocation fills one half and then the other, and the engine reads its weights faster.

## Intended delta

`cluster start` runs `spark_ds41f/free_memory.py` on every node after today's cleanup (cache drop, compaction and the huge page sweeps) and before the launch. It takes the free blocks as huge pages, the largest size first, reads their physical addresses from `/proc/self/pagemap`, and gives them back in reverse of the wanted order, because the kernel hands out the block that was freed last. Nothing in the image, the engine or its arithmetic changes.

It works at every block size. The border lies on a 512 MiB boundary, so a free block of 2 MiB or 32 MiB (4 KiB kernel) or 512 MiB (64 KiB kernel) is always in one half: no block has to be split, only the order matters. A machine whose RAM is not two halves of 64 GiB is refused, with a warning, and starts as before. So does a node where the step fails or takes more than 60 s.

## Quality and safety gates

- Greedy outputs identical between the arms: only physical addresses differ.
- No huge page left reserved afterwards (`nr_hugepages` 0 at every size).
- Lowest `MemAvailable` no lower than the base arm's beyond the boot-to-boot spread.
- Tests: `tests/test_free_memory.py`, `tests/test_restart_guards.py`.

## Workloads

Every arm starts from memory that `tools/sort_free_memory.py --order mixed` has scrambled, which imitates a node that has been in use. Then `today` runs the cleanup that `cluster start` had before, and `halves` runs that cleanup and the sort.

Memory timings: one 64 GiB `cudaMalloc` after a soak that takes the small free scraps, read by a kernel with 8 warps per SM. `spread` reads 2 MiB pieces from all over the allocation at once, `slices` gives each SM its own part, `in order` reads it front to back.

```bash
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -o page_kind_classify tools/page_kind_classify.cu -lcuda
gcc -O2 -pthread -o find_markers tools/find_markers.c
LOCATE=1 ./page_kind_classify 64 malloc 0 0 auto
```

Engine boots: `tools/ab_driver.sh` on the head node, two boots per arm in the order today, halves, halves, today, image `spark-ds41f:exp-vllm-0-36-0-r6`, profile `tp2-switched-ab.json` on `sp1` and `sp2`, and image `spark-ds41f:exp-vllm-0-36-0-r7`, profile `tp4-ring-ab.json` on `dgx1` to `dgx4`. `tools/ab_table.py` prints every run of the boots side by side.

## Acceptance criteria

`step_ms` or prefill rate better than both `today` boots on both `halves` boots on `tp4`, and no workload worse on both boots by more than the `today` boots differ, on `tp4` and `tp2`.

## Results

### Where the border is

`tools/page_kind_classify.cu` sorts 2 MiB pieces into two kinds by timing pairs of them, and `tools/find_markers.c` finds their physical addresses. On about 61,000 pieces on `sp1` and `sp2`, the kind is the side of `0x1080000000` in 99.99% of the cases.

`tools/page_kind_probe.cu` looked for the kind in pinned huge pages first and found a pattern of address bits 21, 28, 33, 34 and 35 with an effect of 2%. That is something else. It does not tell the kind of GPU memory (52% agreement).

### Memory timings, 64 KiB kernel

`dgx1` to `dgx4`, kernel `7.0.0-1027-nvidia-64k`, `tools/memory_ab.sh` on every node, GB/s, two runs per arm (`runs/64k-used-then-today-or-halves-*.txt`). The last two columns say how much of a 512 MiB window of the allocation is one half on average.

| | today | halves | | one half, today | one half, halves |
|---|---:|---:|---:|---:|---:|
| `dgx1` spread | 251.4 / 251.3 | 252.4 / 253.2 | +0.6% | 90, 90% | 93, 93% |
| `dgx1` slices | 244.9 / 243.5 | 255.2 / 255.7 | +4.6% | 90, 90% | 93, 93% |
| `dgx2` spread | 252.4 / 237.9 | 253.6 / 253.4 | +3.4% | 86, 81% | 94, 94% |
| `dgx2` slices | 254.6 / 253.6 | 256.1 / 256.1 | +0.8% | 86, 81% | 94, 94% |
| `dgx3` spread | 232.6 / 232.0 | 247.2 / 247.7 | +6.5% | 76, 71% | 95, 95% |
| `dgx3` slices | 234.3 / 233.9 | 250.0 / 250.2 | +6.8% | 76, 71% | 95, 95% |
| `dgx4` spread | 246.4 / 242.1 | 247.2 / 247.6 | +1.3% | 83, 88% | 94, 95% |
| `dgx4` slices | 237.8 / 238.7 | 250.1 / 249.5 | +4.8% | 83, 88% | 94, 95% |

The border is at the same address. In `spread` and `slices` no run with the sort is slower than a run without it on the same node. `in order` varies between 241 and 257 GB/s in both arms and shows no clear change. The gain is less even than with 4 KiB pages: this kernel merges free memory into blocks of up to 512 MiB, so the cleanup alone sometimes leaves a good order, and the scrambling has less to mix. The sort takes 1.7 to 2.0 s and leaves no huge page behind. Most free memory still comes back as 2 MiB pages (42,000 to 59,000 of them, against 1 to 67 of 512 MiB), so both sizes matter here.

### Memory timings, 4 KiB kernel

GB/s, two runs per arm and node (`runs/4k-used-then-today-or-halves-*.txt`):

| | `sp1` today | `sp1` halves | | `sp2` today | `sp2` halves | |
|---|---:|---:|---:|---:|---:|---:|
| spread | 229.5 / 229.6 | 246.7 / 247.2 | +7.6% | 232.1 / 232.4 | 253.2 / 252.4 | +8.9% |
| slices | 232.4 / 232.6 | 249.8 / 249.5 | +7.4% | 235.1 / 234.9 | 255.5 / 255.0 | +8.6% |

`in order` gains 2 to 3%. Today's cleanup alone measures like no cleanup. A 512 MiB window of the allocation is 58 to 65% one half before the sort and 88 to 95% after it; the rest is small scraps. The sort adds 1.7 s to a start, on all nodes at once.

The script as `cluster start` sends it, once per node after the same scrambling (`runs/4k-cluster-start-script-*.txt`): spread 247.4 and 253.6, slices 247.8 and 255.2, no huge page left.

`runs/void-4k-today-script-missing-*.txt` are a first comparison that is void: the cleanup of the `today` arm never ran on the nodes.

`docs/doctor.md` records 249 to 254 GB/s on freshly booted nodes and 229 to 237 on nodes in the slow state. The same two levels appear here, so a shuffled order probably is that slow state. That is an inference, not a test.

### `tp4-ring` (`dgx1` to `dgx4`, 64 KiB kernel, image `exp-vllm-0-36-0-r7`)

Boots in the order today, halves, halves, today. All runs: `runs/tp4-ring/`, side by side in `table.txt`.

| tok/s | today, boots 1 and 4 | halves, boots 2 and 3 | change of the means | both sorted boots better |
|---|---:|---:|---:|---|
| prose, 1 stream | 92.17 / 92.34 | 93.00 / 93.35 | +1.0% | yes |
| code, 1 stream | 153.00 / 152.74 | 154.01 / 153.64 | +0.6% | yes |
| prose, 8 streams | 540.30 / 541.83 | 542.15 / 540.44 | 0.0% | no |
| code, 8 streams | 807.32 / 809.84 | 809.93 / 812.16 | +0.3% | yes |
| prefill, 32K prompt | 15,628 / 15,679 | 16,003 / 15,865 | +1.8% | yes |
| prefill, 131K prompt | 16,444 / 16,450 | 16,512 / 16,585 | +0.6% | yes |

| step (ms) | today | halves | change |
|---|---:|---:|---:|
| prose, 1 stream | 25.17 / 25.11 | 24.93 / 24.84 | -1.0% |
| code, 1 stream | 31.08 / 31.12 | 30.87 / 30.95 | -0.6% |
| prose, 8 streams | 31.50 / 31.40 | 31.38 / 31.50 | 0.0% |
| code, 8 streams | 40.79 / 40.67 | 40.61 / 40.51 | -0.4% |

Answers and draft acceptance are identical in all four boots. Lowest `MemAvailable` is 10.6 to 12.2 GiB in both arms, no swap growth, no failed request, no thermal slowdown.

Two boots per arm are few for differences this small. One result where both sorted boots win would happen by chance in one of six cases. Five of the six here do, and so do both decode points on `tp2-switched`.

The gain is much smaller than that of the memory timings. The likely reasons, none of them tested: a step is not only memory reads, much of what it reads comes from the L2 or in order, and with 64 KiB pages the cleanup alone already gives three of the four nodes a mostly good order.

Fan control did not work in any of the four boots. The fan driver stopped getting answers from the firmware on `dgx1` during the memory timings (16:09:10Z), and on the other three nodes before this experiment. Both arms ran under the same condition, and every phase started below 57 C or after 300 s of waiting.

### `tp2-switched` (`sp1` and `sp2`, 4 KiB kernel, image `exp-vllm-0-36-0-r6`)

Boots in the order today, halves, halves, today. All runs: `runs/tp2-switched/`, side by side in `table.txt`.

| | today, boots 1 and 4 | halves, boots 2 and 3 | change |
|---|---:|---:|---:|
| prose, 1 stream, step (ms) | 52.97 / 53.02 | 52.79 / 52.77 | -0.4% |
| code, 1 stream, step (ms) | 64.10 / 64.22 | 63.70 / 63.72 | -0.7% |
| first token of a 32K prompt (s), 3 repeats | 8.47 7.28 7.18 / 8.47 7.23 7.19 | 8.39 7.21 7.13 / 8.38 7.23 7.18 | |

Both boots with the sort have shorter steps than both without. The change is smaller than the spread of the samples within a boot (1.0 to 1.5%), which repeats from boot to boot because every boot measures the same requests in the same order. Answers and draft acceptance are identical in all four boots. Lowest `MemAvailable`: 4.0 and 4.35 GiB on `sp1` today, 4.32 and 3.85 GiB with the sort. No swap growth, no failed request.

A small gain is what this shape can show. Its expert slots are pinned memory in this image, which the GPU reads at no more than about 163 GB/s in any order, and many steps wait for the drive.

### The step inside `cluster start`

The boots above ran the sort from the driver, with `host.defragment_before_start` false. One more start of `experiments/2026-12-25-vllm-0.36.0/tp2-switched.json` ran the built-in step: both nodes logged the cleanup and, 0.8 s later, `sudo python3 -`, no warning was printed, no huge page was left, and the engine was ready after 121 s and answered.
