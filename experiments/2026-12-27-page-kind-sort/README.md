# Free memory handed out one DRAM half at a time

**Status: in progress.** Base commit: `01a738b523c` (`exp/2026-12-25-vllm-0.36.0`). Memory timings on `sp1` and `sp2` are done. Engine boots and the 64 KiB kernel are not.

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

Engine boots: `tools/ab_driver.sh` on the head node, two boots per arm in the order today, halves, halves, today, image `spark-ds41f:exp-vllm-0-36-0-r6`, profiles `tp2-switched-ab.json` and `tp4-switched-ab.json`.

## Acceptance criteria

`step_ms` or prefill rate better than both `today` boots on both `halves` boots on `tp4`, and no workload worse on both boots by more than the `today` boots differ, on `tp4` and `tp2`.

## Results

### Where the border is

`tools/page_kind_classify.cu` sorts 2 MiB pieces into two kinds by timing pairs of them, and `tools/find_markers.c` finds their physical addresses. On about 61,000 pieces on `sp1` and `sp2`, the kind is the side of `0x1080000000` in 99.99% of the cases.

`tools/page_kind_probe.cu` looked for the kind in pinned huge pages first and found a pattern of address bits 21, 28, 33, 34 and 35 with an effect of 2%. That is something else. It does not tell the kind of GPU memory (52% agreement).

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
