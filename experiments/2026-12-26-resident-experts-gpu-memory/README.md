# Resident expert slots in GPU memory

**Status: tests pass; engine runs in progress.** Base commit: `954444a8170` (`main`, candidate-90).

## Hypothesis

On `tp1` and `tp2-*` the expert slots are `cudaHostAlloc` memory, so that the drive can read into them directly. The GPU's L2 does not cache that memory, and a single pass over it is 7 to 12% slower than over `cudaMalloc` memory. With the slots in `cudaMalloc` memory, expert kernels should read resident experts faster, in decode and more so in prefill, where a kernel reads the same tiles several times.

`experiments/2026-12-08-tp1-offload-step-time/` section 1 says the two kinds of memory share one path and one L2. It gives no measurement, and `runs/memory-types.txt` shows it is wrong.

| Memory | One pass | Read again from L2 | Each piece read 4 times | Drive writes to it |
|---|---:|---:|---:|---|
| `cudaMalloc` | 240 GB/s | 1,920 GB/s | 683 GB/s | no |
| `cudaHostAlloc` | 223 | 222 | 214 | yes |
| Mapped or managed memory | 163 | 1,859 to 1,904 | 385 to 414 | yes |

## Intended delta

Where the slots are. Nothing else about the pool changes: same slot count, eviction, lookahead and read order, and the same bytes in each slot.

- The slots are `cudaMalloc` memory.
- Each read lands in a pinned staging ring (192 pieces of 1 MiB) and `_reader.c` copies it to its slot on a stream of its own as soon as it completes. A miss waits for its last piece only, 27 us, since earlier pieces are copied while later ones are read.
- The calls that report a slot as readable make the caller's stream wait for the copies on the GPU.

The drive cannot write into the slots directly. That would need a DMA-BUF mapping of GPU memory, and the driver reports `DMA_BUF_SUPPORTED` 0 on the host and in the CUDA 13.5 image (`memory-types/dmabuf.cu`).

The cost is a second pass over each expert read from the drive: GPU reads fall from 242 to 218 GB/s while copies run at 12 GB/s. So the gain in decode depends on the hit rate.

## Quality and safety gates

- The arithmetic is unchanged, so greedy outputs must be identical to the base arm's.
- Tests: `packages/spark_ds41/tests/test_native_reader_failures.py` (copies that run late, staging far smaller than the reads), `test_expert_pool_optimizations.py::test_slots_are_read_after_their_copies` (the same on the GPU), and the existing pool tests, which compare with a pool-free reference bit for bit.
- Lowest `MemAvailable` no more than 0.3 GiB below the base arm's (the staging is 0.19 GiB), and above the 3 GiB guard.

## Workloads

Base arm: `experiments/2026-12-24-candidate-90/{tp1,tp2-switched}.json`, which has no two-boot record on these shapes. Candidate arm: `{tp1,tp2-switched}.json` here. Same nodes, two boots each, in the order base, candidate, candidate, base.

```bash
bin/spark --cluster-config <arm> bench --suites decode,sampled,prefill --decode-cases prose,code --concurrency 1,4 \
  --prefill-text source --prefill-sizes 32768,131072 --prefill-repeats 2 --output results/private/resident-experts/<arm>-<boot>
```

## Acceptance criteria

Step time (`step_ms`) or prefill rate better than both base boots on both candidate boots, on `tp1` or `tp2-switched`, and no workload worse on both boots by more than the base boots differ.

## Other offload paths

Read from the source, except the row cache timing.

- **Disk Engram** (all shapes up to `tp5`): no change needed. The row cache is ordinary CPU memory that only the reader thread touches (timed below). The GPU reads each step's rows once, from a write-combined buffer, into a tensor in GPU memory, so there is no second read for the L2 to serve. `experiments/2026-11-06-engram-step-and-cache/` timed the whole wait, gather and release on the `tp1` shape at 3.4 to 4.5 us a table for up to 48 tokens and 167 us for 2,048. With two tables that is under 0.1% of a `tp1` prefill chunk (4,128 tokens in 1.5 s at the 2,740 tok/s of `spark-ds41f-1209-tp1`).
- **Resident Engram** (`tp6` to `tp8`): the table is already in GPU memory.
- **Engram row cache lookups** (`row-cache/lookup.c`, `runs/row-cache-and-dmabuf.txt`, sp8, all hits, random rows, two runs): closed. The cache is in 4 KiB pages, since these nodes give huge pages only on request. With 2 MiB pages, 144 lookups (6 tokens on `tp1`) go from 9.9-10.0 to 8.9-9.0 us at 4,194,304 rows and stay at 7 us at the 262,144 rows that `tp1` and `tp2` use. Prefetching the rows first, or a cached instead of a write-combined destination, gains nothing.
- **KV offload**: blocks are copied through a pinned ring into GPU memory before a kernel reads them.

## Results

### Tests (sp8, commit `2a41e655905` over image `exp-candidate-90-r10k`)

114 passed, 0 failed: `test_native_reader_failures.py` 12, `test_expert_pool_optimizations.py` and `test_expert_pool_fast_decode.py` 16, `test_deepseek_v41_expert_slots.py` 17, and 69 in `test_tp12_vision_and_mem.py`, `test_tilelang_moe_column_strips.py`, `test_expert_hotlist_and_fast_lookahead.py`, `test_contiguous_cuda_pool.py` and `test_cluster_features.py`.

The first run, on `4ec73898df7`, had 6 failures. Four were a fault in the change: a demand read whose metadata staging was held only by running copies was taken for one that could never start, and the wait raised an error. `2a41e655905` waits for those copies. The other two were the new GPU test reading its pack file at the wrong offset.

### Engine

Running: `tp1` on sp8.
