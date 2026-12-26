# Resident expert slots in GPU memory

**Status: implemented, not measured on the engine.** Base commit: `954444a8170` (`main`, candidate-90).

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

Read from the source, not measured here.

- **Disk Engram** (all shapes up to `tp5`): no change needed. The row cache is ordinary CPU memory that only the reader thread touches. The GPU reads each step's rows once, from a write-combined buffer, into a tensor in GPU memory, so there is no second read for the L2 to serve. `experiments/2026-11-06-engram-step-and-cache/` timed the whole wait, gather and release on the `tp1` shape at 3.4 to 4.5 us a table for up to 48 tokens and 167 us for 2,048. With two tables that is under 0.1% of a `tp1` prefill chunk (4,128 tokens in 1.5 s at the 2,740 tok/s of `spark-ds41f-1209-tp1`).
- **Resident Engram** (`tp6` to `tp8`): the table is already in GPU memory.
- **KV offload**: blocks are copied through a pinned ring into GPU memory before a kernel reads them.

## Results

None yet.
