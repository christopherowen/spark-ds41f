# Resident expert slots in GPU memory

**Status: measured. `tp2-switched` prefills 24 to 25% faster at 115K to 121K tokens; `tp1` decodes about 2% slower and gains nothing, so the memory is a setting of the shape. Not promoted.** Base commit: `954444a8170` (`main`, candidate-90).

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

`expert_offload.slot_memory` in a profile says which kind of memory holds the slots: `"pinned"` (`cudaHostAlloc`, the default, as in candidate-90) or `"device"` (`cudaMalloc`). It is a setting of the shape, because the two shapes measured here want different ones. With `"pinned"` the drive reads into the slots, with no staging and no copies. With `"device"`:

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
bin/spark --cluster-config <arm> cluster start --apply --replace --change-shape --empty-kv-cache --unqualified-shape
bin/spark --cluster-config <arm> bench --suites decode,sampled,prefill --decode-cases prose,code --concurrency 1,4 \
  --min-samples 4 --max-samples 8 --sampled-requests 8 --prefill-text source --prefill-sizes 32768,131072 --prefill-repeats 2 \
  --cool-below 57 --cool-timeout 300 --allow-mismatch --label <shape>-<boot> --output results/private/resident-experts/<shape>/<boot>
```

The nodes have no fan control, so a phase starts below 57 C or after 300 s of waiting, whichever comes first. The first `tp1` base boot used the default limit (49 C, 900 s) for decode only; its sampled and prefill suites ran on the same boot with the arguments above.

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

### `tp2-switched` (sp7 and sp6, commit `2a41e655905`, image `exp-candidate-90-r10k`)

Two boots per arm, in the order base, candidate, candidate, base. Reports and logs: `runs/tp2-switched/`.

Decode, 4 samples per boot, temperature 0. The change is paired by sample over the means of each arm's two boots.

| Workload | Base step (ms) | Candidate step (ms) | Change (95% CI) | Base tok/s | Candidate tok/s |
|---|---:|---:|---:|---:|---:|
| prose, 1 stream | 52.77 / 52.76 | 52.59 / 52.41 | -0.50% (0.21) | 41.4 / 41.4 | 41.5 / 41.6 |
| prose, 4 streams | 52.53 / 52.46 | 52.07 / 51.97 | -0.91% (0.08) | 144.5 / 144.7 | 145.8 / 146.1 |
| code, 1 stream | 63.74 / 63.71 | 63.87 / 63.86 | +0.21% (0.64) | 55.5 / 55.5 | 55.4 / 55.4 |
| code, 4 streams | 61.65 / 61.50 | 61.20 / 61.11 | -0.68% (0.31) | 196.4 / 196.8 | 197.8 / 198.1 |

The tok/s are from the first token on. Time to first token of these short prompts is unchanged (69 to 70 ms at one stream, 122 to 130 ms at four).

Prefill of source text, time to first token, the same four prompts in every boot:

| Prompt tokens | Base b1 | Base b2 | Candidate b1 | Candidate b2 | Rate, base b2 to candidate |
|---:|---:|---:|---:|---:|---:|
| 29,028 | 19.80 s | 8.02 s | 7.09 s | 7.08 s | 3,619 to 4,097 tok/s (+13%) |
| 29,623 | 7.83 s | 7.81 s | 6.56 s | 6.49 s | 3,795 to 4,540 tok/s (+20%) |
| 115,305 | 25.50 s | 25.39 s | 20.39 s | 20.29 s | 4,541 to 5,670 tok/s (+25%) |
| 120,648 | 77.60 s | 26.35 s | 21.18 s | 21.16 s | 4,579 to 5,700 tok/s (+24%) |

- The first two prompts of base b1 (29,028, then 120,648) took 2.5 and 2.9 times as long as in base b2 and are left out of the rates. That boot had written the 125 GB of expert files on sp7 about half an hour earlier. The cause was not checked.
- Greedy outputs are identical in all four boots (16 of 16 samples).
- Lowest `MemAvailable`: base 4.28 and 4.33 GiB on sp7, candidate 4.69 and 4.95. On sp6, base 5.73 and 5.61, candidate 6.44 and 6.41.
- Against the acceptance criteria: prefill and three of the four decode workloads pass. Code at one stream is 0.1 to 0.2 ms slower on both candidate boots while the base boots differ by 0.03 ms, so the "no workload worse" clause fails as written. The paired difference is within its confidence interval.
- A search through old result files ran on sp6, sp7 and sp8 between 08:54:43 and 08:58:15 UTC. It overlapped the start of candidate b2's decode here, and the first 131,072-token prefill of `tp1` candidate b1. Candidate b2 agrees with candidate b1, so nothing was discarded.

### `tp1` (sp8, same commit and image)

Two boots per arm, in the order base, candidate, candidate, base. Reports and logs: `runs/tp1/`.

Decode, 8 samples per boot, temperature 0. The change is paired by sample over the means of each arm's two boots.

| Workload | Base step (ms) | Candidate step (ms) | Change (95% CI) | Base tok/s | Candidate tok/s |
|---|---:|---:|---:|---:|---:|
| prose, 1 stream | 123.54 / 122.82 | 125.47 / 124.87 | +1.61% (0.39) | 18.8 / 18.8 | 18.3 / 18.5 |
| prose, 4 streams | 111.06 / 110.78 | 113.52 / 112.59 | +1.93% (0.31) | 72.4 / 72.5 | 70.8 / 71.1 |
| code, 1 stream | 186.43 / 186.18 | 190.28 / 189.49 | +1.96% (0.55) | 20.9 / 20.9 | 20.6 / 20.6 |
| code, 4 streams | 175.21 / 175.50 | 179.11 / 178.07 | +1.85% (0.42) | 82.9 / 82.9 | 81.2 / 81.7 |

Time to first token of these short prompts: 448 to 451 ms base and 456 to 458 ms candidate for prose at one stream, 513 to 515 and 488 to 503 ms for code.

Prefill of source text. Base b1 ran this suite separately and so drew other prompts: 862 and 991 tok/s at 26,298 and 42,114 tokens, 1,008 and 1,007 at 120,249 and 116,740.

| Prompt tokens | Base b2 | Candidate b1 | Candidate b2 |
|---:|---:|---:|---:|
| 28,811 | 33.86 s, 851 tok/s | 34.71 s, 830 tok/s | 34.27 s, 841 tok/s |
| 29,878 | 34.49 s, 866 tok/s | 34.60 s, 864 tok/s | 34.61 s, 863 tok/s |
| 112,385 | 110.39 s, 1,018 tok/s | 109.32 s, 1,028 tok/s | 110.11 s, 1,021 tok/s |
| 121,877 | 120.46 s, 1,012 tok/s | 121.29 s, 1,005 tok/s | 121.32 s, 1,005 tok/s |

- Lowest `MemAvailable`: base 4.03 and 4.25 GiB, candidate 4.65 and 4.99.
- Greedy outputs could not be compared: they already differ between the two base boots (next section).

### The setting, `expert_offload.slot_memory` (commit `453555c82c67`)

The runs above are of a commit that always used GPU memory. The boots here use the setting, with `cluster_features.py` and `model.py` mounted as well as `expert_slots`, and the same arguments.

Tests (sp7, `runs/setting-tests.txt`): 151 passed, 0 failed. The pool tests now run with the slots in each kind of memory, and the reader's failure tests also read straight into the slots. All 1,351 host tests passed on sp5.

`tp2-switched`, `"device"` (sp7 and sp6, two boots, `runs/tp2-switched/setting-*`), against the two base boots above:

| Workload | Setting step (ms) | Change (95% CI) | tok/s |
|---|---:|---:|---:|
| prose, 1 stream | 52.63 / 52.62 | -0.27% (0.20) | 41.5 / 41.5 |
| prose, 4 streams | 52.05 / 52.06 | -0.83% (0.19) | 145.8 / 145.8 |
| code, 1 stream | 63.85 / 63.81 | +0.16% (0.75) | 55.4 / 55.4 |
| code, 4 streams | 61.25 / 61.16 | -0.60% (0.19) | 197.6 / 197.9 |

| Prompt tokens | Setting b1 | Setting b2 | Rate, base b2 to setting |
|---:|---:|---:|---:|
| 29,028 | 7.18 s | 7.07 s | 3,619 to 4,076 tok/s (+13%) |
| 29,623 | 6.64 s | 6.49 s | 3,795 to 4,515 tok/s (+19%) |
| 115,305 | 20.41 s | 20.29 s | 4,541 to 5,666 tok/s (+25%) |
| 120,648 | 21.19 s | 20.98 s | 4,579 to 5,722 tok/s (+25%) |

Greedy outputs are identical to all four earlier boots. Lowest `MemAvailable`: 4.54 and 4.89 GiB on sp7, 6.43 and 6.43 on sp6.

`tp1`, `"pinned"` (sp8, two boots, `runs/tp1/setting-*`), against the two base boots above. It is the memory candidate-90 uses, so the check is that nothing changed:

| Workload | Setting step (ms) | Change (95% CI) | tok/s |
|---|---:|---:|---:|
| prose, 1 stream | 123.29 / 122.84 | -0.09% (0.45) | 18.8 / 18.8 |
| prose, 4 streams | 111.09 / 110.54 | -0.08% (0.47) | 72.7 / 72.6 |
| code, 1 stream | 187.22 / 185.45 | +0.05% (0.78) | 21.0 / 20.9 |
| code, 4 streams | 175.07 / 174.98 | -0.20% (0.39) | 83.0 / 82.7 |

| Prompt tokens | Base b2 | Setting b1 | Setting b2 |
|---:|---:|---:|---:|
| 28,811 | 33.86 s | 34.45 s | 34.19 s |
| 29,878 | 34.49 s | 34.47 s | 34.47 s |
| 112,385 | 110.39 s | 110.30 s | 110.16 s |
| 121,877 | 120.46 s | 121.49 s | 120.80 s |

Lowest `MemAvailable`: 4.24 and 4.25 GiB, against 4.03 and 4.25 for the base.

### Greedy outputs do not repeat within a boot, in either arm

`bench` exits 1 on every boot of both arms: the same prompt at temperature 0 gives a different output in each sample (4 of 4 on `tp2-switched`, 8 of 8 on `tp1`). On `tp2-switched` the outputs come back in the same order after a reboot. On `tp1` most of them differ from boot to boot, also between the two base boots. This is in the base arm, so the change does not cause it. The runs of `exp-tilelang-prefill-r13z9` and `r13z12` on these shapes, with the same client revision, seed and prompts, gave one output per prompt. The cause is not known.

## Conclusion

- **`tp2-switched`: keep.** Source-text prefill is faster on every prompt, by 13 to 25%, and no output changed. The decode gain is under 1%.
- **`tp1`: reject.** All four decode workloads are 1.6 to 2.0% slower on both candidate boots, against a base boot difference of at most 0.6%, and prefill does not change.
- **Likely reason, not measured:** `tp1` has slots for 36% of the experts (5,480 of 15,360) against 67% on `tp2-switched` (10,240), so more of them come from the drive, and each of those now takes a second pass through memory. Its prefill, at about 1,000 tok/s, waits for the drive more than for GPU reads.
- So the memory of the slots is a setting of the shape, `expert_offload.slot_memory`: `"device"` in `tp2-switched.json` and `tp2-direct.json` here, `"pinned"` in `tp1.json`. `tp2-direct` has the same slots as `tp2-switched` and was not run. Two boots of each other shape confirm the setting.
