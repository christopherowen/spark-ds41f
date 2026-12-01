# Contiguous CUDA pool on 4 KiB kernels

- **Base commit**: `d3d40d94` (`spark-ds41f-1120`), image `spark-ds41f:1120`. The patched arms mount the candidate-64
  Python and TileLang patches 0830..0843 read-only (0840 held out), plus this change. 0832 is in that range.
- **One intended variable**: the contiguous pool runs on 4 KiB integrated UMA hosts
  ([`contiguous-pool-4k.patch`](contiguous-pool-4k.patch)). The patched arms run with
  `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6`, which 0832 requires. The stock arms run with
  `expandable_segments:True,...`.
- **Two comparisons**. In the A/B/A boot the stock arms are `spark-ds41f:1120` as released, which has neither
  0830..0843 nor 0832. In the second boot both loads ran the same mounted tree and differed only in the allocator
  setting, so 0832 is present in both and the pool ran in one of them. The second boot is the clean comparison for this
  variable.
- **Site**: four DGX Sparks in a `tp4-ring`, kernel `7.0.0-1025-nvidia` with 4 KiB pages, driver 580.178.04,
  `DeepSeek-V4.1-Flash-1017`, DSpark on except where noted, prefix caching off.
- **Client**: our own fixed suites, not Sonar, so the numbers are not comparable with `manifests/benchmarks/`. All
  rows are greedy.
  - `pf_2k`, `pf_8k`, `pf_30k`, `pf_128k`: prefill of 2,048, 8,192, 30,720 and 131,072 prompt tokens.
  - `math`: 30 GSM8K questions at `c=1`.
  - `prose`: 8 or 9 prose prompts at `c=1`.
  - `w1`: 16 real-workload prompts at `c=1`, thinking on.
  - `copyedit`: 24 copy and edit prompts.
  - `c=N`: 32 GSM8K questions at concurrency 1, 2, 3, 4 and 8.
  - E2: 32 image questions.
- **Patch base**: the patch in this folder is rebased onto the candidate-74 series (0001..0869, released as
  `spark-ds41f-1126`) and applies after 0869. It is not wired into a `series` file.

## Finding

0832 preallocates the pool only when `os.sysconf("SC_PAGE_SIZE") >= 65536`. Otherwise the worker keeps
`expandable_segments:True`. One `pf_30k` trace on the 4 KiB kernel showed 81 `cuMemCreate`, 73 `cuMemUnmap` and 73
`cuMemRelease` calls. Each stock load lowered the host's free 32 MiB (order-13) block count by hundreds per node, and
the count stayed down afterwards.

The patch lets the 0832 path run with page-size-aware thresholds. On 4 KiB pages the high-order floor is 2 MiB (order 9),
and the soak takes `MIGRATE_UNMOVABLE` blocks below 2 MiB. On 64 KiB hosts the code takes the same branches as before.
Page sizes other than 4096 and 65536, and discrete GPUs, still skip.

The patch does nothing on a shipped shape by itself. `tp3-triangle-4k` in `config/cluster.json` sets
`expandable_segments:True`, and 0832 skips under that setting. A 4 KiB shape would also have to drop it.

## Measured

Free order-13 blocks per node from `/proc/buddyinfo`, read after each load in the A/B/A boot. The loads ran in this
order.

| After | Allocator | Node 1 | Node 2 | Node 3 | Node 4 | Change from the previous row |
|---|---|---:|---:|---:|---:|---|
| gates, before any load | - | 3,539 | 3,548 | 3,544 | 3,549 | |
| `a1` stock, DSpark | expandable | 2,853 | 2,856 | 2,235 | 2,261 | -686 / -692 / -1,309 / -1,288 |
| `b1` patched, DSpark | pool | 2,844 | 2,871 | 2,260 | 2,267 | -9 / +15 / +25 / +6 |
| `a2` stock, DSpark | expandable | 2,502 | 2,565 | 1,975 | 2,003 | -342 / -306 / -285 / -264 |
| `n1` patched, no speculation | pool | 2,560 | 2,646 | 2,021 | 2,076 | +58 / +81 / +46 / +73 |
| `n2` patched, no speculation | pool | 2,596 | 2,679 | 2,042 | 2,122 | +36 / +33 / +21 / +46 |

`b1` also carried the batched screened Markov change from a separate PR, which does not allocate host memory. `n1`
and `n2` ran without speculation, so that change was inactive in them.

In the second boot, the nodes had 1,996..2,145 free order-13 blocks after the patched load. The stock load that
followed took 155 to 206 per node, leaving 1,841..2,008.

Patched-load log lines from `b1`: `Pre-allocated 97.0 GiB single contiguous CUDA pool in 3.05 s (front_clean=True)`,
`Resized contiguous CUDA pool 97.0 -> 74.5 GiB in 8.99 s (front_clean=True)`, and the buddy sponge was skipped with
75,702.6 MiB cached free in the pool.

Speed in the second boot (one load each, tok/s):

| Row | Stock | Patched |
|---|---:|---:|
| `pf_2k` | 3,966.41 | 3,974.49 |
| `pf_8k` | 7,693.05 | 7,682.82 |
| `pf_30k` | 9,470.25 | 9,468.79 |
| `pf_128k` | 10,030.18 | 10,032.00 |
| `math` agg | 144.13 | 144.30 |
| `prose` agg | 87.22 | 87.37 |
| `c=1` agg | 124.97 | 125.15 |
| `c=4` agg | 227.34 | 227.09 |
| `c=8` agg | 287.31 | 285.70 |

All rows are within 0.6%, so no speed change is claimed.

Memory: in the A/B/A boot, `MemAvailable` on every node dropped for about 4 s during the soak, to 13.9..15.4 GiB.
Stock loads stayed above 30 GiB. In the second boot two nodes dipped (13.9 and 15.5 GiB) and two stayed at 31.5 and
31.4 GiB. Steady-state minimum `MemAvailable` is the same in both arms: 29.9..31.8 GiB patched with DSpark,
30.2..31.8 GiB stock.

Load time is not claimed. In the A/B/A boot the patched load took 143 s against 202 s and 154 s, but `a1` was the first
load after boot. In the second boot the patched load took 166 s against 141 s.

Outputs in the A/B/A boot:

- Greedy output of `b1` matched both stock loads on 78/78 rows (`math` 30, `prose` 8, `w1` 16, `copyedit` 24).
- `n1` matched a stock load without speculation on 78/78.
- `n2`'s rerun and batch-shape checks found 0 divergences.

In the second boot both loads passed `math` 30/30, `prose` 9/9 and E2 32/32.

## Reproduce

Unit tests, inside the image with the patched tree:

```
pytest tests/v1/worker/test_contiguous_cuda_pool.py tests/model_executor/model_loader/test_direct_loader.py
```

71 passed on GB10. The new test is `test_preallocate_activates_on_4k_uma_kernel`. The old
`test_preallocate_skips_on_4k_kernel` now uses a 16 KiB page size and is renamed
`test_preallocate_skips_on_unsupported_page_size`.

For the live check, start a 4 KiB shape with this patch and `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6`.
Read the order-13 column of `/proc/buddyinfo` on every node before and after each load. The patched load logs
`Pre-allocated ... contiguous CUDA pool` and `Resized contiguous CUDA pool`.

## Conclusion

On a 4 KiB `tp4-ring`, the pool stops the per-load loss of order-13 blocks: -264 to -1,309 per node on each stock
load, -9 to +81 on patched loads. Speed did not change, and outputs matched. Retain for more evidence: it needs a run
on the candidate-74 code and a Sonar run on a 4 KiB shape with the allocator setting changed.

## Not done

- The tests were not re-run on the candidate-74 patch. The rebase over 0849, 0861 and 0869 was clean. 0869 does not
  change `test_preallocate_excludes_kv_and_soaks_unmovable_sub_o13`, the 64 KiB test the new test is modelled on.
- No Sonar run and no `bin/spark bench` reference run.
- Only `tp4-ring`, only DSV4.1-Flash-1017, one site. TP3 shapes and 64 KiB hosts were not run with this patch.
- Raw client logs and per-load `buddyinfo` captures carry site names and are not included. The per-load counts are in
  [`results.json`](results.json).
