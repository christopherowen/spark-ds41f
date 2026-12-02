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

## Candidate-74 re-run

Done on 2026-12-02 on the same four nodes. The candidate-74 vLLM tree (0001..0869, the 1126 series) was mounted over
`spark-ds41f:1120`, with and without this patch. Every change from 1120 to 1126 in that tree is Python. The 1126 image
also has a newer sparknet, which these runs did not use. Receipts are in [`runs/c74/`](runs/c74/).

Unit tests, in the image with the release's container flags (`--security-opt seccomp=unconfined`, `--cap-add IPC_LOCK`,
`--ulimit memlock=-1`):

| Tree | `test_contiguous_cuda_pool.py`, `test_direct_loader.py`, `test_direct_loader_cuda.py` |
|---|---|
| candidate-74 | 115 passed |
| candidate-74 + this patch | 116 passed |

Without `seccomp=unconfined`, 37 tests in `test_direct_loader_cuda.py` fail on both trees with
`io_uring bounce initialization failed: Operation not permitted`.

End to end: three loads in one boot. All three ran `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6`, prefix
caching off, and DSpark with 5 draft tokens and adaptive verification. The loads ran in this order: unpatched,
unpatched, two loads of the batched Markov PR's tree, then this patch. Stock 4 KiB loads use
`expandable_segments:True`; this boot did not run that setting.

- **Pool:** it ran on all four nodes. Each pre-allocated 87.5 GiB, soaked 1.1 to 11.4 GiB of unmovable blocks, and
  resized to 74.5 GiB for 70.3 GiB of weights with `front_clean=True`
  ([`pool-lines.txt`](runs/c74/e2e/P1/pool-lines.txt)).
- **Outputs:** 32 fixed prompts, greedy, 256 tokens, at concurrency 1, 2, 4 and 8
  ([`probes/compare_outputs.py`](probes/compare_outputs.py)). The patched load matched both unpatched loads 32/32 at
  every level, and the two unpatched loads matched each other 32/32.
- **Throughput** (same client, tok/s):

| Concurrency | Unpatched 1 | Unpatched 2 | Patched | Patched vs unpatched mean |
|---:|---:|---:|---:|---:|
| 1 | 156.20 | 156.02 | 155.80 | -0.20% |
| 2 | 208.51 | 208.24 | 207.83 | -0.26% |
| 4 | 269.01 | 268.38 | 268.16 | -0.20% |
| 8 | 349.93 | 349.58 | 346.31 | -0.98% |

  At concurrency 8 the patched load's aggregate is 0.98% lower and its median request latency is 2.3% lower
  (3.317 s against 3.394 and 3.398 s). The two unpatched loads differ by at most 0.23%. This is one patched load.

- **Memory:** `MemAvailable` after load was about 0.7 GiB higher per node with the pool (21.19..22.43 against
  20.51..21.83 GiB).
- **Order-13 blocks:** the nodes had served production for three days before this boot, so three of them started with
  500 to 800 free blocks instead of about 3,500. Change per node across each load:

| Load | Node 1 | Node 2 | Node 3 | Node 4 |
|---|---:|---:|---:|---:|
| unpatched 1 | -225 | -36 | -38 | -59 |
| unpatched 2 | -148 | -20 | -17 | -9 |
| Markov tree 1 | -119 | -5 | -9 | -26 |
| Markov tree 2 | -89 | -6 | -3 | +1 |
| this patch | +40 | -4 | -1 | -7 |

  The Markov tree loads do not have this patch. Node 1 had free blocks to lose and shows the difference. Nodes 2 to 4
  had little left to lose.

## Reproduce

Unit tests, inside the image with the patched tree and the flags above:

```
pytest --noconftest tests/v1/worker/test_contiguous_cuda_pool.py tests/model_executor/model_loader/test_direct_loader.py tests/model_executor/model_loader/test_direct_loader_cuda.py
```

`--noconftest` is needed because the image lacks `tblib`, which `tests/conftest.py` imports. The new test is
`test_preallocate_activates_on_4k_uma_kernel`. The old `test_preallocate_skips_on_4k_kernel` now uses a 16 KiB page
size and is renamed `test_preallocate_skips_on_unsupported_page_size`.

For the live check, start a 4 KiB shape with this patch and `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6`.
Read the last column of the `Normal` line in `/proc/buddyinfo` on every node before and after each load. The patched
load logs `Pre-allocated ... contiguous CUDA pool` and `Resized contiguous CUDA pool`. For outputs and throughput:

```
python3 probes/compare_outputs.py run --out unpatched.json
python3 probes/compare_outputs.py run --out patched.json
python3 probes/compare_outputs.py compare unpatched.json patched.json
```

## Conclusion

On a 4 KiB `tp4-ring`, the pool stops the per-load loss of order-13 blocks, on candidate-64 and on candidate-74.
Outputs matched in every run. Throughput at concurrency 1 to 4 is within 0.3%. At concurrency 8, one candidate-74
load was 0.98% lower in aggregate. Retain for more evidence: concurrency 8 needs a second patched load, and the release
suite needs to run on a 4 KiB shape with the allocator setting changed.

## Not done

- Only one patched load on candidate-74, and no stock `expandable_segments:True` load in that boot.
- No Sonar or `bin/spark bench` run. The release benchmark runs on the owner's testbed.
- TP3 shapes need triangle cabling, and 64 KiB hosts need another kernel. Neither is available here.
- Raw client logs from the candidate-64 runs carry site names and are not included. Their per-load counts are in
  [`results.json`](results.json). The candidate-74 receipts are in [`runs/c74/`](runs/c74/).
