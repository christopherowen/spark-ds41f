# Contiguous CUDA pool on 4 KiB kernels

- **One intended variable**: the contiguous pool runs on 4 KiB integrated UMA hosts
  ([`contiguous-pool-4k.patch`](contiguous-pool-4k.patch)).
- **Patch base**: the candidate-74 series (0001..0869, released as `spark-ds41f-1126`), repository commit `18fd762c`.
  The patch applies after 0869 and is not wired into a `series` file.
- **Runs**:
  - The current results are on candidate-74 (2026-12-02): the candidate-74 vLLM tree mounted over `spark-ds41f:1120`,
    with and without this patch, through [`serve-overlay.json`](serve-overlay.json). Every change from 1120 to 1126 in
    that tree is Python. The 1126 image also has a newer sparknet, which these runs did not use. The overlay turns off
    the pre-start defragment and fan control. Receipts are in [`runs/c74/`](runs/c74/).
  - The first results were on `d3d40d94` (`spark-ds41f-1120`) with candidate-64's 0830..0843 mounted (0840 held out).
    Their raw logs carry site names and are not included; the per-load numbers are in [`results.json`](results.json).
- **Site**: four DGX Sparks in a `tp4-ring`, kernel `7.0.0-1025-nvidia` with 4 KiB pages, driver 580.178.04,
  `DeepSeek-V4.1-Flash-1017`, DSpark with 5 draft tokens and adaptive verification, prefix caching off.

## Finding

0832 preallocates the pool only when `os.sysconf("SC_PAGE_SIZE") >= 65536`. Otherwise the worker keeps
`expandable_segments:True`. One `pf_30k` trace on the 4 KiB kernel showed 81 `cuMemCreate`, 73 `cuMemUnmap` and 73
`cuMemRelease` calls. On a freshly booted host, each stock load lowered the free 32 MiB (order-13) block count by
hundreds per node, and the count stayed down afterwards (candidate-64, below).

The patch lets the 0832 path run with page-size-aware thresholds:

- On 4 KiB pages the high-order floor is 2 MiB (order 9), and the soak takes `MIGRATE_UNMOVABLE` blocks below 2 MiB.
- Page sizes other than 4096 and 65536, and discrete GPUs, still skip, unless `VLLM_CUDA_PREALLOC_POOL_MIB` is set, as
  before.
- On 64 KiB hosts the result is unchanged for the kernel's 14-order `buddyinfo` and `pagetypeinfo` layouts.
- Two helpers, `_host_page_bytes()` and `_high_order_floor_bytes()`, hold the page-size lookup and the floor used at all
  three sites.
- The log strings still say "order-13" and "sub-O13". On 4 KiB pages they mean blocks of at least 2 MiB and below
  2 MiB.

The patch does nothing on a shipped shape by itself. `tp3-triangle-4k` in `config/cluster.json` sets
`expandable_segments:True`, and 0832 skips under that setting. A 4 KiB shape would also have to drop it.

## Candidate-74

### Unit tests

In the image with the release's container flags (`--security-opt seccomp=unconfined`, `--cap-add IPC_LOCK`,
`--ulimit memlock=-1`):

| Tree | `test_contiguous_cuda_pool.py`, `test_direct_loader.py`, `test_direct_loader_cuda.py` |
|---|---|
| candidate-74 | 115 passed |
| candidate-74 + this patch | 116 passed |

The patched run is on the final code in this PR, after the helper refactor.

With Docker's default seccomp profile, 37 tests in `test_direct_loader_cuda.py` fail on both trees on `io_uring`
setup ([`unit-default-seccomp-summary.txt`](runs/c74/unit-default-seccomp-summary.txt)).

### End to end

Five loads in one boot, all with `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6`. The order was:

1. unpatched
2. unpatched
3. the batched Markov PR's tree, which does not have this patch
4. the same tree again
5. this patch

The stock 4 KiB setting, `expandable_segments:True`, was not run in this boot. The end-to-end loads ran the patch from
before the helper refactor, which changes no behaviour. The full driver log is
[`runs/c74/e2e/driver.txt`](runs/c74/e2e/driver.txt).

Pool: it ran on all four nodes. Each pre-allocated 87.5 GiB, soaked 1.1 to 11.4 GiB of blocks below 2 MiB, and resized
to 74.5 GiB for 70.3 GiB of weights with `front_clean=True` ([`pool-lines.txt`](runs/c74/e2e/P1/pool-lines.txt)).

Outputs: [`probes/compare_outputs.py`](probes/compare_outputs.py) sends 32 fixed prompts, greedy, up to 256 tokens
each, at concurrency 1, 2, 4 and 8. The patched load matched both unpatched loads 32/32 at every level. The two
unpatched loads matched each other 32/32.

Throughput, same client (tok/s):

| Concurrency | Unpatched 1 | Unpatched 2 | Patched | Patched vs unpatched mean |
|---:|---:|---:|---:|---:|
| 1 | 156.20 | 156.02 | 155.80 | -0.20% |
| 2 | 208.51 | 208.24 | 207.83 | -0.26% |
| 4 | 269.01 | 268.38 | 268.16 | -0.20% |
| 8 | 349.93 | 349.58 | 346.31 | -0.98% |

At concurrency 8, the patched load's aggregate was 0.98% lower. Its median request latency was 2.3% lower: 3.317 s
against 3.394 and 3.398 s. The two unpatched loads differ by at most 0.23%. This is one patched load.

Load time: 143 s and 112 s for the two unpatched loads, 138 s and 112 s for the Markov tree, 120 s for this patch.

Memory: `MemAvailable` after load was about 0.7 GiB higher per node with the pool: 21.19..22.43 GiB, against
20.51..21.83 GiB. The minimum during the soak was not sampled in this boot.

Order-13 blocks: the nodes had been up since an earlier production run. Node 1 started with 3,075 free order-13
blocks and nodes 2 to 4 with 564 to 792, against about 3,500 after a fresh boot. Change per node across each load:

| Load | Node 1 | Node 2 | Node 3 | Node 4 |
|---|---:|---:|---:|---:|
| unpatched 1 | -225 | -36 | -38 | -59 |
| unpatched 2 | -148 | -20 | -17 | -9 |
| Markov tree 1 | -119 | -5 | -9 | -26 |
| Markov tree 2 | -89 | -6 | -3 | +1 |
| this patch | +40 | -4 | -1 | -7 |

On node 1 the pool load gained 40 blocks, where the four loads before it lost 89 to 225. On nodes 2 to 4 every load
moved between -59 and +1, so they don't separate the arms. It is one pool load, last in the order, with no unpatched
load after it.

## Candidate-64

Free order-13 blocks per node from `/proc/buddyinfo`, read after each load in one freshly booted A/B/A boot. The stock
arms are `spark-ds41f:1120` as released, with `expandable_segments:True`. They lack 0830..0843, 0832 included.

| After | Allocator | Node 1 | Node 2 | Node 3 | Node 4 | Change from the previous row |
|---|---|---:|---:|---:|---:|---|
| gates, before any load | - | 3,539 | 3,548 | 3,544 | 3,549 | |
| `a1` stock, DSpark | expandable | 2,853 | 2,856 | 2,235 | 2,261 | -686 / -692 / -1,309 / -1,288 |
| `b1` patched, DSpark | pool | 2,844 | 2,871 | 2,260 | 2,267 | -9 / +15 / +25 / +6 |
| `a2` stock, DSpark | expandable | 2,502 | 2,565 | 1,975 | 2,003 | -342 / -306 / -285 / -264 |
| `n1` patched, no speculation | pool | 2,560 | 2,646 | 2,021 | 2,076 | +58 / +81 / +46 / +73 |
| `n2` patched, no speculation | pool | 2,596 | 2,679 | 2,042 | 2,122 | +36 / +33 / +21 / +46 |

- `b1` also carried the batched screened Markov change, which does not allocate host memory.
- `n1` and `n2` ran without speculation.
- Greedy output of `b1` matched both stock loads on 78/78 rows.
- `MemAvailable` dropped for about 4 s during the soak, to 13.9..15.4 GiB per node. Steady state was within 0.4 GiB
  of stock.

In a second candidate-64 boot, two loads of the same tree differed only in the allocator setting. The stock load took
155 to 206 order-13 blocks per node. Speed rows in that pair were within 0.6% of each other.

Candidate-64 unit tests (`test_contiguous_cuda_pool.py`, `test_direct_loader.py`): 71 passed.

## Reproduce

Unit tests, from the vLLM tree root inside the image, with the flags above. `--noconftest` is needed because the image
lacks `tblib`, which `tests/conftest.py` imports.

```
pytest --noconftest tests/v1/worker/test_contiguous_cuda_pool.py tests/model_executor/model_loader/test_direct_loader.py tests/model_executor/model_loader/test_direct_loader_cuda.py
```

The new test is `test_preallocate_activates_on_4k_uma_kernel`. The old `test_preallocate_skips_on_4k_kernel` now uses a
16 KiB page size and is renamed `test_preallocate_skips_on_unsupported_page_size`.

Live check, per load:

1. Start the cluster with `bin/spark --cluster-config <overlay> cluster start --apply --unqualified-shape`, using
   [`serve-overlay.json`](serve-overlay.json) with the tree path filled in.
2. Read the last column of the `Normal` line in `/proc/buddyinfo` on every node, before the load and after
   `cluster stop`.
3. Run the client against the server:

```
python3 probes/compare_outputs.py run --out unpatched.json
python3 probes/compare_outputs.py run --out patched.json
python3 probes/compare_outputs.py compare unpatched.json patched.json
```

## Conclusion

- **Freshly booted 4 KiB `tp4-ring` (candidate-64):** stock loads lost 264 to 1,309 order-13 blocks per node, and loads
  with the pool changed the count by -9 to +81.
- **Candidate-74:** the pool runs, outputs match, and throughput at concurrency 1 to 4 is within 0.3%. Order-13 blocks
  separate the arms only on the one node that still had them to lose, from one pool load.
- **Concurrency 8:** the one candidate-74 pool load was 0.98% lower in aggregate.

Retain for more evidence. That needs a second pool load and a stock `expandable_segments:True` load in the same boot,
and the release suite on a 4 KiB shape with the allocator setting changed.

## Not done

- One patched load on candidate-74, and no stock `expandable_segments:True` load in that boot.
- No Sonar or `bin/spark bench` run. The release benchmark runs on the owner's testbed.
- TP3 shapes need triangle cabling, and 64 KiB hosts need another kernel. Neither is available here.
- `probes/compare_outputs.py` and the two unpatched receipts are the same files as in the batched Markov PR.
