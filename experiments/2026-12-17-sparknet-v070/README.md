# sparknet `v0.7.0` -> `v0.8.0` (`dgx-spark-networking`) on `tp4-ring`

## Hypothesis and Purpose

Upgrade `sparknet` from `v0.6.0` + 2 local patches (`candidate-83/sparknet/series`:
`0001-roce-proxy-event-driven-futex-wakeup.patch`,
`0002-roce-proxy-poll-busy-mode-for-large-prefill.patch`) to upstream
`dgx-spark-networking v0.8.0` (`af9b91502e72`, 0 local patches):

1. Drop both local `sparknet` patches by consuming upstream `v0.8.0` directly,
   preserving `0.0` idle wakeups/s, prefill poll-busy mode, `ROCE_ABI_VERSION == 10`,
   exact TileLang PDL compliance, and 0-ULP determinism.
2. Adopt the unified C/C++17/Python library surface (`include/sparknet.h`,
   `include/sparknet.hpp`, `sparknet.native`, `sparknet paths`, public
   `sparknet.oneshot` host-proxy lifecycle API and `collective_kernel_builders()`).
3. Reduce `tp4-ring` one-shot RoCE collective latency via split-half cut-through
   `ring4` relay, `256 B` inline RDMA, and single-lane small-collective dispatch.

## Base and Single Causal Variable

- **Base commit:** `759419e964f76b9df154a9828ebe1dd3760687a4` (`spark-ds41f-1214`)
- **Single variable:** `sparknet` upstream pin (`v0.6.0` + 2 patches -> `v0.7.0`,
  then refined to `v0.8.0` with 0 local patches). `vllm`, `nccl`, `tilelang`,
  `spark_ds41`, base image, checkpoint (`DeepSeek-V4.1-Flash-1214`), and all
  serving arguments are unchanged from `spark-ds41f-1214`.

## Arms and ImageProvenance

| Arm | Lock / Profile | `sparknet` Pin (Patches) | Built Image Digest (`dgx1`) |
| --- | --- | --- | --- |
| `base-1214` | `tp4-1214-dev.json` (`config/cluster.json`) | `v0.6.0` (`b01f350d061a`, 2 patches) | `sha256:a4d0e6fc7abd4cc933cb76ae68a6862e368362fcbdcef3a593e5496da7c7fd7e` |
| `v070` | `tp4-dev.json` (`upstreams.lock.json`) | `v0.7.0` (`f9bb59beaa1a`, 0 patches) | `sha256:b6769cf66312811623fa80f9db1cee1aac4cad316cbb5ee04918ce6cfc9e3a6b` |
| `v080` | `tp4-v080-dev.json` (`upstreams-v080.lock.json`) | `v0.8.0` (`af9b91502e72`, 0 patches) | `sha256:e7b085bbe7a069ea64b54cecde95c89af1d1f9c3a449c2e370f86827e14a50cf` |

## Exact Commands

```sh
# Offline checks
bin/spark --cluster-config experiments/2026-12-17-sparknet-v070/tp4-v080.json doctor
python3 -m unittest tests/test_doctor.py tests/test_source_locks.py

# Prepare, build, and in-image PDL + binding verification (on dgx1)
bin/spark --cluster-config experiments/2026-12-17-sparknet-v070/tp4-v080.json build prepare
bin/spark --cluster-config experiments/2026-12-17-sparknet-v070/tp4-v080.json build check
bin/spark --cluster-config experiments/2026-12-17-sparknet-v070/tp4-v080.json build image --apply
docker run --rm --entrypoint "" --gpus=all --ipc=host -v ~/projects/spark-ds41f:/repo:ro \
  spark-ds41f:exp-sparknet-v080 \
  python3 -m pytest /repo/packages/spark_ds41/tests/kernels/test_deepseek_v41_tilelang_pdl.py -q

# Distribute and run benchmarks inside shared cluster window
bin/spark --cluster-config experiments/2026-12-17-sparknet-v070/tp4-v080-dev.json cluster sync --apply
bin/spark --cluster-config experiments/2026-12-17-sparknet-v070/tp4-1214-dev.json cluster start --replace --apply
bin/spark --cluster-config experiments/2026-12-17-sparknet-v070/tp4-1214-dev.json bench \
  --suite /tmp/sparknet-grid-prefill.json --label base-1214-v060 \
  --output results/private/sparknet-v080/base-1214 --compare none
bin/spark --cluster-config experiments/2026-12-17-sparknet-v070/tp4-v080-dev.json cluster start --replace --apply
python3 scripts/sonar_determinism.py http://127.0.0.1:8000
bin/spark --cluster-config experiments/2026-12-17-sparknet-v070/tp4-v080-dev.json bench \
  --suite /tmp/sparknet-grid-prefill.json --label v080-b1 \
  --output results/private/sparknet-v080/b1 --compare results/private/sparknet-v080/base-1214
# Repeat boot (v080-b2) with identical commands
```

## Verification Gates (All Passed)

- **Offline host tests**: `bin/spark doctor` clean (`0` errors, `0` warnings) for
  `tp4.json`, `tp4-v071.json`, `tp4-v080.json`, and `config/cluster.json`;
  `tests/test_doctor.py` + `tests/test_source_locks.py` `161/161 OK`.
- **In-image verification (`spark-ds41f:exp-sparknet-v080`)**:
  - `sparknet --version` -> `sparknet 0.8.0`; `sparknet paths --json` resolves all
    7 bundled C/C++/CUDA headers (`sparknet/_include/`) and 2 C sources.
  - Public Python API verified: `proxy_abi_version() == 10`, `proxy_loaded() is True`,
    `get_host_busy_callbacks() is not None`, `collective_kernel_builders()` returns
    all 4 builders.
  - `test_deepseek_v41_tilelang_pdl.py`: `15/15` passed (`0` PDL violations).
- **Live cluster health (`tp4-ring`, `v0.8.0`)**:
  - `bin/spark doctor --live`: `configuration OK` (only pre-existing weight shard
    fragmentation warning).
  - Idle RoCE proxy wakeups (3 s sample): `sparknet-proxy` `12 -> 12` (`0.0/s`),
    `roce-lease-watc` `1622 -> 1622` (`0.0/s`).
  - Temperature-0 determinism (`sonar_determinism.py`, 192 tokens): `identical: true`,
    `logprobs: true`, `0` token diffs and `0` logprob diffs across `c8`, `staggered`,
    `mixed` (with long prompt), `cached`, and `again`.
  - RDMA `packet_seq_err` across all 16 ports (`dgx1..dgx4`): `0` before, `0` after
    (`delta = 0`).

## Runs and Measurements

### 1. Unfavorable Initial Run: `v0.7.0` Multi-Chunk Cut-Through (`tp4-ring`, `screen` suite)

`v0.7.0` used 3-tier multi-chunk `ring4` hop-1 posting (`32 KiB` / `64 KiB` / `128 KiB`
separate `ibv_post_send` calls) and `DEFAULT_SINGLE_LANE_MAX_BYTES = 4096`.

- `screen` suite (`results/private/sparknet-v070/b1`, compared against recorded
  `manifests/suites/2026-12-09-spark-ds41f-1209-tp4`):
  - `c16` closed-loop: `281.13 tok/s` (`-0.36% ± 0.94%`, same as `1209`'s `282.14`;
    TTFT p99 `0.464 s` vs `0.487 s`, TPOT p50 `56.30 ms` vs `56.75 ms`, `0` failures).
  - `prefill`: `32K` `9,925.4 tok/s` (`+2.30%`), `262K` `10,380.7 tok/s` (`+1.50%`)
    — later shown to be `1209 -> 1214`, not `sparknet`.
  - `grid`: `16x96 @4K` regressed to **`41.004 ms`** (`+6.78%` vs `1209`'s `38.399 ms`,
    `+6.3%` vs `base-1214`'s `38.577 ms`); 20-shape geometric mean `+1.76%` vs `1209`.
  - Memory / thermals: min free RAM `15.07 / 17.19 / 17.31 / 17.11 GiB`, `0.0 GiB`
    swap growth, `0.0 ms` thermal slowdown / power cap.

### 2. Isolated 4-Node RoCE Collective Microbenchmark (`tp4-ring`, CUDA-graphed `all_reduce`, BF16, p50 µs)

Direct 4-node microbenchmark (20 ops/CUDA graph, 120 samples, `dgx1..dgx4`) isolated
the root cause of `v0.7.0`'s large-payload regression: on a shared RC QP, hop-2 cannot
leave before `loc_bytes` finishes at `2T`, so multi-chunking (`3..4` separate
`ibv_post_send` doorbells) added PCIe MMIO doorbell + DMA fragmentation overhead up to
`+10.8 µs` at `2 MiB`, while `SINGLE_LANE_MAX_BYTES = 4096` regressed `4 KiB` by
`+0.31 µs`.

Replacing multi-chunking with a **4-WR single-doorbell split-half** (`post_split_half`:
`rel_data -> unsignaled inline progress -> loc_data -> signaled inline GPU flag`,
`>= 8 KiB`) and retuning `DEFAULT_SINGLE_LANE_MAX_BYTES = 2048` (released in `v0.7.1`
and `v0.8.0`) eliminated the regression across all sizes:

| Payload (B) | DS4.1 Shape | `v0.6.0` p50 | `v0.7.0` p50 | `v0.7.1`/`v0.8.0` p50 | vs `v0.6.0` | vs `v0.7.0` |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `1,024` | small | `11.00 µs` | `10.78 µs` | **`10.80 µs`** | `-1.8%` | `+0.2%` |
| `4,096` | small | `11.63 µs` | `11.94 µs` | **`11.68 µs`** | `+0.4%` | `-2.2%` |
| `8,192` | small | `12.63 µs` | `12.66 µs` | **`12.30 µs`** | `-2.6%` | `-2.8%` |
| `10,240` | `1x2` | `13.16 µs` | `13.26 µs` | **`12.86 µs`** | `-2.3%` | `-3.0%` |
| `15,360` | `1x3` | `14.25 µs` | `14.25 µs` | **`13.95 µs`** | `-2.1%` | `-2.1%` |
| `30,720` | `1x6` | `17.21 µs` | `17.23 µs` | **`16.54 µs`** | `-3.9%` | `-4.0%` |
| `61,440` | `2x12` | `23.13 µs` | `23.17 µs` | **`22.24 µs`** | `-3.8%` | `-4.0%` |
| `81,920` | `8x16` | `26.38 µs` | `26.36 µs` | **`25.35 µs`** | `-3.9%` | `-3.8%` |
| `122,880` | `8x24` | `33.59 µs` | `33.43 µs` | **`32.16 µs`** | `-4.3%` | `-3.8%` |
| `163,840` | `16x32` | `39.85 µs` | `37.72 µs` | **`37.76 µs`** | `-5.2%` | `+0.1%` |
| `245,760` | `16x48` | `51.46 µs` | `49.98 µs` | **`49.01 µs`** | `-4.8%` | `-1.9%` |
| `368,640` | `12x72` | `68.76 µs` | `67.08 µs` | **`65.88 µs`** | `-4.2%` | `-1.8%` |
| `491,520` | `16x96` | `84.35 µs` | `85.81 µs` | **`83.15 µs`** | `-1.4%` | `-3.1%` |
| `786,432` | ~150 rows | `123.28 µs` | `126.58 µs` | **`122.52 µs`** | `-0.6%` | `-3.2%` |
| `1,048,576` | `1 MiB` | `156.58 µs` | `163.06 µs` | **`155.79 µs`** | `-0.5%` | `-4.5%` |
| `2,097,152` | `2 MiB` | `293.98 µs` | `304.76 µs` | **`293.99 µs`** | `0.0%` | `-3.5%` |

### 3. Apples-to-Apples `1214 (v0.6.0)` vs `1214 (v0.8.0)` on `tp4-ring` (2 Candidate Boots)

Because `spark-ds41f-1214` had no prior recorded Sonar `grid`/`prefill` suite,
`base-1214-v060` (`tp4-1214-dev.json`) was measured alongside two independent boots of
`v0.8.0` (`v080-b1`, `v080-b2`), all cooled below `49 °C` before every step under the
same `dgx-fan-control` performance curve (`0.0 ms` thermal slowdown / power cap on all
nodes).

#### Engine Decode Step Grid (20 shapes, ms/step, 95% Bonferroni CI)

| Shape | `base-1214` (`v0.6.0`) | `v080-b1` (vs base) | `v080-b2` (vs base) | `b1 -> b2` repeat |
| :--- | ---: | ---: | ---: | ---: |
| `1x2 @4K` | `13.014` | `13.071` (`+0.44%` worse) | `13.040` (`+0.20%` same) | `-0.23%` same |
| `4x8 @4K` | `15.036` | `15.109` (`+0.48%` same) | `14.948` (`-0.59%` same) | `-1.06%` better |
| `8x16 @4K` | `17.081` | `17.188` (`+0.63%` same) | `17.171` (`+0.53%` same) | `-0.09%` same |
| `16x32 @4K` | `22.479` | `22.559` (`+0.35%` same) | `22.511` (`+0.14%` same) | `-0.21%` same |
| `1x3 @4K` | `13.596` | `13.601` (`+0.03%` same) | `13.601` (`+0.03%` same) | `0.00%` same |
| `4x12 @4K` | `15.748` | `15.931` (`+1.16%` worse) | `15.810` (`+0.39%` same) | `-0.76%` same |
| `8x24 @4K` | `19.519` | `19.799` (`+1.43%` worse) | `19.699` (`+0.92%` same) | `-0.50%` same |
| `16x48 @4K` | `26.921` | `26.823` (`-0.37%` same) | `27.155` (`+0.87%` same) | `+1.24%` same |
| `1x6 @4K` | `14.467` | `14.414` (`-0.36%` same) | `14.417` (`-0.34%` same) | `+0.02%` same |
| `2x12 @4K` | `15.743` | `15.796` (`+0.34%` same) | `15.777` (`+0.22%` same) | `-0.12%` same |
| `4x24 @4K` | `18.896` | `19.237` (`+1.80%` worse) | `18.692` (`-1.08%` better) | `-2.83%` better |
| `8x48 @4K` | `25.948` | `26.224` (`+1.06%` same) | `26.061` (`+0.44%` same) | `-0.62%` same |
| `12x72 @4K` | `34.130` | `34.649` (`+1.52%` worse) | `34.779` (`+1.90%` worse) | `+0.37%` same |
| `16x96 @4K` | `38.436` | `38.726` (`+0.75%` same) | `39.110` (`+1.75%` worse) | `+0.99%` same |
| `1x3 @64K` | `13.529` | `13.538` (`+0.06%` same) | `13.581` (`+0.38%` same) | `+0.32%` same |
| `8x24 @64K` | `19.788` | `19.891` (`+0.52%` same) | `19.831` (`+0.22%` same) | `-0.30%` same |
| `16x48 @64K` | `26.794` | `27.100` (`+1.14%` same) | `27.071` (`+1.04%` same) | `-0.11%` same |
| `1x3 @256K` | `13.393` | `13.486` (`+0.69%` same) | `13.310` (`-0.62%` better) | `-1.31%` better |
| `8x24 @256K` | `19.589` | `19.846` (`+1.31%` worse) | `19.704` (`+0.58%` same) | `-0.71%` same |
| `1x3 @1016K` | `13.336` | `13.456` (`+0.90%` worse) | `13.615` (`+2.09%` worse) | `+1.18%` worse |
| **Geomean (20)** | — | **`+0.69% ± 0.14%` worse** | **`+0.45% ± 0.14%` worse** | **`-0.24% ± 0.16%`** |

#### Cold Prefill (tok/s, 3 repeats each, cooled `< 49 °C`)

| Size | `base-1214` (`v0.6.0`) | `v080-b1` | `v080-b2` | Verdict |
| ---: | ---: | ---: | ---: | :--- |
| `32,768` | `9,933.1 ± 0.87%` | `9,877.7` (`-0.56% ± 0.73%`) | `9,872.6` (`-0.61% ± 0.86%`) | same |
| `262,144` | `10,369.1 ± 2.11%` | `10,376.7` (`+0.07% ± 1.94%`) | `10,338.9` (`-0.29% ± 1.77%`) | same |

#### Memory, Startup, and Thermals

| Metric | `base-1214` (`v0.6.0`) | `v080-b1` | `v080-b2` |
| :--- | ---: | ---: | ---: |
| Startup ready time | `+70.2 s` | `+80.3 s` (1st boot JIT) | `+73.2 s` |
| Min free RAM head / workers (GiB) | `15.55` / `17.56–17.78` | `15.35` / `17.45–17.65` | `15.35` / `17.5+` |
| Swap growth (GiB) | `0.0` | `0.0` | `0.0` |
| Thermal slowdown / power cap (ms) | `0.0` / `0.0` | `0.0` / `0.0` | `0.0` / `0.0` |

## Conclusion

- **Maintenance & correctness**: `dgx-spark-networking v0.8.0` cleanly upstreams both
  local `sparknet` patches (`patch_count: 2 -> 0`), passes all offline, in-image PDL
  (`15/15`), live `doctor`, `0.0` idle wakeups/s, 0-ULP determinism, and zero RDMA
  `packet_seq_err` gates, and provides public Python host-proxy lifecycle bindings
  (`get_host_busy_callbacks()`, `wake_proxies()`, `proxy_abi_version()`,
  `collective_kernel_builders()`) plus bundled C/C++17 headers.
- **Performance**:
  - In isolated 4-node `tp4-ring` CUDA-graphed `all_reduce`, `v0.8.0`'s 4-WR
    single-doorbell split-half cut-through beats `v0.6.0` by `-2.1%` to `-5.2%` across
    `8 KiB .. 360 KiB` and `-1.4%` at `480 KiB` (recovering `+2.28 ms` on `16x96` vs
    `v0.7.0`'s multi-chunk relay).
  - Inside end-to-end `spark-ds41f` `tp4-ring` serving, prefill (`32K`/`262K`) is
    statistically unchanged (`same`), 16/20 decode grid shapes on `b2` are `same` or
    `better`, and the 20-shape decode geometric mean is slightly slower (`+0.69%` on
    `b1`, `+0.45%` on `b2`, repeat margin `-0.24%`), concentrated in `12x72` (`+1.5%`
    to `+1.9%`) and `16x96` (`+0.75%` to `+1.75%`).
  - **Follow-up before promotion**: Before promoting `v0.8.0` into `config/cluster.json`,
    investigate the `+0.45%..+0.69%` end-to-end decode delta (e.g. comparing
    `SPARKNET_ROCE_SINGLE_LANE_MAX_BYTES=0` vs `2048` and checking whether `post_split_half`
    at `>= 320 KiB` interacts with concurrent L2 prefetch C2C traffic during live serving),
    and migrate `packages/spark_ds41/spark_ds41/{runner/cudagraph.py,worker/mixin.py}`
    and `test_deepseek_v41_tilelang_pdl.py` onto the public `sparknet.oneshot` API in
    the promotion commit.
