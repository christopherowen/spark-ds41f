# Sparknet 0.6.0 RoCE Proxy Prototype (`_roce_proxy.c`)

- **Date:** 2026-12-01
- **Upstream base:** `sparknet 0.6.0` (`b01f350d061a6434c2186df73fa568ab4a9e4aa0`)
- **Container / toolchain:** `spark-ds41f:canonical-vllm-de7cf7f8-r55` (`gcc 13.3.0`, `libibverbs1` / `ibverbs-providers` `50.0-2ubuntu0.2`, `libmlx5.so.1.24.50.0`)
- **Hardware verified on:** `dgx4` exclusively (GB10 Grace 10× A725 + 10× X925, 4× ConnectX-7 HCAs: `rocep1s0f0`, `rocep1s0f1`, `roceP2p1s0f0`, `roceP2p1s0f1`). Zero commands touched `dgx1..dgx3` or modified host network configuration.
- **Candidate patch:** [0001-roce-proxy-inline-selective-cq-and-idle-backoff.patch](0001-roce-proxy-inline-selective-cq-and-idle-backoff.patch) (`2 files changed, 425 insertions(+), 81 deletions(-)`: `sparknet/oneshot/_roce_proxy.c`, `tests/oneshot_sim/simulate.c`).

---

## Summary of Changes (Proxy-Only, Wire ABI 10 & P2P ABI 1 Unchanged)

1. **`IBV_SEND_INLINE` up to `512 B` for `data_wr` (both collectives and P2P):**
   - `create_rc_qp()` requests `max_inline_data = 512` with graceful fallback (`512 → 256 → 128 → 64 → 16` on `EINVAL`/`ENOMEM`/`EOPNOTSUPP`) and clamps the recorded cap to `ROCE_MAX_INLINE_DATA = 512`.
   - `roce_hca_t.max_inline_data` stores the minimum granted cap across QPs on each HCA (exposed read-only at `roce_hca_stat` / `roce_p2p_hca_stat` index `3`).
   - `post_fragment()` and `p2p_post_stripe()` set `IBV_SEND_INLINE` on `data_wr` whenever `stripe_bytes <= hca->max_inline_data`. On 2-stripe `tp3-triangle` / `tp4-ring`, every message `<= 1024 B` (all 6–7 tiny vocab/Markov `all_gather`s and small `fused_wqa_wkv` shards) avoids the extra PCIe DMA read roundtrip.
   - Memory ordering: GPU `fence.sc.sys` + doorbell `__ATOMIC_ACQUIRE` (and `dmb oshld` / `lfence` in `ring4` relay) already order CPU loads from pinned memory before `ibv_post_send` copies inline data into the WQEBB.

2. **Selective CQ signaling (`1/16` per QP) + gated `drain_cq`:**
   - Each `(hca, peer)` QP tracks `outstanding[p]`, `unsignaled[p]`, `primed[p]`, and per-HCA `signaled_in_flight`.
   - A fragment sets `IBV_SEND_SIGNALED` when:
     - `!hca->primed[p]` (very first fragment on that QP — preserves single-op `writes_completed_per_hca` visibility for `tests/gpu/test_oneshot_gpu.py::test_payload_is_striped_across_every_hca`), OR
     - `batch == ROCE_SIGNAL_INTERVAL` (`16`), OR
     - `hca->outstanding[p] + 1 >= ROCE_SEND_WATERMARK` (`64`).
   - `wr_id` packs `(batch << 8) | peer` (`batch == 0` for unsignaled WRs). `drain_cq` / `p2p_drain_cq` decode `peer = wr_id & 0xff` (preserving exact rank attribution even on error CQEs from unsignaled WRs) and decrement `outstanding[peer]` / increment `writes_completed` by `batch`.
   - **SQ-depth & deadlock safety proof:**
     - Every fragment posts at most 2 WRs (`data_wr` + `flag_wr`). `outstanding[p] < ROCE_SEND_WATERMARK` (`64`) before posting, so at most `128` un-reaped WRs ever occupy a QP whose requested `max_send_wr` is `ROCE_SEND_DEPTH = 256` (ConnectX-7 grants `341` WRs / `4096` WQEBBs at `max_inline_data = 512`, of which 64 worst-case 512 B inline + 4 B flag pairs use `704` WQEBBs = `17.2%`).
     - Because `libmlx5` advances `sq.tail` only when CQEs are reaped, keeping `outstanding[p]` un-decremented until the batch's signaled CQE is polled makes `2 * outstanding[p]` an exact upper bound on `libmlx5`'s `(cur_post - tail)` — `mlx5_wq_overflow` (`ENOMEM`) is impossible.
     - Because any post bringing `outstanding[p]` to `ROCE_SEND_WATERMARK` is forced `signaled`, `unsignaled[p] == 0` on entry to `while (hca->outstanding[p] >= ROCE_SEND_WATERMARK)`, guaranteeing at least one signaled WR is in flight — deadlock is impossible.
   - `drain_cq` in `post_op`, `proxy_main`, and `p2p_proxy_main` is gated on `hca->signaled_in_flight > 0` (and in `relay_both_directions_mode` also checks every `4096` spins for error CQEs).

3. **Wall-clock progressive idle backoff + zero idle `ibv_poll_cq`:**
   - Replaces iteration-counted `ROCE_IDLE_SPINS = 20000000` and flat `20 us` `nanosleep` in both `proxy_main` and `p2p_proxy_main` with `CLOCK_MONOTONIC_RAW` tiers:
     - `0 .. 2 ms` idle: tight spin (`yield` / `pause`), checking `CLOCK_MONOTONIC_RAW` every 64 polls,
     - `2 .. 50 ms` idle: `20 us` `nanosleep`,
     - `50 .. 250 ms` idle: `200 us` `nanosleep`,
     - `> 250 ms` idle: `3000 us` (`3 ms`) default deep sleep (configurable via `SPARKNET_ROCE_IDLE_SLEEP_US` in `0..100000`, where `0` disables sleeping and values `< 200` clamp intermediate tiers).
   - Also applies `prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0)` to `sparknet-p2p` for parity with `sparknet-proxy`.

---

## Verification & Empirical Measurements on `dgx4`

### 1. Live ConnectX-7 Hardware Verification (`rocep1s0f0..roceP2p1s0f1`)

- All 4 physical QSFP ports on standalone `dgx4` are currently unlinked (`Link detected: no`, `IBV_PORT_DOWN`), so `ibv_modify_qp(RTR)` returns `ENETUNREACH` without modifying host net config (left untouched). Live wire RDMA WRITE latency (`inline` vs `non-inline` and `1/16` selective signaling) should be measured in the multi-node cluster window on `dgx1..dgx3`.
- Verified live `create_rc_qp()` + `ibv_query_qp(IBV_QP_CAP)` on all 4 ConnectX-7 HCAs on `dgx4`:
  - `rocep1s0f0`, `rocep1s0f1`, `roceP2p1s0f0`, `roceP2p1s0f1`: **all 4** succeed on the first attempt (`req=512`), reporting hardware `max_inline_data = 572`, `max_send_wr = 341`, `max_send_sge = 1` (`4096` WQEBBs); `create_rc_qp()` clamps to `512 B`.
  - Ceiling sweep on `rocep1s0f0`: ConnectX-7 accepts `req` up to `816 B` (`granted = 828 B`, `max_send_wr = 256`) and rejects `>= 832 B` with `EINVAL`.
  - Disassembly of container `libmlx5.a` (`rdma-core 50.0`, `_mlx5_post_send` and `mlx5_send_wr_set_inline_data_rc_uc`) confirmed `IBV_WR_RDMA_WRITE | IBV_SEND_INLINE` checks `total_inline_bytes <= qp->max_inline_data` (`572 B` at `qp+568`), giving `60 B` of headroom above our `512 B` cap.

### 2. Live `LPI-3` Residency, Wakeup Rate & Doorbell Latency (`dgx4` Cortex-X925 `cpu5`)

Measured running the actual compiled `_roce_proxy.c` `proxy_main()` thread (`PR_SET_TIMERSLACK=1`, pinned to `cpu5`, harness pinned to Cortex-A725 `cpu0`, 4 HCAs, 2-second settle + 8-second idle window):

| Build / Config | `cpu5` `LPI-0` | `cpu5` `LPI-3` (Deep Sleep) | Cluster `cpu5..9` Avg `LPI-3` | Proxy `vol_ctx/s` | Idle `ibv_poll_cq/s` | `10 ms` Idle Lat (p50 / max) | `100 ms` Idle Lat (p50 / max) | `600 ms` Cold Lat (p50 / max) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stock `sparknet 0.6.0`** (`20M` spin, `20 us` nap, `TIMERSLACK=1`) | `90.0%` | **`0.0%`** | `76.6%` | **`46,442.5/s`** | **`2,902.5/s`** | `0.14 / 0.18 us` *(still spinning)* | `14.88 / 21.02 us` | `12.53 / 16.75 us` |
| **Patched (`3000 us` default)** | **`2.0%`** | **`93.7%`** | **`99.2%`** | **`291.3/s`** (**`-99.4%` / `159×`**) | **`0.0/s`** (**`-100%`**) | `16.37 / 21.25 us` | `19.76 / 135.28 us` | `2.09 / 3.11 ms` |
| **Patched (`5000 us`)** | `1.2%` | `95.9%` | `98.4%` | `184.4/s` (`-99.6%` / `252×`) | `0.0/s` | `17.20 / 21.44 us` | `22.61 / 137.90 us` | `2.20 / 4.48 ms` |

**Active decode burst (`138` collectives/step, `100 us` inter-op gap, 3-rank 2-stripe / 4-HCA, warmed):**
- **Stock `0.6.0`:** doorbell-to-post `p50 = 0.19 us`, `p95 = 0.24 us`, `max = 0.24 us`, **`2,157,417` `ibv_poll_cq()` calls/step** (hammering CQ rings on all 4 HCAs during every `100 us` inter-op spin gap).
- **Patched:** doorbell-to-post **`p50 = 0.16 us`, `p95 = 0.18 us`, `max = 0.22 us`**, **`36` `ibv_poll_cq()` calls/step** (`9` signaled batches × `4` HCAs = **`59,928×` fewer CQ polls**).

Note: `3000 us` (`3 ms`) is chosen as the default over `5000 us` because it already achieves **`93.7%` core `LPI-3` / `99.2%` cluster `LPI-3`** and `159×` fewer wakeups while keeping worst-case cold wakeup bounded to `3.11 ms` (`1.37 ms` tighter tail than `5 ms`).

### 3. Build, Sanitizers & Unit Tests

- Strict compile against real `libibverbs`: `gcc -O2 -std=gnu11 -Wall -Wextra -Werror -shared -fPIC sparknet/oneshot/_roce_proxy.c -libverbs -lpthread` -> **0 warnings, 0 errors**.
- Loaded via `sparknet.oneshot._proxy.load()` -> ABI `10` / P2P ABI `1`, `Layout` and `P2PLayout` intact.
- `tests/oneshot_sim/simulate.c` under `-Wall -Wextra -Werror -fsanitize=address,undefined`:
  - **PASS** across 31,000 collectives (`direct3`, `ring4`, `mesh4`, `1/2/4` stripes, `broadcast` + `exchange`, `mesh_rotate`, `UINT32_MAX` wrap), `p2p` credit ring (`w2`/`w4`/wrap), `532,183` inline data writes + `193,746` DMA writes, `50,383 / 801,708` signaled flags (`93.72%` CQE reduction), SQ watermark drain test, unsignaled error-CQE peer attribution, `create_rc_qp` fallback (`572`/`128`/`16`), and `SPARKNET_ROCE_IDLE_SLEEP_US` parsing/tier boundaries.
- Full `sparknet` unit suite (`python3 -m unittest discover -s tests -p "test_*.py" -v`): **`102 / 102` tests OK** (`12.997 s`).
- Clean patch verification: `git apply --check` + `git apply` + `git diff --check` on untouched `b01f350d` -> **clean**.

---

## Analysis of Item 4: Zero-Byte Stripe / Single-Lane Small-Message Routing

**Decision: Keep cleanly separated from this proxy-only patch.**

Inspecting `_device.py`, `_oneshot_tilelang.py`, `_allgather_tilelang.py`, `_reducescatter_tilelang.py`, `_exchange_tilelang.py`, and `_roce_proxy.c`:
- Every GPU kernel calls `roce_wait_peers` / `roce_wait_flags` **without `nbytes`**, statically waiting for all `ROCE_HCA_COUNT` flag lanes per peer (2 lanes on `tp3-triangle`, 2 neighbor + 4 opposite relay lanes on `tp4-ring`).
- Skipping zero-byte stripe flags or routing `<= 512 B` onto a single lane would therefore require a coordinated protocol change across `_device.py`, all 4 TileLang kernels (recompiling every launcher), `relay_both_directions_mode`, `trace.py`, `LauncherGeometryTest`, and a wire ABI bump (mixed-version ranks would hang).
- Meanwhile, once `IBV_SEND_INLINE` + selective CQ signaling are in place, the extra 4-byte flag-only WR on an idle secondary HCA executes in parallel with the primary HCA's inline `data_wr + flag_wr` and costs only ~`0.1–0.2 us` of CPU post time (`~1–2 us` total on `tp3`, `~3–5 us` on `tp4-ring` per `16 B` op — `~5–25 us/step` across the 5 Markov steps).
- Shipping the proxy-only patch first delivers the full energy fix (`0% → 93.7%` `LPI-3`, `159×` fewer wakeups, `0/s` idle `ibv_poll_cq`), full `512 B` inline payload elimination of PCIe DMA reads, and `93.75%` CQE / `59,928×` active CQ-poll reduction with zero ABI or TileLang kernel churn. Single-lane small-message routing can be evaluated independently afterward if trace profiles still show measurable `16 B` relay overhead on `tp4-ring`.
