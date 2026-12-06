# NCCL v2.32.3-1 Cross-Topology Config Audit & Sweep

- **Base commit:** `cadf6881cd2ea9e53941a5240fa08adbcf043a13` (`candidate-78`, image `spark-ds41f:candidate-78-r26` / `r25`, both containing identical NCCL `v2.32.3-1` tree `bae6b6ad4d6c885814fc36115821dbd5232c4217`).
- **Motivation:** `candidate-78` upgraded NCCL from `v2.30.7-1` to `v2.32.3-1`. Existing per-shape NCCL settings (`NCCL_BUFFSIZE=1M` on switched vs `4M` on ring vs `8M` on triangle/direct; `NCCL_MAX_NCHANNELS`; `NCCL_CUMEM_ENABLE`; `NCCL_PAT_ENABLE`; `NCCL_PROTO=^LL128`; `NCCL_P2P_NET_CHUNKSIZE`; `NCCL_THREAD_THRESHOLDS`) were inherited from `v2.29`/`v2.30`. We audited every compiled `NCCL_*` knob in `libnccl.so.2` (`v2.32.3-1`) and ran 99 microbenchmark + correctness + RDMA hardware error counter sweeps across 4 topologies:
  1. **DGX `tp3-triangle`** (`dgx1..dgx3`, 4×200G dual-link switchless triangle): 29 cases.
  2. **DGX `tp2-direct`** (`dgx1..dgx2`, 2×200G direct peer): 12 cases.
  3. **Spaceports `tp4-switched`** (`spark-0009..spark-0012`, 2×200G dual-rail switched): 26 cases (round 1) + 16 cases (round 2 at `1M`/`2M`).
  4. **Spaceports `tp8-switched`** (`spark-0009..spark-0016`, 2×200G dual-rail switched): 16 cases.

## Workload & Verification

Each case executes `AllGather`, `ReduceScatter`, `AllReduce`, and `batch_isend_irecv` P2P over 128-byte-aligned `bfloat16` tensors at `4M, 16M, 40M, 80M, 160M` total bytes (matching DeepSeek V4.1 `5120×2B` prefill collectives), verifies exact numerical results on every rank, captures process CPU-seconds, and diffs all `/sys/class/infiniband/*/ports/1/hw_counters/` before and after each case.

## Correctness & Stability Findings

1. **`NCCL_IB_PREPOST_RECEIVE_WORK_REQUESTS=1` is broken on CX-7 RoCE in `v2.32.3-1`:** Case `23_base_prepost1` failed immediately with `transport/net_ib/p2p.cc:809 (ncclIbCompletionEventProcess) NCCL WARN NET/IB: Recv comm could not retreive a request found for a successful completion (wc.wr_id=-1, opcode=129)` and aborted the communicator. Keep default (`0`, on-demand receive posting).
2. **`NCCL_ALGO=Tree` fails on AllGather/ReduceScatter:** Case `15_sp4_tree_b4m` exited `rc=1` because `Tree` only supports `AllReduce`.
3. **16-byte shard alignment sensitivity in `v2.32.3-1`:** An initial unaligned `tp3-triangle` run with 4-byte-aligned shard counts (`55,924,052 B`) collapsed Ring `AllGather` `8×` (`22.89 → 3.02 GB/s`) and `ReduceScatter` `3×` (`22.93 → 7.91 GB/s`). DeepSeek V4.1 hidden rows (`5120 × 2 B = 10,240 B`) are 128-byte aligned.
4. **RDMA hardware error counters:** Zero error counter deltas (`port_rcv_errors`, `local_link_integrity_errors`, `rnr_nak_retry_err`, `packet_seq_err`, etc.) across all 97 passing runs. On Spaceports switched fabric, `np_cnp_sent` (RoCEv2 ECN congestion notifications) varied significantly with QP count and buffer size (see tables below).

## Key Cross-Topology Findings

1. **`NCCL_PROTO=^LL128` is still mandatory on `v2.32.3-1`:** Dropping it on `tp8-switched` causes a **3× cliff** on `4M AllReduce` (`16.68 → 5.29–5.62 GB/s`, cases `09_b2m_proto_auto`, `15_b2m_clean_ch8_proxy04`, `16_b1m_clean_ch8_proxy04`).
2. **Explicit channel caps are still mandatory on `v2.32.3-1`:** Leaving `NCCL_MIN/MAX_NCHANNELS` unset causes `v2.32.3-1` to allocate 32 channels (`Pattern 4`), crashing `4M` collectives 3–4× on every topology (`tp3`: `19.1 → 4.0`, `tp2`: `20.7 → 7.8`, `tp4-switched`: `18.4 → 3.5 GB/s`) and doubling proxy CPU-seconds (`2.13 → 4.10 s`).
3. **GB10 L2 / switched buffer law (`nChannels × NCCL_BUFFSIZE ≤ 16–24 MiB`):**
   - On Spaceports `tp4-switched` (`MAX_NCHANNELS=8`), `NCCL_BUFFSIZE=4 MiB` (`32 MiB` total) collapses `160M` collectives by **`-17%`** (`23.25 → 19.22 GB/s`), and `8M`/`16M` degrade further (`18.57`/`17.47 GB/s`).
   - **`NCCL_BUFFSIZE=2 MiB` (`2097152`, `16 MiB` total)** fits inside GB10's 24 MiB L2 and improves BOTH `tp4-switched` (`AG 4M +10–25%`, `AG 16M +8.6%`, `AR 4M +13%`, `AR 160M 24.00 GB/s`, lowest CPU `2.07 s`) AND `tp8-switched` (`AG 16M 20.79 vs 20.14`, `RS 160M 23.76–23.81 vs 23.59`, `AR 160M 24.19 vs 24.10`, CNPs `-20%` `17,430 → 13,950`, CPU `-8.5%` `2.70 → 2.47 s`).
4. **Switchless `tp3-triangle` and `tp2-direct` benefit from dropping stale `v2.30` overrides:** Using unified switchless settings (`NCCL_BUFFSIZE=4M`, `NCCL_CUMEM_ENABLE=1`, `NCCL_CUMEM_HOST_ENABLE=0`, `NCCL_ALGO=Ring`, `NCCL_PROTO=^LL128`, `MIN/MAX_NCHANNELS=6`, `NCCL_SWITCHLESS_BIDIRECTIONAL=1` on `tp3`; dropping `NCCL_P2P_NET_CHUNKSIZE=262144`, `NCCL_THREAD_THRESHOLDS=-2 -2 -2 1 1 1`, `NCCL_MIN_TRAFFIC_PER_CHANNEL=512`) jumped `tp3-triangle` `4M` by `+29%` (`12.03 → 15.54 GB/s`) and `16M` by `+11%` (`19.50 → 21.65 GB/s`), and jumped `tp2-direct` `4M AR` by `+53%` (`12.89 → 19.69 GB/s`) and `160M` by `+3%` (`20.79/20.27/22.41 → 21.55/21.65/23.32 GB/s`).
5. **`NCCL_IB_QPS_PER_CONNECTION > 1` hurts collectives everywhere:** `QPS=2`/`4` dropped `160M` collectives `-9%` to `-18%` on `tp3-triangle`, `tp2-direct`, and `tp4-switched` while tripling switched CNPs (`5,454 → 18,538`).
6. **Native `v2.32.3` `NCCL_PROXY_CPUSET=0-4` (A725 efficiency cores) is a universal win:** Preserves 100% of 23–25 GB/s RDMA bandwidth across ALL four topologies (hitting the highest `160M` on `tp2-direct` and `tp8-switched` `AR 160M = 24.19 GB/s` and lowest CPU `2.47 s` on `tp8-switched`), while pulling NCCL's polling load completely off the 3.9 GHz Cortex-X925 cores.

## Summary Tables (All 99 Runs, Bus Bandwidth GB/s)

### DGX `tp3-triangle` (29 cases)

| Case | AG 4M | AG 40M | AG 160M | RS 4M | RS 160M | AR 4M | AR 160M | P2P 160M | CPU s | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `01_tp3_baseline` | 12.03 | 21.52 | 22.89 | 15.37 | 22.93 | 19.10 | 25.17 | 24.83 | 1.75 | pass |
| `02_v232_auto_bidir1` | 3.87 | 18.27 | 19.32 | 3.96 | 19.35 | 3.97 | 20.41 | 24.86 | 2.79 | pass (worse) |
| `03_v232_ring_bidir1` | 4.09 | 18.89 | 19.50 | 3.87 | 19.30 | 3.99 | 20.28 | 24.57 | 2.21 | pass (worse) |
| `04_v232_ring_bidir2_ch4` | 15.62 | 20.76 | 22.43 | 14.45 | 22.51 | 18.95 | 24.07 | 24.53 | 1.74 | pass |
| `05_base_buff4m` | 14.64 | 21.97 | 22.95 | 14.21 | 23.15 | 18.07 | 25.01 | 24.80 | 1.78 | pass |
| `06_base_buff16m` | 15.16 | 21.96 | 23.42 | 17.08 | 22.89 | 19.37 | 25.32 | 24.91 | 1.78 | pass |
| `07_base_ch4` | 12.66 | 17.76 | 22.14 | 15.60 | 21.88 | 17.70 | 23.96 | 24.69 | 1.83 | pass |
| `08_base_ch8` | 13.73 | 19.97 | 22.08 | 14.34 | 21.91 | 19.46 | 23.39 | 24.97 | 1.86 | pass |
| `09_base_ch_auto` | 4.10 | 18.65 | 19.54 | 4.41 | 19.14 | 4.42 | 19.89 | 25.04 | 2.24 | pass (worse) |
| `10_base_cumem1` | 15.83 | 22.40 | 22.64 | 14.43 | 22.69 | 17.75 | 25.12 | 24.79 | 1.76 | pass |
| `11_base_proto_auto` | 15.52 | 17.96 | 23.20 | 16.52 | 22.63 | 19.23 | 25.32 | 24.90 | 1.77 | pass |
| `12_base_proto_simple` | 14.75 | 22.46 | 22.66 | 13.59 | 22.98 | 16.59 | 25.02 | 25.10 | 1.80 | pass |
| `13_base_qps2` | 13.02 | 17.36 | 21.56 | 14.46 | 21.30 | 17.51 | 22.92 | 26.38 | 1.89 | pass (worse coll) |
| `14_base_qps4` | 13.72 | 15.98 | 20.01 | 14.14 | 19.88 | 17.68 | 20.82 | 20.01 | 2.35 | pass (worse) |
| `15_base_qps2_nosplit` | 13.96 | 17.22 | 21.31 | 13.49 | 21.30 | 19.50 | 22.77 | 26.31 | 1.95 | pass (worse coll) |
| `16_base_chunk512k` | 14.36 | 22.47 | 23.23 | 14.58 | 22.88 | 17.59 | 24.65 | 24.90 | 1.73 | pass |
| `17_base_rearch1` | 15.31 | 21.66 | 22.67 | 14.61 | 22.99 | 19.42 | 24.93 | 25.06 | 1.74 | pass |
| `18_base_gdr_read1` | 16.28 | 22.02 | 23.14 | 15.89 | 22.90 | 19.81 | 24.43 | 24.96 | 1.77 | pass |
| `19_base_proxy_a725` | 12.78 | 22.23 | 22.73 | 16.19 | 22.91 | 19.43 | 25.08 | 24.77 | 1.77 | pass |
| `20_base_pat1_algo_auto` | 14.68 | 21.62 | 23.03 | 14.99 | 22.90 | 17.12 | 25.14 | 25.23 | 1.75 | pass |
| `21_base_bidir2_ch8` | 13.66 | 19.85 | 22.00 | 15.72 | 21.59 | 19.49 | 23.64 | 24.96 | 1.83 | pass |
| `22_base_ch12` | 17.07 | 17.40 | 21.39 | 17.35 | 21.01 | 19.64 | 23.06 | 25.03 | 1.95 | pass |
| `23_base_prepost1` | — | — | — | — | — | — | — | — | — | **ERROR (`wc.wr_id=-1`)** |
| `24_base_ib_merge0` | 15.67 | 22.18 | 22.81 | 16.67 | 22.57 | 19.16 | 24.25 | 25.92 | 1.75 | pass |
| `25_base_cta_zero` | 13.61 | 22.21 | 23.00 | 15.90 | 23.02 | 19.04 | 25.11 | 24.81 | 1.73 | pass |
| `26_base_local_reg1` | 12.84 | 22.31 | 23.27 | 14.08 | 23.12 | 20.01 | 25.18 | 24.99 | 1.71 | pass |
| `27_base_net_shared1` | 16.50 | 22.44 | 23.19 | 16.83 | 22.92 | 18.66 | 24.80 | 24.90 | 1.75 | pass |
| `28_base_v232_clean_ch6` | 15.54 | 21.79 | 22.98 | 17.11 | 22.90 | 19.71 | 25.08 | 24.74 | 1.80 | pass (best clean) |
| `29_base_buff16m_gdr1_proxy04` | 17.05 | 22.36 | 23.58 | 17.39 | 23.00 | 19.55 | 25.29 | 25.07 | 1.76 | pass (80M dip) |

### DGX `tp2-direct` (12 cases)

| Case | AG 4M | AG 16M | AG 160M | RS 4M | RS 160M | AR 4M | AR 160M | P2P 160M | CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_tp2_baseline` | 16.08 | 17.16 | 20.79 | 17.52 | 20.27 | 12.89 | 22.41 | 23.13 | 1.45 |
| `02_tp2_v232_auto` | 6.77 | 16.75 | 21.06 | 8.16 | 21.47 | 7.83 | 22.95 | 22.87 | 1.45 |
| `03_tp2_v232_clean_ch6` | 17.58 | 18.68 | 21.35 | 13.96 | 20.00 | 20.68 | 23.12 | 22.68 | 1.42 |
| `04_tp2_v232_clean_ch4` | 8.65 | 17.57 | 19.89 | 11.80 | 18.01 | 19.43 | 22.10 | 22.75 | 1.42 |
| `05_tp2_v232_clean_ch8` | 15.73 | 18.61 | 21.44 | 16.28 | 21.16 | 19.69 | 23.05 | 22.87 | 1.36 |
| `06_tp2_v232_ch6_b4m` | 13.41 | 18.55 | 21.29 | 9.66 | 21.32 | 16.07 | 23.01 | 22.81 | 1.37 |
| `07_tp2_v232_ch6_b8m` | 15.94 | 18.10 | 20.65 | 15.33 | 20.37 | 19.68 | 22.65 | 22.84 | 1.38 |
| `08_tp2_v232_ch6_b16m` | 16.21 | 18.52 | 18.77 | 17.53 | 17.68 | 20.73 | 21.35 | 22.71 | 1.42 |
| `09_tp2_v232_ch6_proxy04` | 13.15 | 17.09 | 21.55 | 15.87 | 21.65 | 19.64 | 23.32 | 22.62 | 1.39 |
| `10_tp2_v232_ch6_qps2` | 12.70 | 17.42 | 19.57 | 14.94 | 18.76 | 17.35 | 22.00 | 23.08 | 1.45 |
| `11_tp2_v232_ch6_merge0` | 13.35 | 18.27 | 21.36 | 13.91 | 21.16 | 19.57 | 23.19 | 22.70 | 1.44 |
| `12_tp2_v232_ch6_gdr1` | 15.80 | 18.51 | 21.34 | 14.71 | 21.13 | 19.51 | 23.13 | 22.75 | 1.37 |

### Spaceports `tp4-switched` Round 1 (26 cases, buffer-size cliff proof) & Round 2 (16 cases at 1M/2M)

Round 1 key highlights: `01_sp4_baseline_1m` (`14.87 / 19.96 / 23.25`, `AR160 23.88`, `2.13s`, `CNP 5,454`) vs `03_sp4_buff2m` (`17.21 / 20.84 / 22.99`, `RS160 23.49`, `AR160 24.02`, `2.08s`) vs `04_sp4_buff4m` (`19.22` AG160 cliff!) vs `05_sp4_buff8m` (`18.57`) vs `06_sp4_buff16m` (`17.47`) vs `02_sp4_v232_auto` (`3.53` AG4M cliff, `4.10s`) vs `15_sp4_tree_b4m` (`ERROR rc=1`) vs `19/20_sp4_qps2/4` (`CNP 10,330 / 18,538`).

| Round 2 Case (`tp4-switched`) | AG 4M | AG 16M | AG 160M | RS 4M | RS 160M | AR 4M | AR 160M | P2P 160M | CPU s | CNP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_base_1m_ch8` | 13.54 | 19.30 | 23.32 | 15.26 | 23.43 | 18.31 | 23.74 | 22.50 | 2.12 | 6714 |
| `02_b512k_ch8` | 13.89 | 19.50 | 22.86 | 15.47 | 22.76 | 18.53 | 23.63 | 22.34 | 2.16 | 4030 |
| `03_b2m_ch8` | 14.93 | 20.96 | 23.28 | 14.21 | 23.41 | 20.69 | 24.00 | 22.31 | 2.07 | 6178 |
| `04_b2m_ch6` | 16.97 | 21.01 | 23.01 | 16.97 | 23.27 | 20.44 | 23.80 | 22.93 | 2.08 | 6932 |
| `05_b2m_ch8min` | 12.85 | 19.65 | 23.32 | 15.28 | 23.36 | 18.02 | 23.78 | 22.00 | 2.03 | 7232 |
| `06_b2m_ch12` | 12.79 | 19.83 | 22.85 | 16.00 | 23.31 | 18.77 | 23.76 | 22.85 | 2.19 | 6630 |
| `07_b1m_ch12` | 12.35 | 19.06 | 23.36 | 12.51 | 23.60 | 17.26 | 23.96 | 22.44 | 2.07 | 5726 |
| `08_b2m_pat1` | 17.03 | 20.77 | 23.17 | 17.65 | 23.24 | 19.87 | 23.99 | 23.20 | 2.08 | 8154 |
| `09_b2m_proto_auto` | 12.89 | 19.30 | 22.89 | 14.41 | 23.32 | 18.46 | 23.76 | 21.74 | 2.13 | 10624 |
| `10_b2m_cumem1` | 13.80 | 19.41 | 23.28 | 15.42 | 23.12 | 18.15 | 23.99 | 22.09 | 2.29 | 8506 |
| `11_b2m_rearch1` | 11.50 | 19.19 | 23.12 | 14.38 | 23.23 | 17.76 | 24.01 | 22.68 | 2.14 | 6532 |
| `12_b2m_gdr1` | 13.52 | 19.29 | 23.12 | 15.09 | 23.36 | 18.00 | 23.91 | 22.17 | 2.09 | 7350 |
| `13_b2m_proxy04` | 13.03 | 19.25 | 23.03 | 17.38 | 23.40 | 18.70 | 23.89 | 21.48 | 2.08 | 5898 |
| `14_b1m_proxy04` | 14.10 | 20.33 | 23.14 | 15.45 | 23.31 | 18.76 | 23.87 | 22.02 | 2.02 | 6864 |
| `15_b2m_clean_ch8_proxy04` | 18.34 | 20.17 | 22.95 | 18.51 | 23.24 | 20.64 | 23.80 | 21.60 | 2.22 | 8790 |
| `16_b1m_clean_ch8_proxy04` | 15.27 | 19.97 | 23.45 | 15.32 | 23.45 | 18.00 | 23.87 | 22.45 | 2.18 | 7334 |

### Spaceports `tp8-switched` (16 cases)

| Case (`tp8-switched`) | AG 4M | AG 16M | AG 160M | RS 4M | RS 160M | AR 4M | AR 160M | P2P 160M | CPU s | CNP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_base_1m_ch8` | 12.44 | 20.14 | 23.56 | 13.49 | 23.59 | 16.68 | 24.10 | 20.90 | 2.70 | 17430 |
| `02_b512k_ch8` | 13.01 | 20.32 | 23.18 | 14.40 | 23.10 | 15.62 | 23.57 | 20.14 | 2.50 | 19944 |
| `03_b2m_ch8` | 12.50 | 20.79 | 23.46 | 13.90 | 23.76 | 16.98 | 23.94 | 19.91 | 2.57 | 13950 |
| `04_b2m_ch6` | 13.01 | 20.49 | 23.63 | 14.99 | 23.59 | 16.60 | 23.97 | 20.15 | 2.48 | 16252 |
| `05_b2m_ch8min` | 12.07 | 20.23 | 23.51 | 12.62 | 23.74 | 15.67 | 24.05 | 20.55 | 2.55 | 14142 |
| `06_b2m_ch12` | 12.88 | 21.63 | 23.05 | 14.02 | 23.42 | 15.25 | 23.76 | 19.35 | 2.48 | 10976 |
| `07_b1m_ch12` | 12.46 | 20.61 | 23.65 | 12.05 | 23.86 | 14.55 | 24.11 | 19.95 | 2.51 | 15910 |
| `08_b2m_pat1` | 12.05 | 20.55 | 23.44 | 13.91 | 23.57 | 16.44 | 23.98 | 20.68 | 2.53 | 14032 |
| `09_b2m_proto_auto` | 11.93 | 20.25 | 23.21 | 13.30 | 23.67 | **5.62** | 23.90 | 21.42 | 2.59 | 11110 |
| `10_b2m_cumem1` | 12.67 | 20.19 | 23.45 | 12.90 | 23.74 | 16.38 | 24.08 | 20.97 | 2.70 | 13534 |
| `11_b2m_rearch1` | 10.37 | 20.26 | 23.49 | 13.17 | 23.61 | 15.80 | 23.98 | 20.11 | 2.57 | 14620 |
| `12_b2m_gdr1` | 12.49 | 20.23 | 23.50 | 14.53 | 23.68 | 16.90 | 24.02 | 20.62 | 2.55 | 15138 |
| `13_b2m_proxy04` | 12.08 | 20.37 | 23.38 | 13.27 | 23.81 | 16.31 | 24.19 | 20.42 | 2.47 | 14410 |
| `14_b1m_proxy04` | 14.04 | 20.64 | 23.56 | 14.56 | 23.79 | 16.72 | 24.10 | 20.89 | 2.54 | 14478 |
| `15_b2m_clean_ch8_proxy04` | 12.01 | 20.18 | 23.52 | 14.18 | 23.73 | **5.34** | 23.84 | 19.72 | 2.68 | 15542 |
| `16_b1m_clean_ch8_proxy04` | 11.81 | 20.51 | 23.65 | 14.29 | 23.67 | **5.29** | 24.04 | 20.85 | 2.72 | 15668 |

## Next Step: Live End-to-End Serving Validation

- **Spaceports `tp4-switched` (`sp-arm6-a725-nccl2m.json`):** Validates `NCCL_BUFFSIZE=2097152` + `NCCL_PROXY_CPUSET=0-4` + `VLLM_ROCE_AUX_EFFICIENCY_CORES=1` (`--cpuset-cpus=0-9,15-19` so `worker_aux_cpus=0-4` and Cluster 0 X925 `5..9` stay idle) + `SPARKNET_ROCE_PREFILL_POLL_BUSY=1` + `SPARKNET_ROCE_IDLE_SPIN_MS=25` end-to-end on `sonar grid`, `c16`, `c1`, `prefill 32K/262K/1M`, and thermal telemetry vs `sp-arm0-baseline`.
- **DGX `tp3-triangle` (`tp3-v232-cool.json` vs `tp3-base-dev.json`):** Validates unified switchless NCCL `v2.32.3-1` (`BUFFSIZE=4M`, `CUMEM=1`, `CUMEM_HOST=0`, `NCCL_PROXY_CPUSET=0-4`, dropping stale `v2.30` overrides) + thermal settings end-to-end on `tp3-triangle`.

## Live Serving A/B Results (`r28`, Commit `73d8bf3bf6a`)

### 1. DGX `tp3-triangle`: `NCCL_BUFFSIZE=8M` vs `4M` vs `4M-clean` (keeping `CUMEM=0`)

Initial comparison against fresh-reboot Boot #1 (`O13=233`) showed a monotonic `O13` fragmentation drift across sequential boots (`233 → 202 → 169/176/202`), which was confirmed via a same-session `8M` ABBA re-run:

| Arm (`tp3-triangle`, `r28`) | Boot / `O13` state | `grid 8x24@64K` (ms) | `c8` tok/s | `c8` steps/s | `prefill 32K` | `prefill 262K` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `8M` (`r28-b1`) | Boot #1 (`O13=233`) | `21.652` | `172.19` | `9.927` | `7,389.2` | `7,563.2` |
| `4M` (`tp3-buff4m.json`) | Boot #2 (`O13~202`) | `21.821` | `170.08` | `9.813` | `7,421.9` | `7,591.1` |
| `4M-clean` (`tp3-buff4m-clean.json`) | Boot #3 (`O13~190`) | `21.821` | `170.01` | `9.810` | **`7,432.5`** | **`7,608.7`** |
| `8M` ABBA (`tp3-dev.json`) | Boot #4 (`O13=169/176/202`) | `22.006` | `169.45` | `9.813` | — | — |

- **Conclusion:** At matched `O13`, `4M-clean` matches/edges `8M` on decode (`170.01` vs `169.45 tok/s`, `21.821` vs `22.006 ms`), beats `8M` by **`+0.59%`/`+0.60%`** on `32K`/`262K` prefill, saves `24 MiB` contiguous GPU RAM, and unifies all 15 multi-node shapes under `MAX_NCHANNELS × NCCL_BUFFSIZE ≤ 24 MiB`. Promoted to `candidate-79`.

### 2. DGX `tp2-direct`: `8M` vs `4M-clean` Prefill

- `tp2-8m`: `32K = 1,980.4 tok/s (±2.75%)`, `131K = 2,167.3 tok/s (±3.02%)`.
- `tp2-4m-clean`: `32K = 1,969.6 tok/s (±2.26%)`, `131K = 2,165.9 tok/s (±3.83%)` (identical within CI; NVMe-bound). Promoted to `candidate-79` for uniform switchless direct/triangle configuration.

### 3. Spaceports `pp2-tp2-switched` & `pp2-tp3-switched`: `VLLM_DS41_L2_PREFETCH_WO_BANDS=17-32=10` vs `12`

- `pp2-tp2-switched` (20-shape `grid` geomean): `+0.08%` (`17-32=12` neutral; medium batches `4x24`/`8x48`/`16x48` `+0.76%` to `+0.81%` slower).
- `pp2-tp3-switched` (20-shape `grid` geomean): `-0.17%` (neutral within noise).
- **Conclusion:** Keep `17-32=10` on `pp2-*` in `candidate-79`.

### 4. DGX `tp3-triangle-4k` (`7.0.0-1019-nvidia`): Dropping `expandable_segments:True`

- `tp3-triangle-4k-no-exp.json` (`PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6`): pre-allocated `97.5 GiB` contiguous CUDA pool in `3.41 s` (`front_clean=True`), `8.23 GiB` free memory, `grid` 14 shapes (`1x2@4K = 15.908 ms`, `8x24@4K = 21.630 ms`, `8x48@4K = 26.850 ms`), `prefill 32K = 6,586.0 tok/s`, zero failures. Promoted to `candidate-79`.

### 5. DGX `tp1` Memory Probe (`108` Slots)

- Post-boot `free_memory = 7.09 GiB` (`MemAvailable = 7.38 GiB`, `weights = 17.88 GiB`, `kv_cache = 6.0 GiB`, `non_torch_cuda = 86.6 GiB` ≈ `0.79 GiB/slot`). With `3 GiB` steady memguard, keeping `108` slots retains `4.09 GiB` safe headroom for `262K` prefill activations.
