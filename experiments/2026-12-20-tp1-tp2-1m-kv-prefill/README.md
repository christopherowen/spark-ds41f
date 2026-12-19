# TP1 15+ tok/s, TP1/TP2 1M Context, Causal NVMe KV Eviction, and Cold Prefill Overlap (`2026-12-20-tp1-tp2-1m-kv-prefill`)

## Goal

1. Push single-Spark (`tp1`) end-to-end single-stream throughput (`prose-c1` and `code-c1`) past **`15+ tok/s`** by converting GPU KV RAM slack (now backed by `SparkNVMeKVConnector`) into routed-expert residency and preserving warm expert working sets across prompt turns (`half_life=128`, `0.50` short-prompt initial slot score, `dspark_slots=64`, `row_cost=0.17`, `dead_rows_tau=0.30`).
2. Enable full **`1,048,576`-token (`1M`) context** on **`tp1`**, **`tp2-direct`**, and **`tp2-switched`** without starving `GlobalExpertSlotPool`.
3. Support **`4` concurrent sessions on `tp1`**, **`8` concurrent sessions on `tp2` (`tp2-direct-1m-c8`, `tp2-switched-1m-c8` — recommended sweet spot)**, and **`16` concurrent sessions on `tp2` (`tp2-direct-1m-c16`)** at `1M` context (`128 GiB` per-rank NVMe KV ring holding `~140` full `1M` contexts on SSD), fixing all `24`/`64`-row wide-decode lookahead and `prefill_protect_rows` cliffs up to `128` rows.
4. Upgrade NVMe KV eviction and single/dual-Spark cold prefill performance with:
   - Causal **`leaf_first`** prefix-tree KV eviction (trimming tail leaves of old `1M` sessions in `O(1)` instead of evicting block `0` and orphaning `4,095` downstream blocks, while protecting shared system-prompt roots),
   - Ascending contiguous `slot_id` batch allocation paired with **multi-slab coalesced `io_uring` `READ_FIXED`/`WRITE_FIXED` SQEs** (`up to 4 × 224 KiB = 896 KiB` per bounce slot in `_kv_uring.c`, `16` slabs in `_PortableRingEngine`),
   - **Expert-demand-aware background KV store deferral** (`defer_stores_during_expert_io: true` wired to `GlobalExpertSlotPool.has_active_demand_io()`, flushing automatically on idle `get_finished()` or immediately on preemption `wait()`),
   - **CUDA-event ping-pong double-buffered prefill waves** (`prefill_wave = min(96, fair_share)` + `pool_select_victims` widened to `rem <= 128`), and
   - **Zero-eviction next-layer cold-hotlist prefill pre-staging** (`prefetch_next_target_hotlist_for_prefill`, overlapping Layer `l+1` Wave-0 cold topic experts into free/probationary slots during Layer `l+1`'s `1M`-context attention/indexer window; strictly `0-ULP` output-identical).

## Base & Branch Provenance

- **Base deployment commit:** `031f1fd812c` (`exp/2026-12-18-tilelang-prefill`, pure-TileLang `r12x` stack with `SparkNVMeKVConnector`, 2048/4096-row query-tiled `PIECEWISE` `extend` attention, and prefill-segment-final KV connector gating `vllm/0039`).
- **Branch:** `exp/2026-12-20-tp1-tp2-1m-kv-prefill`
- **Pinned `spark_ds41.tree`:** `7eea30e84735470f852f404fafd63d20368b5778737bb53d15432f59e7d66ee1`
- **Reference baselines (do not re-measure released baselines):**
  - `manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp1.json` (`prose-c1` `13.65 tok/s`, `code-c1` `14.94 tok/s`, `source` 32K prefill `888 tok/s`)
  - `manifests/benchmarks/2026-12-09-spark-ds41f-1209-direct2.json` (`prose-c1` `32.5 tok/s`, `code-c1` `39.9 tok/s`, `prose-c4` `79.6 tok/s`, `source` 32K prefill `1,636 tok/s`)
  - `experiments/2026-12-18-tilelang-prefill/tp1.json` and `tp2-direct.json` (`r12x` control)

## Memory & Concurrency Economics at `1M` Context (`1,048,576` Tokens)

- **DSv4.1 MLA compressed KV footprint (`BLHNC`, replicated 1-head latent across `TP1..TP8`):**
  - `227,840 B` payload per 256-token block (`229,376 B` = `224.0 KiB` 4 KiB-aligned NVMe slab with 64-byte CRC32 trailer).
  - `1` full `1,048,576`-token (`1M`) context (`4,096` global blocks + SWA window) = **`~900.0 MiB` (`0.879 GiB`) per rank**.
  - `128 GiB` local NVMe KV ring (`599,186` slabs/rank) holds **`~144` full `1M` contexts on SSD** and recalls a full `1M` context in **`~65–80 ms`** at `14 GB/s` Gen5 NVMe read bandwidth (vs `100–600 s` cold re-prefill).
- **Fixed cost of raising `max_model_len` `262,144 -> 1,048,576` on `r12x`:**
  - `rotary_emb.cos_sin_cache` (`1,048,576 × 64` FP32): **`+0.41 GiB`/rank** (`+416 MiB` vs `256K`).
  - `4,096`-block page tables + scheduler tables (`4`–`16` seqs): **`+0.05–0.08 GiB`/rank**.
  - `[256, 1,048,576]` BF16 BlockMax indexer score scratch (`512 MiB`): shared inside `WorkspaceManager`'s existing MoE prefill arena (`~515 MiB` at `4K` batch / `~1.03 GiB` at `8K` / `~2.06 GiB` at `16K`) — **`+0.00 GiB` net**.
- **Routed-expert slot cost:** `17.016 MiB`/slot on `tp1` (`60.2` slots/GiB); `~8.51 MiB`/slot/rank on `tp2` (`~120` slots/GiB/rank).
- **Why `c=4` on `TP1`, `c=8` (sweet spot) / `c=16` on `TP2`:**
  - On `TP1` (`~39%` expert residency, 1 SSD), `c=16` (`96` verification rows) routes `~5,185` distinct experts per target step (`~93%` of the entire RAM pool!), causing multi-GiB NVMe thrash per step (`<1 tok/s/user`). Keeping `max_num_seqs: 4` (`3–5 tok/s/stream` concurrent, `15+ tok/s` single-stream) while parking dozens of paused `1M` sessions in the `128 GiB` NVMe KV ring avoids the routing-entropy cliff.
  - On `TP2` (`~76–77%` expert residency, 2 SSDs, `8.51 MiB`/shard), `c=8` (`tp2-direct-1m-c8.json`, `64` rows) delivers fast interactive multi-user throughput (`~10–14 tok/s/stream`), and `c=16` (`tp2-direct-1m-c16.json`, `96` rows, `4.80 GiB` GPU KV = `5.46x` `1M` / `16 × 340K` simultaneous GPU tokens + `128 GiB` NVMe ring) is fully viable with `prefill_protect_rows: 96` and 128-row lookahead enabled.

## Experiment Arms

| Arm | Shape | Context | Seqs / Drafts (`protect_rows`) | Batch | GPU KV / NVMe Ring | `global_slots` (`dspark_slots`) | Purpose |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `base.json` | `tp1` | `256K` | `4` / `7` (`24`) | `8,192` | `3.00 GiB` / `64 GiB` | `5,660` (`96`) | `r12x`-sized control on candidate image (isolates code vs sizing) |
| `tp1-c1-15tps.json` | `tp1` | `256K` | `4` / `7` (`32`) | `4,096` | `0.75 GiB` / `64 GiB` | `5,820` (`64` -> `5,628` tgt) | Max-residency (`39.1%`) `15+ tok/s` `prose-c1` / `16.5+ tok/s` `code-c1` |
| `candidate.json` / `tp1-1m-c4.json` | `tp1` | `1M` | `4` / `7` (`32`) | `4,096` | `1.50 GiB` (`1.48x`) / `128 GiB` | `5,750` (`64` -> `5,558` tgt) | Primary `TP1` `1M`-context + `15+ tok/s` `c1` profile |
| `tp1-1m-16k-prefill.json` | `tp1` | `1M` | `4` / `7` (`32`) | `16,384` | `2.00 GiB` (`1.35x`) / `128 GiB` | `5,610` (`64` -> `5,418` tgt) | `16K`-chunk `TP1` `1M` profile (halves cold real-text NVMe passes) |
| `tp2-direct-1m-c8.json` | `tp2-direct` | `1M` | `8` / `7` (`64`) | `16,384` | `3.00 GiB` (`2.49x`) / `128 GiB` | `11,140` (resident DSpark) | Recommended `TP2-direct` `1M` `8`-seat + `16K`-chunk prefill profile |
| `tp2-direct-1m-c16.json` | `tp2-direct` | `1M` | `16` / `5` (`96`) | `8,192` | `4.80 GiB` (`5.00x`) / `128 GiB` | `10,980` (resident DSpark) | Wide `16`-seat `TP2-direct` `1M` profile (`16 × 320K` live GPU KV + `128 GiB` SSD) |
| `tp2-switched-1m-c8.json` | `tp2-switched` | `1M` | `8` / `7` (`64`) | `16,384` | `3.00 GiB` (`2.49x`) / `128 GiB` | `11,060` (resident DSpark) | Switched `TP2` `1M` `8`-seat + `16K`-chunk prefill profile |

## Recommended Hardware Screening Order (for Candidate Integration Agent)

Follow `AGENTS.md` and `docs/lab.md` (`~/spark-hold.json` coordination, 2 boots per qualified arm, zero discarded runs):

1. **Build once on a build Spark:**
   ```bash
   bin/spark --cluster-config experiments/2026-12-20-tp1-tp2-1m-kv-prefill/candidate.json doctor
   bin/spark --cluster-config experiments/2026-12-20-tp1-tp2-1m-kv-prefill/candidate.json build prepare
   bin/spark --cluster-config experiments/2026-12-20-tp1-tp2-1m-kv-prefill/candidate.json build check
   bin/spark --cluster-config experiments/2026-12-20-tp1-tp2-1m-kv-prefill/candidate.json build image
   ```
   *(If rebasing onto a newer candidate base changes `packages/spark_ds41` or upstream patch stacks, run `bin/spark --cluster-config <arm> build prepare --lock` and update `expected_labels["local.spark-ds41f.spark_ds41.tree"]` across the arm JSONs.)*

2. **Step A — Isolate runtime code changes on `tp1` (`base.json` vs `r12x` `tp1.json`):**
   - Measure `prose-c1`, `code-c1`, `source` 32K prefill, and multi-turn NVMe KV eviction/recall on `base.json` (2 boots) to attribute the pure software gain (`prefill_wave=96` double-buffering, `0.50` short-prompt score, next-layer hotlist pre-staging, `leaf_first` coalesced KV offload, and expert-demand store deferral) at fixed `5,660` slots.

3. **Step B — Qualify `TP1` `15+ tok/s` & `1M` context (`tp1-c1-15tps.json`, `tp1-1m-c4.json`, `tp1-1m-16k-prefill.json`):**
   - Verify `MemAvailable >= 3.0 GiB` through startup and `1M`-token prefill/recall, `0/0` determinism, `LRU 5/5`, `prose-c1 >= 15.0 tok/s`, and compare `4K` (`tp1-1m-c4.json`) vs `16K` (`tp1-1m-16k-prefill.json`) cold `source` prefill and concurrent decode stall.

4. **Step C — Qualify `TP2` `1M` context at `c=8` and `c=16` (`tp2-direct-1m-c8.json`, `tp2-direct-1m-c16.json`, `tp2-switched-1m-c8.json`):**
   - Verify `0` RDMA `packet_seq_err` delta, `0` post-readiness JIT compiles, `c8` (`64` rows) and `c16` (`96` rows) throughput/TTFT, and multi-session `1M` NVMe KV recall latency under `leaf_first` eviction.
