# 2026-12-20: 0-ULP NVMe Write Isolation, Next-Chunk Engram Pre-Submit, Selective Session Recall, and Global L20 Sparse-KV Pool

- **Base commit**: `66d7e5d508c53e8eddc79bbab741bc71e4875b6f` (`exp/2026-12-18-tilelang-prefill` r13q)
- **Branch**: `exp/2026-12-20-nvme-sparse-kv-recall`
- **Arithmetic contract**: Strict 0-ULP bit-exactness across all four levers (zero lossy retraining, zero threshold approximations, and end-to-end 64-byte IEEE CRC-32 slab integrity checks on every NVMe plane).

## Causal Variables & Mechanisms

1. **Dynamic NVMe Read/Write Isolation & `L15..L39` Next-Chunk Engram Pre-Submission**:
   - `_kv_uring.c` (`ABI_VERSION = 3`) and `SparkNVMeOffloadingWorker` track active `GlobalExpertSlotPool` and Disk Engram (`g_engram_active_readers`, `g_engram_demand_io`) co-tenancy, dynamically capping effective `write_qd` to `1–2` extents (`1` when both co-tenants or demand reads are active; `2` when one co-tenant is active) and capping every `WRITE_FIXED` SQE extent to `<= 1 MiB` (`<= 4` x `224 KiB` slabs = `896 KiB`).
   - Fixes `inflight > 0` demand-burst race in `execute_store_job`: as soon as an `L1`/`L14` Disk Engram or `TP1`/`TP2` expert demand read starts, `_kv_uring.c` stops queueing new `WRITE_FIXED` SQEs immediately, drains any 1–2 in-flight write CQEs, and holds background writes (up to a 50 ms forward-progress bound, bypassed immediately if a synchronous caller enters `wait_jobs`).
   - `DeepseekV41ModelState` and `DeepseekV4Model.forward` issue chunk `c + 1`'s deterministic host n-gram hash + `py_prefetch` right after `L15` queues onto the GPU stream (overlapping the `L15..L39` GPU window on both unsegmented and `prefill_layer_segments` runs), predict aligned next-chunk token counts, pass pre-hashed `L14` early IDs directly so both `L1` and `L14` stage before `L0`, and accept prefix-subset matches in `_early_engram_ids` and `engram_rows/_reader.c:read_early` (`ABI_VERSION = 6`).

2. **Flat Columnar Slot Descriptor Exact-LRU + `O(1)` Session Generation Eviction (`slot_table.py`, `manager.py`)**:
   - Replaces Python `OrderedDict` nodes, `_SlabEntry` objects, per-slab `children` sets, and `on_request_finished` linear dictionary scans with `FlatSlotLRUTable` (contiguous C-typed `array.array` descriptor columns with intrusive `O(1)` global and causal-leaf doubly-linked exact-LRU lists, generation-stamped causal parent links, `O(1)` root/depth disjoint-tree checks, and lazy 1-hop child-to-parent warmth propagation) and `FlatSessionTable` (256-slot session table with `O(1)` monotonic generation counter invalidation).

3. **Prefill-Tail Top-$k$ Union Selective Session Recall (`L_ext <= 512`)**:
   - `_kv_uring.c` (`SEG_MODE_PACKED_2SEG` / `SEG_MODE_SCATTER_2SEG`) and `SparkNVMeOffloadingWorker` maintain a paired 4 KiB-aligned index ring `kv_index_r{rank}.bin` (`43,520` B payload = `170 B/tok` across `L2, L8, L14, L20` `indexer.k_cache`, `45,056` B = `44 KiB` NVMe slab with 64-byte CRC-32 trailer).
   - When `SparkNVMeOffloadingManager.prepare_load` resumes an evicted multi-turn session (`>= 64` Group-0 blocks) for a short turn (`0 <= L_ext <= 512`), Phase 1 loads full `224 KiB` slabs only for SWA blocks, Group-0 block 0, and trailing tail anchor slabs while loading compact `44 KiB` index slabs for all interior Group-0 blocks (`~176 MiB` vs `917.5 MiB` at `1M` tokens).
   - Phase 2 (`DeepseekV4Attention._maybe_recall_selective_kv`) computes the exact union of Group-0 physical blocks selected by `L2`/`L8`/`L14` `topk_indices_buffer` (`512` states) and `L20._candidates` (`2,048` 8-token candidate blocks bounding `100%` of `L20..L39`) across the trailing `L_ext` tokens, synchronously scatter-loads only the missing selected `main` FP4 KV sub-planes (`110,592` B + `73,728` B) before `_attend`, and streams remaining cold slabs asynchronously between steps while keeping cold NVMe ring slots pinned and temporarily routing decode steps off `FULL` CUDA graphs so any rare step-1/2 cold hit is demand-recalled with 0-ULP exactness.

4. **Global Cross-Session Exact-LRU Sparse-KV Pool (`sparse_pool.py`)**:
   - On `TP1`/`TP2` (`tp1-sparse-pool.json`, `tp2-direct-sparse-pool.json`), `DeepseekV4Attention` keeps only `170 B/tok` index keys (`43,520` B/block) and `64`-token SWA blocks (`33,792` B/block) in `BlockPool`, shrinking `BlockPool` block stride from `227,840` B to `43,520` B (`5.235x` stride reduction).
   - Main compressed FP4 KV lives in `GlobalSparseKVPool` (`72 KiB` `L20` slabs shared across `L20..L39` + `36 KiB` encoder slabs shared across `L2, L8, L14`, slot `0` reserved as null sentinel matching `tilelang/metadata.py` `block > 0`). One `prepare_l20_superset` check at `L20` over `L20._candidates` (`2,048` 8-token blocks `<= 4.5 MiB` of `L20` KV) bounds all 20 layers `L20..L39` with `0` downstream misses across `L21..L39`.

## Candidate Profiles & Hardware Qualification Commands

> Cluster note: `~/spark-hold.json` on `dgx1` was active during branch preparation, so GPU measurements were held per `AGENTS.md` ("Shared cluster windows"). Run each arm at least twice (initial boot + repeat boot) inside a `scripts/lab.py` window once the cluster hold clears.

- `tp4-selective-recall.json`:
  ```sh
  bin/spark --cluster-config experiments/2026-12-20-nvme-sparse-kv-recall/tp4-selective-recall.json render dgx1
  bin/spark --cluster-config experiments/2026-12-20-nvme-sparse-kv-recall/tp4-selective-recall.json doctor
  ```
- `tp1-sparse-pool.json`:
  ```sh
  bin/spark --cluster-config experiments/2026-12-20-nvme-sparse-kv-recall/tp1-sparse-pool.json render dgx1
  ```
- `tp2-direct-sparse-pool.json`:
  ```sh
  bin/spark --cluster-config experiments/2026-12-20-nvme-sparse-kv-recall/tp2-direct-sparse-pool.json render dgx1
  ```
