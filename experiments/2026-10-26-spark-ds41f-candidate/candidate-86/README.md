# Candidate 86

Branched from `spark-ds41f-1214` (carrying forward `candidate-85`), the standard
profiles run `spark-ds41f:candidate-86-r1` with `DeepSeek-V4.1-Flash-1214`
(`8108c1f477ea07125394e8be834696f6f9b13cfe`). The
[lock](upstreams.lock.json) pins CUDA 13.5, vLLM `f07ca06331e1`, the
[33 integration patches](vllm/series), and `packages/spark_ds41`. Use the
matching shape for
[release qualification](../../../docs/release-benchmark.md). The `-dev`
profiles enable server development mode for that process.

## Changes from `spark-ds41f-1214`

### Universal runtime defaults (all 16 shapes)

- **Two-tier BOS-cosine attention-sink gate (`#1420`):** Updates the sink
  detector across all shapes to `"threshold": 70000.0`,
  `"low_threshold": 40000.0`, `"bos_cos_threshold": 0.7`. Rows above
  `70,000` reject unconditionally; rows in `(40,000, 70,000]` compute cosine
  similarity against the unit-normalized position-0 BOS hidden state captured
  once at eager warmup (zero collectives across TP1–TP8, ~0 µs fast-path
  overhead on normal rows) and reject when cosine exceeds `0.70`, catching
  short-prompt greeting collapses without false positives on ordinary text.
- **Layer-boundary prefill preemption (`fine3`):** Enables
  `scheduler.prefill_layer_segments` (`min_tokens: 4096`,
  `boundaries: [2, 5, 8, 11, 14, 17, 20]`, `max_interleave_steps: 1`) across
  all TP shapes so long prefill chunks yield to active decode batches at
  decoder layer boundaries without chunk-boundary stalls, and explicitly
  disables it (`enabled: false`) on `pp2-*` pipeline-parallel shapes whose
  stages already partition layers across nodes.
- **Memory-decoupled prefill and Engram compaction:** Owned-column Disk Engram
  compaction, 4-strip/2-strip MoE prefill slicing, and 8K attention
  query-tiling decouple peak prefill working memory from
  `max_num_batched_tokens` across all shapes.
- **Head-node startup memory trimming (`0033`):** Defers cold startup imports,
  runs `freeze_gc_heap()` after boot, and purges compile-only state to cut
  rank-0 resident memory across all shapes.
- **No trapped contiguous CUDA pool slack under expert offload:** Skips the
  monolithic upfront contiguous CUDA pool pre-allocation when
  `expert_offload` is enabled (`tp1`, `tp2-direct`, `tp2-switched`), while
  keeping native `cudaMalloc` (without falling back to
  `expandable_segments:True`) so `direct_loader`'s buddy hugepage sponge places
  target and draft weights into exact-fit contiguous blocks across all ranks
  with zero unreturnable pool slack. Non-offloaded shapes (`tp3..tp8`, `pp2-*`)
  and explicit `VLLM_CUDA_PREALLOC_POOL_MIB` overrides are unchanged.
- **Auto renderer worker scaling (`"renderer_num_workers": "auto"`):** Adds
  `"auto"` resolution in [scripts/recipe.py](../../../scripts/recipe.py)
  (`min(8, max(1, max_num_seqs // 4))`, keeping `8` when omitted so frozen
  releases stay immutable). Across `candidate-86`, `tp1` and `tp2-*` resolve to
  `1`, `tp3-triangle-4k` to `2`, `tp3-triangle` / `tp3-switched` to `4`, and
  `tp4..tp8` / `pp2-*` to `8`.
- **TileLang, SP-prefill, and DSpark optimizations (`#1413`, `#1418`):**
  Fused MXFP8 `WO-A`, transposed TP8 `BI=64` Sparse MLA, grouped 2-phase
  `exchange_many_into_ring4`, async front `wq_b`, high-priority side stream,
  `block_K=64` 3–4 stage dense MXFP8 prefill tiles, and TP4 register-Q `BI=64`
  Sparse MLA composed with `mxfp8_out=True` (zero hidden `SPARK_DS41F_*` env
  flags, bit-identical reference quantization).
- **Correctness, multimodal, and serving fixes:**
  - Protocol-key subtree protection, tool namespace fixes, and `stop_pos == steps`
    greedy bonus-token shard guard (`0025`, `#1409`).
  - `chat_template_kwargs.thinking_mode` (`"thinking"` | `"chat"`, `0026`, `#1414`).
  - Default omitted/empty `model` resolution in `BaseServing` (`0027`, `#1416`).
  - ZMQ TCP keepalive, ZMTP heartbeats, and disconnect detection (`0028`, `#1417`).
  - Disk Engram inter-step gather timeout suspension and vision sync around
    multimodal `prepare_inputs_embeds` (`#1419`).
  - Incremental streaming of `string="false"` DSML JSON object/array tool
    arguments (`0030`, `#1425`) and bounded DSML parser buffering (`0031`, `#1421`).
  - `weightle.ss` (`msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40`,
    `glp.dsv41-flash-1214-GLP-40-L1-39.gguf`) pinned at `alpha: 0.75`
    (`generation_defaults: {"temperature": 0.3, "top_p": 0.95}`) after a
    7-point sweep ([2026-12-15-glp-1214-tuning](../../2026-12-15-glp-1214-tuning/README.md)).
  - Clean non-looping TileLang LoRA alias serving (`0029`, declarative opt-in
    `lora` recipe block, prefix-cache isolation, FULL CUDA graph capture).
  - ConnectX-7 five-Spark switchless ring passthrough docs (`#1410`).

### Hardware-qualified and updated shape profiles

- **`tp4-ring`:** `32K` batched tokens, `sp_prefill.moe_slice_tokens: 16384`,
  `fine3` layer preemption, `16.50 GiB` KV pool, `32` concurrent streams,
  `8` renderer workers. Verified zero decode regression across `c1–c32` vs
  `candidate-84` and `1214`.
- **`tp2-direct`:** `11,240` global expert slots/rank (`73.2%`, `+400` slots
  from eliminating trapped contiguous-pool slack; `half_life=128`,
  `lookahead_topk=4`), slimmed NCCL (`2 MiB`, `4` channels, `CUMEM=1`), `8K`
  batched tokens, `3.00 GiB` KV pool, `display_carveout_weights=true`,
  `memguard_gib=2` (`startup_memguard_gib=3`), `1` renderer worker (`auto`),
  calibrated adaptive verification (`row_cost=0.1`, `single_req_scale=1.25`,
  `copy_drafts_max_drafts=23`, `dead_rows_tau=0.25`).
- **`tp1`:** `5,480` global expert slots (`35.7%`, `+120` slots from
  eliminating trapped contiguous-pool slack) + `96` graphed DSpark offload
  slots (`half_life=32`, `lookahead_topk=4`), `8K` batched tokens, `3.00 GiB`
  KV pool, `display_carveout_weights=true`, `memguard_gib=2`
  (`startup_memguard_gib=3`), `1` renderer worker (`auto`), calibrated adaptive
  verification (`row_cost=0.2`, `dead_rows_tau=0.35`).

### Ready-to-qualify follow-ups on unmeasured shapes

- **`tp3-triangle` / `tp3-switched` / `tp3-triangle-4k`:** Automatically gain
  reclaimed RAM from memory decoupling, `0033` startup trimming, and `"auto"`
  renderer workers (`4` on `tp3-triangle`/`tp3-switched`, `2` on
  `tp3-triangle-4k`). Kept at their proven KV (`4.91 GiB` / `2.20 GiB`), batch
  (`6144` / `4096`), and `memguard_gib=3` sizing until hardware-qualified on a
  3-node cluster (where KV pool and `max_num_batched_tokens` can likely step
  up).
- **`tp2-switched`:** Inherits `tp2-direct`'s `8K` batch, `half_life=128`,
  `memguard_gib=2`, `1` renderer worker, and pool-slack fix, bumped to
  `10,800` expert slots (`70.3%`, keeping a `~3.7 GiB` margin below
  `tp2-direct` for 8-channel switched NCCL until measured on a 2-node switched
  rig).

## Runtime notes

- All shapes inherit the runtime's 128-token CED prompt replay default,
  quiet-gap coalescing (`0.4 ms`), and late admission on continuing prefill
  yield (`layer 30`, stripped on `pp2-*`).
- [Doctor](../../../docs/doctor.md) is read-only by default. Its `--download`
  option checks disk space and fetches missing model files. Ring image
  distribution uses the head's verified copy when the builder lacks a transfer
  link.
