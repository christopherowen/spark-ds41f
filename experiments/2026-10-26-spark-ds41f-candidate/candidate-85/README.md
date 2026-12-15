# Candidate 85

Branched from `spark-ds41f-1214` (carrying forward `candidate-84`), the standard
profiles run `spark-ds41f:candidate-85-r1` with `DeepSeek-V4.1-Flash-1214`
(`8108c1f477ea07125394e8be834696f6f9b13cfe`). Each shape extends the
[1214 recipe](../../../releases/spark-ds41f-1214/cluster.json). The
[lock](upstreams.lock.json) pins CUDA 13.5, vLLM `f07ca06331e1`, the
[integration patches](vllm/series) and `packages/spark_ds41`. Use the
matching shape for
[release qualification](../../../docs/release-benchmark.md). The `-dev`
profiles enable server development mode for that process.

## Changes from `spark-ds41f-1214`

- Integrates protocol-key subtree protection, tool namespace fixes, and the
  `stop_pos == steps` greedy bonus-token shard guard (`0025`, `#1409`).
- Adds `chat_template_kwargs.thinking_mode` (`"thinking"` | `"chat"`, rejecting
  unknown values) (`0026`, `#1414`).
- Resolves default omitted/empty `model` names cleanly in `BaseServing` for
  weightless dual-alias serving (`0027`, `#1416`).
- Adds ZMQ TCP keepalive, ZMTP heartbeats, and disconnect detection so headless
  worker ranks exit cleanly if rank 0 dies abnormally (`0028`, `#1417`).
- Integrates universal TileLang and SP-prefill optimizations unconditionally
  (fused MXFP8 `WO-A`, transposed TP8 `BI=64` Sparse MLA, grouped 2-phase
  `exchange_many_into_ring4`, async front `wq_b`, high-priority side stream,
  `block_K=64` 3–4 stage dense MXFP8 prefill tiles, and TP4 register-Q `BI=64`
  Sparse MLA composed with `mxfp8_out=True`; `#1413`, `#1418`, zero hidden
  `SPARK_DS41F_*` env flags).
- Suspends the disk Engram reader's inter-step gather timeout clock around
  multimodal `prepare_inputs_embeds`, synchronizes vision-encoder GPU work
  before Engram staging, and drains the admission step of new multimodal
  requests before the next step stages Engram rows (`#1419`), while keeping
  genuinely hung GPU gathers fail-closed.
- Adds typed `sp_prefill.moe_slice_tokens` support in
  [scripts/recipe.py](../../../scripts/recipe.py), setting
  `"sp_prefill": {"moe_slice_tokens": 32768}` on `tp4-ring` and keeping
  switched topologies (`tp4-switched` and shapes extending it) at `4096`
  (`#1423`).
- Streams `string="false"` DSML JSON object and array tool arguments
  incrementally while they are written (`0030`, `#1425`, unconditional) and
  bounds silent DSML tool-call parser buffering (`0031`, `#1421`,
  `8192` structural / `16384` streaming-arg char caps).
- Applies tuned `tp2-direct` settings (`expert_offload.global_slots=10640`,
  `half_life=128`, `lookahead_topk=4`; `adaptive_verification_row_cost=0.1`,
  `adaptive_verification_single_req_row_cost_scale=1.25`,
  `copy_drafts_max_drafts=23`, `dead_rows_tau=0.25`).
- Applies tuned `tp1` settings (`host.display_carveout_weights=true`;
  `expert_offload.global_slots=5280`, `lookahead_topk=4`;
  `adaptive_verification_row_cost=0.2`, `dead_rows_tau=0.35`).
- Documents running `tp4-ring` across a five-Spark switchless ring with
  ConnectX-7 hardware L2 passthrough (`NCCL_IB_ECE_ENABLE=0`) in
  [docs/switchless-topology.md](../../../docs/switchless-topology.md) (`#1410`).
- Wires `weightle.ss` (`msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40`,
  `glp.dsv41-flash-1214-GLP-40-L1-39.gguf`) pinned at `alpha: 0.75`
  (`generation_defaults: {"temperature": 0.3, "top_p": 0.95}`) into the recipe's
  top-level `glp` block across all 16 shapes after a 7-point hardware alpha
  sweep ([2026-12-15-glp-1214-tuning](../../2026-12-15-glp-1214-tuning/README.md)).
- Adds clean non-looping TileLang LoRA alias serving (`0029`,
  `spark_ds41/{tilelang,model}/lora.py`, `direct_io/lora_endpoint.py`,
  declarative opt-in `lora` recipe block, prefix-cache isolation, FULL CUDA
  graph capture, and `doctor` validation/download support), verified live in
  3-endpoint mixed-batch 0-ULP testing on `tp4-ring`.
- Adds layer-boundary prefill preemption (`scheduler.prefill_layer_segments` in
  [scripts/recipe.py](../../../scripts/recipe.py)), enabled across all TP shapes
  (`enabled: true`, `min_tokens: 4096`, `boundaries: [2, 8, 14, 20]`,
  `max_interleave_steps: 4`) so long prefill chunks yield to active decode
  batches at decoder layer boundaries, and explicitly disabled
  (`enabled: false`) on `pp2-*` pipeline-parallel shapes whose stages already
  partition layers across nodes.

## Runtime notes

- Keeps attention-sink detection and draft-zero rejection enabled across all
  shapes (`"sink": {"enabled": true}`, column `2455`, threshold `85,000.0`).
- All shapes inherit the runtime's 128-token CED prompt replay default,
  quiet-gap coalescing (0.4 ms), and late admission on continuing prefill
  yield; all TP shapes also enable layer-boundary prefill preemption
  (`boundaries: [2, 8, 14, 20]`, `min_tokens: 4096`,
  `max_interleave_steps: 4`), while `pp2-*` shapes disable it.
- [Doctor](../../../docs/doctor.md) is read-only by default. Its `--download`
  option checks disk space and fetches missing model files. Ring image
  distribution uses the head's verified copy when the builder lacks a transfer
  link.
