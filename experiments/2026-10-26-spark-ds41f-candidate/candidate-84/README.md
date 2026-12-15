# Candidate 84

Branched from `spark-ds41f-1214`, the standard profiles run
`spark-ds41f:candidate-84-r1` with `DeepSeek-V4.1-Flash-1214`
(`8108c1f477ea07125394e8be834696f6f9b13cfe`). Each shape extends the
[1214 recipe](../../../releases/spark-ds41f-1214/cluster.json). The
[lock](upstreams.lock.json) pins CUDA 13.5, vLLM `f07ca06331e1`, the
[integration patches](vllm/series) and `packages/spark_ds41`. Use the
matching shape for
[release qualification](../../../docs/release-benchmark.md). The `-dev`
profiles enable server development mode for that process.

## Changes from `spark-ds41f-1214`

- Suspends the disk Engram reader's inter-step gather timeout clock around
  multimodal `prepare_inputs_embeds`, synchronizes vision-encoder GPU work
  before Engram staging, and drains the admission step of new multimodal
  requests before the next step stages Engram rows (`#1419`), while keeping
  genuinely hung GPU gathers fail-closed.
- Adds typed `sp_prefill.moe_slice_tokens` support in
  [scripts/recipe.py](../../../scripts/recipe.py) and sets
  `"sp_prefill": {"moe_slice_tokens": 32768}` on `tp4-ring` (and shapes
  extending it).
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
  `glp.dsv41-flash-1214-GLP-40-L1-39.gguf`, initial `alpha: 1.0`, hardware alpha
  tuning sweep pending) into the recipe's top-level `glp` block across all 16
  shapes.
- Adds clean non-looping LoRA alias serving (`0029`, declarative opt-in `lora`
  recipe block, prefix-cache isolation, and `doctor` validation/download support).

## Runtime notes

- Keeps attention-sink detection and draft-zero rejection enabled across all
  shapes (`"sink": {"enabled": true}`, column `2455`, threshold `85,000.0`).
- All shapes inherit the runtime's 128-token CED prompt replay default,
  quiet-gap coalescing (0.4 ms), and late admission on continuing prefill
  yield.
- [Doctor](../../../docs/doctor.md) is read-only by default. Its `--download`
  option checks disk space and fetches missing model files. Ring image
  distribution uses the head's verified copy when the builder lacks a transfer
  link.
