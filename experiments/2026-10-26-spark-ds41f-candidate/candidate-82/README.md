# candidate-82

Post-`spark-ds41f-1209` candidate built from release commit `5a108e99bce`.

The [1017 fidelity and replay checks](../../2026-12-12-c82-fidelity/README.md)
compare 14 fixed token positions and separately score the loan and seven
long-context tasks. The [context and arithmetic checks](../../2026-12-12-c82-fidelity/NUMERICS.md)
cover the final prediction at each profile's context limit. All run
outside the server. See [prompt replay](../../2026-12-12-c82-fidelity/REPLAY.md)
for the live TP4 ring checks. The [frozen Flash benchmark](../../2026-12-12-c82-fidelity/FLASH.md)
replays saved API scores through 1,048,576 tokens without further
provider calls. An independent run of the 1017 reference implementation
on the private histories remains open.

### Revision 20

The standard profiles use r20. The attention indexer now waits for
every warp to read the selected block count before reusing shared
memory. Without this ordering a short prefill could silently drop
positions, even on repeated cold requests. The [regression](../../../packages/spark_ds41/tests/kernels/attention/test_deepseek_v41_candidate_blocks.py)
checks the ordering in the compiled kernel and compares every stage
with a stable sort. The layer trace runs only with a separate TP4
release profile.

### Revision 19

Prompt replay determines how much prompt history is available to rebuild
the decoder. The existing `VLLM_DS41_CED_REPLAY_WINDOW` is set to 2,560
tokens on the standard profiles. The cache manager leaves that history
available even on a prefix hit. One startup policy supplies the decoder,
drafter, recovery and mixed batch paths. The physical attention window
and the graph query limit remain 128. Reused prompts can now require
more prefill than with the shorter replay. A site override changes the
effective length and is included in fidelity reports.

### Revisions 16 and 17

The standard profiles used r17. Prompt scores exclude speculative decode
rows, even when a one-token prefill shares the same step. Echo and
explicit prompt logprobs respect chunk boundaries and the requested
start. An incomplete native DSML argument now fails that request
before the parser can report a successful call with a missing parameter.
Discard streamed fragments when the request ends in an error. Validate
parsed arguments against the tool schema.

Ring image distribution uses the verified head copy for a bulk-transfer
alias on a link the builder lacks. The [r16 and r17 verification record](../../2026-12-12-c82-r16/README.md)
covers the incident reproductions, mixed service, probability controls,
long-context tasks and the host/device threshold split. Precision and
row-tracing probes have no mounts or callbacks in regular service.

### Revision 15

Numerical failures carry a per-incident identifier from EngineCore to the
client. Compiler failures identify the failing specialization. Failed
commands and stopped ranks include details for [reporting a failure](../../../docs/model-watch.md#reporting-a-failure).
All normal profiles used the same r15 package. The service loads no release
probe and generates incident metadata only on the fault path.
See the [r15 checks](../../2026-12-12-c82-r15/README.md).

### Revision 14

The greedy head can compact more than 256 verification rows without
overrunning the shared threshold cache (#1386). The grouped FP4 GEMM is
rebuilt inside each cold compile worker and its TIR fingerprint is checked
before publication (#1395). The vLLM patch stack and serving defaults are
unchanged. The [r14 checks](../../2026-12-12-c82-r14/README.md) cover
the 60-sequence startup, paired quality probes and mixed endpoints.
All shapes report unexpected rank exits through the existing host memory
guard. See [outage detection](../../../docs/model-watch.md) for recovery.
The release probes live under experiments and load only on diagnostic boots.

### Revision 13

The 21st vLLM patch passes configured repetition detection and thinking
budgets to the request protocols and reports repetition stops on Messages.
The Spark sampler now reads the runner's reasoning configuration. Quarantine
drops pending prompt scores for a failed request. The draft estimator probes
after sustained pruning, including when a host budget masked the starvation.
This build includes the mixed endpoint and loop storage changes since r12.
See the [quality checks](../../2026-12-12-c82-quality/README.md) and
[three-rank sampler results](../../2026-12-12-dead-row-bisect/README.md).

Keep the configured GLP strength of 2.0 for automatic tool calling.
At 3.5 the Weightless Max weather request in #1251 emitted malformed
markup. A named function worked in that case. When consuming a tool
response, check the parsed name and arguments before acting on it.

An explicit `thinking_token_budget` can reserve output space for an
answer. A `repetition` finish can still have an empty answer. Handle
that finish as an incomplete request. Neither control guarantees the
arithmetic in #1366.

## Summary of Changes

1. **Rebase onto CUDA 13.5 `vLLM 0.35` nightly (`cu135-nightly-f07ca06331e194be6b7ef56504f38a0f258535ee`):**
   - Advances `vllm` and `vllm_base_image` from `de7cf7f8cb5d` (`0.34.1rc1.dev254`) to `f07ca06331e1` (`0.35.0rc1.dev499+gf07ca0633.d20261208.cu135`, OCI index digest `sha256:3b2e7471d4c251342621a6bb03a58854cf66f5a596d04490a759485262d3b816`, `arm64` manifest `sha256:8a49664d783f49d23f61b0cc27b32fd811e5cd72589eb373133187ed90b84f2f`), containing all 23/23 `v0.35.0` release commits plus `flashinfer-python==0.7.6.post1`.
   - Adopts `v0.35.0` improvements: RPC `call_id` reply tagging (`#70454`, dropping local patch `0019`), zero-copy `UvaBufferPool` grammar bitmasks (`#71717`) layered with our TileLang bitmask kernel, batched `EngineCoreOutputs` sample-logprobs ZMQ IPC (`#67506`), DeepSeek-V4.1 grounding token allowlisting & `defer_loading` tool search (`#68468`, `#68259`, `#69211`), multimodal `_build_image_span` host-sync removal (`#70067`), warmup per-pool block ID clamping (`#67084`), `draft_temperature_scale` (`#72219`), `/health_generate` (`#60505`), and removal of dead `VLLM_USE_V2_MODEL_RUNNER`.
2. **Per-request `"deepseek-v4.1-flash-looping"` endpoint (`AC7.1` LoRA + recurrent-depth / Anchor-Only runtime, PR `#1357` corrected):**
   - Serves `--served-model-name deepseek-v4.1-flash deepseek-v4.1-flash-weightless deepseek-v4.1-flash-looping` from one engine, pinning `JordiHugging/spark-ds41f-loop-adapter` (`59d1f9efeefef075a6047a90985b0b0ae3624ce0`, `checkpoints/adapter-candidate-7.1`) with graceful `without_missing_loop` fallback when not installed.
   - A step with active looping requests runs eagerly. Mixed steps select the appropriate LoRA and DSpark projection by row. Stock and Weightless steps can use CUDA graphs again as soon as the batch has no looping request. Adaptive verification excludes timing intervals that contain loop steps.
   - Prefix-cache block hashes isolate looping requests via `("ds41_loop",)`. DSpark loads `mtp_main_proj_folded_fp8_t2.safetensors` into a separate `self.loop_main_proj` via `weight_loader` (TP 1–8) and preserves the stock `main_proj`.
   - Pure-TileLang batch-invariant (`M`-independent `SPLIT_K`, `BLOCK_M=16`) BF16/MXFP8 LoRA and `amax`-scaled `WorkspaceEntry` kernels with cross-row `NaN` tile firewall, pre-locked workspace reservation on non-`skip_profile` runs, uneven-TP (`_attn_shard_rank` / `_moe_shard_rank`) sharding, and `PP=2` stage classification.
3. **`bin/spark doctor --download` (`1209` model + `GLP-27` + `AC7.1` LoRA):**
   - Adds `bin/spark doctor --download` (keeping plain `doctor` read-only) to check free disk space, download missing `1209` (`DeepSeek-V4.1-Flash-1017`), `GLP-27`, and `AC7.1` (`checkpoints/adapter-candidate-7.1/*`) files across configured nodes, and verify all shards and pinned SHA-256 digests.
4. **Fixes for `1209` `TTFT` and `TPOT` latency regressions:**
   - `cpu_affinity.py`: preserves `cluster0_fast_cpus` (`5..9`) under `VLLM_ROCE_AUX_EFFICIENCY_CORES=1` so `engram-reader` stays on Cortex-X925 `CPU 5` (instead of colliding with `NCCL_PROXY_CPUSET` on slow A725 `CPU 0`) and Rank-0 `api_server` + `--renderer-num-workers` run on 4 dedicated Cluster-0 Cortex-X925 cores (`6..9`) completely outside Cluster 1's hot L3 (`17..19`), while worker ranks still keep `6..9` and `15..16` parked.
   - `burst.py` & `0014` & profiles: unsets `VLLM_IDLE_BURST_QUIET_MS=0.4`, removes the `1.0 ms` floor clamp in `drain_idle_burst_queue`, and wires `begin_idle_burst_render` across Completion and Responses so lone (`c=1` and Poisson) arrivals bypass burst buffering in `0.000 ms` while concurrent (`c >= 2`) waves still coalesce.
   - `0008` & `scheduler/mixin.py`: enables `late_admission` at `VLLM_LATE_ADMISSION_LAYER` on continuing prefill chunks whenever `--prefill-yield` is active so short prompts arriving during a long chunk preempt the very next chunk (`stall-3` / `stall-11` short-request TTFT).
