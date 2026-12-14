# Candidate 83

Branched from `last-1017`, the standard profiles run
`spark-ds41f:candidate-83-r1` with `DeepSeek-V4.1-Flash-1214`
(`8108c1f477ea07125394e8be834696f6f9b13cfe`). Each shape extends the
[1209 recipe](../../../releases/spark-ds41f-1209/cluster.json). The
[lock](upstreams.lock.json) pins CUDA 13.5, vLLM `f07ca06331e1`, the
[24 integration patches](vllm/series) and `packages/spark_ds41`. Use the
matching shape for
[release qualification](../../../docs/release-benchmark.md). The `-dev`
profiles enable server development mode for that process.

## Changes from `last-1017`

- Switches the default checkpoint to `DeepSeek-V4.1-Flash-1214`
  (`v41-flash-1214`, revision `8108c1f477ea07125394e8be834696f6f9b13cfe`).
- Removes looping endpoint and recurrent-depth adapter (`loop`) support.
- Disables `weightle.ss` GLP steering (`glp` omitted from `cluster.json`), so
  only `deepseek-v4.1-flash` is served.
- Keeps attention-sink detection and draft-zero rejection enabled across all
  shapes (`"sink": {"enabled": true}`, column `2455`, threshold `85,000.0`) via
  the typed `sink` cluster feature after confirming `DeepSeek-V4.1-Flash-1214`
  still exhibits BOS-sink collapses (`7/40` short greedy prompts with sink
  disabled).
- Aligns V4.1 prompt encoding with `DeepSeek-V4.1-Flash-1214`'s eight vision
  grounding tokens (`<｜ref｜>`, `<｜/ref｜>`, `<｜box｜>`, `<｜/box｜>`,
  `<｜point｜>`, `<｜/point｜>`, `<｜polygon｜>`, `<｜/polygon｜>`), preserving
  them across assistant content, reasoning and tool-call arguments while
  keeping control-token spellings literal in user, system and tool text.

## Runtime notes

- Each rank keeps the same latest copy-draft positions even when GPU threads
  insert repeated eight-token sequences in different orders. The estimator
  probes again after sustained pruning. Greedy verification handles more than
  256 compacted rows.
- The
  [attention indexer](../../../packages/spark_ds41/spark_ds41/tilelang/indexer.py)
  waits for every warp to read the selected block count before reusing shared
  memory. Its
  [regression test](../../../packages/spark_ds41/tests/kernels/attention/test_deepseek_v41_candidate_blocks.py)
  checks the compiled barrier and compares selection with a stable sort.
- All shapes inherit the runtime's 128-token CED prompt replay default. For
  repeated local text prompts of the same length, the scheduler may
  [reuse the completed window](../../../packages/spark_ds41/spark_ds41/model/ced_cache.py)
  when the encoder and every decoder and draft group match the prefix.
  Eviction, a changed replay boundary or a missing group restores the usual
  replay requirement. A site override of `VLLM_DS41_CED_REPLAY_WINDOW` leaves
  the physical attention window and CUDA graph query limit unchanged.
- Prompt scores respect the requested start and chunk boundaries, including a
  single-token prefill batched with speculative decoding.
  [Incomplete native tool arguments](../../../scripts/release_tests/test_native_arguments.py)
  fail the request.
- CPU placement keeps the Engram reader off the proxy cores. An idle engine
  inherits the 1209 quiet gap (0.4 ms) so simultaneous arrivals can share the
  first prefill; busy engines skip that wait. With prefill yield enabled, late
  admission also runs on continuing prefill chunks.
- [Doctor](../../../docs/doctor.md) is read-only by default. Its `--download`
  option checks disk space and fetches missing model files. Ring image
  distribution uses the head's verified copy when the builder lacks a transfer
  link.
