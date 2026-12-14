# Candidate 82

The standard profiles use `spark-ds41f:candidate-82-r21` with the 1017
checkpoint. Each shape extends the [1209 recipe](../../../releases/spark-ds41f-1209/cluster.json).
The [lock](upstreams.lock.json) pins CUDA 13.5, vLLM `f07ca06331e1`,
the [22 integration patches](vllm/series) and the Spark package.
Use the matching shape for [release qualification](../../../docs/release-benchmark.md).
The `-dev` profiles enable server development mode for that process.

## Correctness and recovery

- The sink returns a structured generation error with an incident ID for
  numerical corruption. It drops the failed request's pending prompt
  scores so the API handler can continue serving other requests.
- Each rank keeps the same latest copy-draft positions even when GPU
  threads insert repeated eight-token sequences in different orders.
  The estimator probes again after sustained pruning. Greedy verification
  handles more than 256 compacted rows.
- The [attention indexer](../../../packages/spark_ds41/spark_ds41/tilelang/indexer.py)
  waits for every warp to read the selected block count before reusing
  shared memory. Its [regression test](../../../packages/spark_ds41/tests/kernels/attention/test_deepseek_v41_candidate_blocks.py)
  checks the compiled barrier and compares selection with a stable sort.
- All shapes inherit the runtime's 128-token CED prompt replay default,
  matching the 1017 sliding window. The decoder and drafter use the same
  startup policy. Normally, prefix lookup reserves the longer of standard
  and looping replay before aligning a hit to whole cache blocks. For
  repeated local text prompts of the same length, the scheduler may
  [reuse the completed window](../../../packages/spark_ds41/spark_ds41/model/ced_cache.py)
  when the encoder and every decoder and draft group match the prefix.
  Eviction, a changed replay boundary or a missing group restores the
  usual replay requirement. A site override of
  `VLLM_DS41_CED_REPLAY_WINDOW` leaves the physical attention window and
  CUDA graph query limit unchanged. At 128, rebuilding a long prompt can
  give different token scores from continuing the same live history.
- Prompt scores respect the requested start and chunk boundaries, including
  a single-token prefill batched with speculative decoding.
  [Incomplete native tool arguments](../../../scripts/release_tests/test_native_arguments.py)
  fail the request. Discard streamed fragments on error and validate
  completed arguments against the schema.
- Worker failures include the failed specialization or launch details.
  The memory guard reports unexpected rank exits. See
  [outage detection and recovery](../../../docs/model-watch.md).

## Serving

- The engine serves stock, Weightless and looping requests together.
  A step containing a looping row runs eagerly and selects the LoRA and
  draft projection per row. Loop steps do not train the ordinary cost
  estimator. Graph replay resumes on eligible steps without looping rows.
  The looping endpoint uses its own prefix-cache identity and the AC7.1
  adapter pinned in each profile.
- Use the configured GLP strength of 2.0 for automatic tool calling.
  A thinking budget reserves space for the answer. Treat a repetition
  finish with an empty answer as incomplete.
- CPU placement keeps the Engram reader off the proxy cores. An idle
  engine inherits the 1209 quiet gap (0.4 ms) so simultaneous arrivals
  can share the first prefill. Busy engines skip that wait. With prefill
  yield enabled, late admission also runs on continuing prefill chunks.
- [Doctor](../../../docs/doctor.md) is read-only by default. Its
  `--download` option checks disk space and fetches missing model and
  adapter files. Ring image distribution uses the head's verified copy
  when the builder lacks a transfer link. Cold compile workers rebuild
  the grouped FP4 GEMM and check its fingerprint before publication.
