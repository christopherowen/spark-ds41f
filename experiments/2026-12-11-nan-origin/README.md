# Where the non-finite hidden state behind the CORRUPTED quarantine starts

## Question

Issue #1388: the sampler's quarantine (`quarantine_corrupt_requests`) flags a request as
`SinkOutcome.CORRUPTED` with value 2147483647 at output positions between 236 and 8526, a few
times in a day of serving, on 1209 and candidate-81 at tp4-ring, tp4-switched and tp8. On 1209 the
flag also crashes the API server (a str in `grammar_compile_error_reqs`; fixed on candidate-82 by
`3463700407d`). The value is the kernel's ceiling: a sampled row's hidden state held NaN or Inf,
or one of its residual-stream sink columns was non-finite or at least 2^31. Which layer, on which
rank, produces it first?

Known so far:

- The mhc_post PDL race (`2065858af94`, candidate-82) reads stale rows only for GLP-steered
  requests. One reporter's events were all on the steered name, but our own 1209 event (RIPAL
  `cap16-r-2`, `experiments/2026-12-10-ripal-copy-drafts`) was on the plain name at C=1 with 77K to
  104K of context.
- The copy-draft divergence (`473ae68a30d`, candidate-82 r12) made the TP ranks verify different
  drafts above 32K of context. It has not been shown to produce a non-finite value.

## Variable

None: an observation of candidate-82 r12 at tp4-ring exactly as `candidate-82/tp4.json`, with a
debug hook that records where activations first go non-finite.

- `tp4-c82-r12-nanwatch.json`: r12 with the watch (`SPARK_NANWATCH=1`).
- `tp4-c82-r12-nanwatch-inject.json`: the same with an injection armed on rank 1 at layer 21, to
  prove the watch end to end. Its boot is not used for the hunt.

## The watch

`nanwatch/spark_nanwatch.py`, mounted with a `.pth` loader into the container's site-packages.
The target model runs without torch.compile and the FULL decode graphs record its Python forward,
so every hook is capture-safe (fixed-shape torch ops on buffers allocated in the profiling run, no
synchronization, no branch on a device value) and the graphs check every replay.

- Per target layer (draft layers skipped), each row's max-abs value at five checkpoints: the
  residual streams mHC pre hands the attention sublayer (`pre_res`, the layer's input), the
  attention output, the MoE input, the MoE output and the residual the layer returns; plus the
  embedding and the model output. Not the attention's BF16 input: in the layers without a
  compressor or indexer mHC pre runs with `write_bf16=False` and writes only the MXFP8 copy the
  projections read, so that tensor is never written (the first injection boot read values near
  the BF16 maximum and NaN there from the engine's warmup on, with every output clean). A row's
  max-abs is NaN or Inf when any of its values is.
- Steps whose rows reach the layers in place are checked: decode and prefill below the CED
  boundary's 2048 tokens. Sequence-parallel prefill and the CED-gathered layers are skipped
  (counted as `skipped`).
- After each forward, one reduction masks padding rows and keeps, per checkpoint, the first step
  and row with a non-finite value, the number of such steps, the largest finite value, and the
  first step whose finite max-abs exceeds `SPARK_NANWATCH_BIG`.
- `GPUModelRunner.prepare_attn` numbers the steps, keeps the last 4096 steps' requests, and every
  256 steps synchronizes once and writes new events, with their steps' requests, to
  `{checkout}/cache/nanwatch/rank<r>.jsonl` on each node, plus a periodic `beat` with the per-layer
  maxima and the forward count (which proves the hooks run in graph replays).

Reading an event: the earliest slot at the first step on the earliest rank is where the value
starts. `L<n>.attn_out` with a clean `L<n>.pre_res` is attention; `L<n>.ffn_in` or
`L<n>.out_res` with a clean `attn_out` is mHC post_pre or its attention-side mixes (or GLP
steering, which acts between them); `L<n>.ffn_out` with a clean `ffn_in` is the MoE;
`L<n+1>.pre_res` with a clean `L<n>.ffn_out` and `out_res` is mHC pre or the FFN-side mixes; a
value that appears on one rank and reaches the others one collective later names the rank.

`nanwatch/smoke_nanwatch.py` checks the hook on one GPU with stand-in classes under a captured
CUDA graph: a NaN in a padding row is ignored and an injected NaN is found at its layer and step.

## Commands

(Filled in as run.)

## Runs

(Filled in as run.)

## Conclusion

Open.
